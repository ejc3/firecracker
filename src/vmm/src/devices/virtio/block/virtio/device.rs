// Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions Copyright 2017 The Chromium OS Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the THIRD-PARTY file.

use serde::{Deserialize, Serialize};
use std::cmp;
use std::convert::From;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom};
use std::num::NonZeroU16;
use std::ops::Deref;
use std::os::fd::AsRawFd;
use std::os::linux::fs::MetadataExt;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use vm_memory::ByteValued;
use vmm_sys_util::eventfd::EventFd;

pub use super::io::DiskImageFormat;
use super::io::arrival::Arrival;
use super::io::{self as block_io, FileEngine};
use super::worker::{BlockWorker, FlushMode, WorkerHandle};
use super::{
    BLOCK_QUEUE_SIZE, BLOCK_SEG_MAX, DEFAULT_BLOCK_NUM_QUEUES, MAX_DISCARD_SECTORS, SECTOR_SHIFT,
    SECTOR_SIZE, VirtioBlockError,
};
use crate::devices::virtio::ActivateError;
use crate::devices::virtio::block::CacheType;
use crate::devices::virtio::block::virtio::metrics::{BlockDeviceMetrics, METRICS};
use crate::devices::virtio::device::{ActiveState, VirtioDevice, VirtioDeviceType};
use crate::devices::virtio::generated::virtio_blk::{
    VIRTIO_BLK_F_BLK_SIZE, VIRTIO_BLK_F_DISCARD, VIRTIO_BLK_F_FLUSH, VIRTIO_BLK_F_MQ,
    VIRTIO_BLK_F_RO, VIRTIO_BLK_F_SEG_MAX, VIRTIO_BLK_F_TOPOLOGY, VIRTIO_BLK_ID_BYTES,
};
use crate::devices::virtio::generated::virtio_config::VIRTIO_F_VERSION_1;
use crate::devices::virtio::generated::virtio_ring::VIRTIO_RING_F_EVENT_IDX;
use crate::devices::virtio::queue::{InvalidAvailIdx, Queue, QueueConfig};
use crate::devices::virtio::transport::{VirtioInterrupt, VirtioInterruptType};
use crate::impl_device_type;
use crate::logger::{IncMetric, error, warn};
use crate::rate_limiter::{BucketUpdate, RateLimiter};
use crate::seccomp::BpfProgram;
use crate::vmm_config::RateLimiterConfig;
use crate::vmm_config::drive::BlockDeviceConfig;
use crate::vmm_config::enclave::DmbSizeMib;
use crate::vstate::memory::GuestMemoryMmap;

/// The engine file type, either Sync or Async (through io_uring).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum FileEngineType {
    /// Use an Async engine, based on io_uring.
    Async,
    /// Use a Sync engine, based on blocking system calls.
    #[default]
    Sync,
}

/// Helper object for setting up all `Block` fields derived from its backing file.
#[derive(Debug)]
pub struct DiskProperties {
    pub file_engine: FileEngine,
    /// Set while another process may still be filling the file.
    pub arrival: Option<Arrival>,
    pub nsectors: u64,
    pub image_id: [u8; VIRTIO_BLK_ID_BYTES as usize],
}

impl DiskProperties {
    // Helper function that opens the file with the proper access permissions
    fn open_file(disk_image_path: &str, is_disk_read_only: bool) -> Result<File, VirtioBlockError> {
        let file = OpenOptions::new()
            .read(true)
            .write(!is_disk_read_only)
            .open(PathBuf::from(&disk_image_path))
            .map_err(|x| VirtioBlockError::BackingFile(x, disk_image_path.to_string()))?;
        Self::without_readahead(&file);
        Ok(file)
    }

    /// Whether a file on a filesystem of this type (`statfs.f_type`, linux/magic.h) is read
    /// by asking a server: FUSE and NFS. A read of such a file is a round trip, and the
    /// kernel's readahead is what makes one round trip carry many pages.
    fn reads_ask_a_server(fs_type: i64) -> bool {
        const FUSE_SUPER_MAGIC: i64 = 0x6573_5546;
        const NFS_SUPER_MAGIC: i64 = 0x6969;
        fs_type == FUSE_SUPER_MAGIC || fs_type == NFS_SUPER_MAGIC
    }

    /// Whether `file` is on FUSE or NFS. A file whose filesystem will not say its type counts
    /// as local.
    fn file_reads_ask_a_server(file: &File) -> bool {
        let mut stat = std::mem::MaybeUninit::<libc::statfs>::uninit();
        // SAFETY: `file` is an open descriptor and `stat` is room for one statfs, which the
        // call fills when it returns 0.
        unsafe {
            libc::fstatfs(file.as_raw_fd(), stat.as_mut_ptr()) == 0
                && Self::reads_ask_a_server(stat.assume_init().f_type as i64)
        }
    }

    /// Turn off the host's readahead for a drive's backing file on a local filesystem. The
    /// guest kernel reads ahead in its own page cache, so host readahead only reads past what
    /// the guest asked for, and on btrfs, whose files read ahead up to 4 MiB, each clone's
    /// drive reads well past what its guest asked for.
    ///
    /// A file on FUSE or NFS keeps its readahead. There every read is a request to a server,
    /// and with readahead off the guest's reads reach it a page or two at a time: a nested
    /// guest's drive sits on a FUSE mount served over vsock by the level above.
    ///
    /// A file whose filesystem will not say its type, or refuses the advice, is used as it
    /// is.
    fn without_readahead(file: &File) {
        if Self::file_reads_ask_a_server(file) {
            return;
        }
        // SAFETY: `file` is an open descriptor; posix_fadvise reads nothing through pointers.
        let ret = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        if ret != 0 {
            warn!("posix_fadvise(POSIX_FADV_RANDOM) on a drive's backing file failed: {ret}");
        }
    }

    fn arrival_of(
        disk_image_path: &str,
        disk_size: u64,
    ) -> Result<Option<Arrival>, VirtioBlockError> {
        Arrival::beside(disk_image_path, disk_size)
            .map_err(|err| VirtioBlockError::BackingFile(err, disk_image_path.to_string()))
    }

    // Helper function that gets the size of the file
    fn file_size(disk_image_path: &str, disk_image: &mut File) -> Result<u64, VirtioBlockError> {
        let disk_size = disk_image
            .seek(SeekFrom::End(0))
            .map_err(|x| VirtioBlockError::BackingFile(x, disk_image_path.to_string()))?;

        // We only support disk size, which uses the first two words of the configuration space.
        // If the image is not a multiple of the sector size, the tail bits are not exposed.
        if disk_size % u64::from(SECTOR_SIZE) != 0 {
            warn!(
                "Disk size {} is not a multiple of sector size {}; the remainder will not be \
                 visible to the guest.",
                disk_size, SECTOR_SIZE
            );
        }

        Ok(disk_size)
    }

    fn from_disk_image(
        disk_image_path: &str,
        mut disk_image: File,
        is_disk_read_only: bool,
        file_engine_type: FileEngineType,
        image_format: DiskImageFormat,
    ) -> Result<(FileEngine, u64), VirtioBlockError> {
        match image_format {
            DiskImageFormat::Vmdk => {
                if !is_disk_read_only {
                    return Err(VirtioBlockError::FileEngine(block_io::BlockIoError::Vmdk(
                        block_io::VmdkIoError::RequiresReadOnly,
                    )));
                }
                if file_engine_type == FileEngineType::Async {
                    return Err(VirtioBlockError::FileEngine(block_io::BlockIoError::Vmdk(
                        block_io::VmdkIoError::AsyncNotSupported,
                    )));
                }

                let vmdk_engine = block_io::VmdkFileEngine::from_path(Path::new(disk_image_path))
                    .map_err(|e| {
                    VirtioBlockError::FileEngine(block_io::BlockIoError::Vmdk(e))
                })?;
                let disk_size = vmdk_engine.disk_size();
                Ok((FileEngine::Vmdk(vmdk_engine), disk_size))
            }
            DiskImageFormat::Raw => {
                let disk_size = Self::file_size(disk_image_path, &mut disk_image)?;
                let engine = FileEngine::from_file(disk_image, file_engine_type)
                    .map_err(VirtioBlockError::FileEngine)?;
                Ok((engine, disk_size))
            }
        }
    }

    fn file_engine_type(&self) -> FileEngineType {
        match self.file_engine {
            FileEngine::Async(_) => FileEngineType::Async,
            FileEngine::Sync(_) | FileEngine::Vmdk(_) => FileEngineType::Sync,
        }
    }

    /// Create a new file for the block device using a FileEngine
    pub fn new(
        disk_image_path: &str,
        is_disk_read_only: bool,
        file_engine_type: FileEngineType,
        image_format: DiskImageFormat,
    ) -> Result<Self, VirtioBlockError> {
        let disk_image = Self::open_file(disk_image_path, is_disk_read_only)?;
        let image_id = Self::build_disk_image_id(&disk_image);
        let (file_engine, disk_size) = Self::from_disk_image(
            disk_image_path,
            disk_image,
            is_disk_read_only,
            file_engine_type,
            image_format,
        )?;

        Ok(Self {
            file_engine,
            arrival: Self::arrival_of(disk_image_path, disk_size)?,
            nsectors: disk_size >> SECTOR_SHIFT,
            image_id,
        })
    }

    /// Update the path to the file backing the block device
    pub fn update(
        &mut self,
        disk_image_path: String,
        is_disk_read_only: bool,
    ) -> Result<(), VirtioBlockError> {
        let mut disk_image = Self::open_file(&disk_image_path, is_disk_read_only)?;
        let image_id = Self::build_disk_image_id(&disk_image);

        // A raw image is a single file the engine can be pointed at. Formatted images
        // are parsed into engine state when they are opened (for VMDK: the descriptor
        // and its extents), and their size comes from that state rather than from the
        // size of the descriptor file, so the engine has to be rebuilt instead.
        //
        // The file's arrival table is opened before the engine has the file. After an error the
        // drive keeps the file it had, with that file's table.
        let image_format = DiskImageFormat::from(&self.file_engine);
        let (arrival, disk_size) = if image_format == DiskImageFormat::Raw {
            let disk_size = Self::file_size(&disk_image_path, &mut disk_image)?;
            let arrival = Self::arrival_of(&disk_image_path, disk_size)?;
            self.file_engine
                .update_file_path(disk_image)
                .map_err(VirtioBlockError::FileEngine)?;
            (arrival, disk_size)
        } else {
            let (file_engine, disk_size) = Self::from_disk_image(
                &disk_image_path,
                disk_image,
                is_disk_read_only,
                self.file_engine_type(),
                image_format,
            )?;
            let arrival = Self::arrival_of(&disk_image_path, disk_size)?;
            self.file_engine = file_engine;
            (arrival, disk_size)
        };

        self.arrival = arrival;
        self.image_id = image_id;
        self.nsectors = disk_size >> SECTOR_SHIFT;

        Ok(())
    }

    fn build_device_id(disk_file: &File) -> Result<String, VirtioBlockError> {
        let blk_metadata = disk_file
            .metadata()
            .map_err(VirtioBlockError::GetFileMetadata)?;
        // This is how kvmtool does it.
        let device_id = format!(
            "{}{}{}",
            blk_metadata.st_dev(),
            blk_metadata.st_rdev(),
            blk_metadata.st_ino()
        );
        Ok(device_id)
    }

    fn build_disk_image_id(disk_file: &File) -> [u8; VIRTIO_BLK_ID_BYTES as usize] {
        let mut default_id = [0; VIRTIO_BLK_ID_BYTES as usize];
        match Self::build_device_id(disk_file) {
            Err(_) => {
                warn!("Could not generate device id. We'll use a default.");
            }
            Ok(disk_id_string) => {
                // The kernel only knows to read a maximum of VIRTIO_BLK_ID_BYTES.
                // This will also zero out any leftover bytes.
                let disk_id = disk_id_string.as_bytes();
                let bytes_to_copy = cmp::min(disk_id.len(), VIRTIO_BLK_ID_BYTES as usize);
                default_id[..bytes_to_copy].copy_from_slice(&disk_id[..bytes_to_copy]);
            }
        }
        default_id
    }
}

/// Internal type to store attributes of the block device
#[derive(Debug)]
struct BlockDeviceAttributes {
    logical_block_size: u32,
    physical_block_size: u32,
    min_io_size: u32,
    opt_io_size: u32,
}

/// Try to obtain attributes of the block device from the file descriptor if possible
fn query_blk_attrs(file: &File) -> Option<BlockDeviceAttributes> {
    let Ok(metadata) = file.metadata() else {
        return None;
    };
    let file_type = metadata.file_type();
    if !file_type.is_block_device() {
        return None;
    };

    // Have to use a macro here to pass the libc constants directly to the libc::ioctl since
    // the types of constants differ between glibc(u64) and musl(i32)
    macro_rules! block_attr {
        ($file:expr, $attr:expr) => {{
            let mut result: u32 = 0;
            // SAFETY: FFI call with correct arguments
            if unsafe { libc::ioctl($file.as_raw_fd(), $attr, &mut result) } != 0 {
                None
            } else {
                Some(result)
            }
        }};
    }

    let attrs = BlockDeviceAttributes {
        logical_block_size: block_attr!(file, libc::BLKSSZGET)?,
        physical_block_size: block_attr!(file, libc::BLKPBSZGET)?,
        min_io_size: block_attr!(file, libc::BLKIOMIN)?,
        opt_io_size: block_attr!(file, libc::BLKIOOPT)?,
    };
    Some(attrs)
}

/// Try to convert block attributes into the topology value for the virtio-block device
fn calculate_blk_size_and_topology(
    attrs: BlockDeviceAttributes,
) -> Option<(u32, VirtioBlkTopology)> {
    // It is used as a divisor, so check just in case
    if attrs.logical_block_size == 0 {
        return None;
    }

    // This can technically be replaced by `(physical / logical).trailing_zeroes()`, but it assumes
    // that the devision always results in a power of 2 value. Just in case we do the loop
    // approach.
    let mut physical_block_exp: u8 = 0;
    let mut size = attrs.physical_block_size;
    while attrs.logical_block_size < size {
        physical_block_exp += 1;
        size >>= 1;
    }

    let min_io_size =
        u16::try_from(attrs.min_io_size / attrs.logical_block_size).unwrap_or(u16::MAX);
    let opt_io_size = attrs.opt_io_size / attrs.logical_block_size;

    let topology = VirtioBlkTopology {
        physical_block_exp,
        alignment_offset: 0,
        min_io_size,
        opt_io_size,
    };
    Some((attrs.logical_block_size, topology))
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[repr(C)]
pub struct VirtioBlkTopology {
    /// number of logical blocks per physical block (log2)
    pub physical_block_exp: u8,
    /// offset of first aligned logical block
    pub alignment_offset: u8,
    /// suggested minimum I/O size in blocks
    pub min_io_size: u16,
    /// optimal (suggested maximum) I/O size in blocks
    pub opt_io_size: u32,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[repr(C)]
pub struct ConfigSpace {
    pub capacity: u64,
    pub size_max: u32,
    pub seg_max: u32,
    pub geometry: u32,
    pub blk_size: u32,
    pub topology: VirtioBlkTopology,
    pub wce: u8,
    pub unused: u8,
    pub num_queues: u16,
    pub max_discard_sectors: u32,
    pub max_discard_seg: u32,
    pub discard_sector_alignment: u32,
}

impl Default for ConfigSpace {
    fn default() -> Self {
        Self {
            capacity: 0,
            size_max: 0,
            seg_max: 0,
            geometry: 0,
            blk_size: 512,
            topology: VirtioBlkTopology {
                physical_block_exp: 0,
                alignment_offset: 0,
                min_io_size: 0,
                opt_io_size: 128,
            },
            wce: 0,
            unused: 0,
            num_queues: 1,
            max_discard_sectors: MAX_DISCARD_SECTORS,
            max_discard_seg: 1,
            discard_sector_alignment: 1,
        }
    }
}

// SAFETY: `ConfigSpace` contains only PODs in `repr(C)` or `repr(transparent)`, without padding.
unsafe impl ByteValued for ConfigSpace {}

/// Use this structure to set up the Block Device before booting the kernel.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VirtioBlockConfig {
    /// Unique identifier of the drive.
    pub drive_id: String,
    /// Part-UUID. Represents the unique id of the boot partition of this device. It is
    /// optional and it will be used only if the `is_root_device` field is true.
    pub partuuid: Option<String>,
    /// If set to true, it makes the current device the root block device.
    /// Setting this flag to true will mount the block device in the
    /// guest under /dev/vda unless the partuuid is present.
    pub is_root_device: bool,
    /// If set to true, the drive will ignore flush requests coming from
    /// the guest driver.
    #[serde(default)]
    pub cache_type: CacheType,
    /// DMB size in MiB when using a transport that supports DMBs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dmb_size_mib: Option<DmbSizeMib>,

    /// If set to true, the drive is opened in read-only mode. Otherwise, the
    /// drive is opened as read-write.
    pub is_read_only: bool,
    /// If set to true, the device advertises discard support to the guest.
    pub discard: bool,
    /// Number of queues, each processed on a dedicated worker thread.
    /// If unset, a single queue is processed on the VMM thread.
    pub num_queues: Option<NonZeroU16>,
    /// Path of the backing file on the host
    pub path_on_host: String,
    /// Rate Limiter for I/O operations.
    pub rate_limiter: Option<RateLimiterConfig>,
    /// The type of IO engine used by the device.
    #[serde(default)]
    #[serde(rename = "io_engine")]
    pub file_engine_type: FileEngineType,
    /// The disk image format of the backing file.
    #[serde(default)]
    pub image_format: DiskImageFormat,
    /// Logical block size.
    pub blk_size: Option<u32>,
    /// Block topology settings
    pub topology: Option<VirtioBlkTopology>,
}

impl TryFrom<&BlockDeviceConfig> for VirtioBlockConfig {
    type Error = VirtioBlockError;

    fn try_from(value: &BlockDeviceConfig) -> Result<Self, Self::Error> {
        if let (Some(path_on_host), None) = (&value.path_on_host, &value.socket) {
            Ok(Self {
                drive_id: value.drive_id.clone(),
                partuuid: value.partuuid.clone(),
                is_root_device: value.is_root_device,
                cache_type: value.cache_type,
                dmb_size_mib: value.dmb_size_mib,

                is_read_only: value.is_read_only.unwrap_or(false),
                discard: value.discard.unwrap_or(false),
                num_queues: value.num_queues,
                path_on_host: path_on_host.clone(),
                rate_limiter: value.rate_limiter,
                file_engine_type: value.file_engine_type.unwrap_or_default(),
                image_format: value.image_format.unwrap_or_default(),
                blk_size: value.blk_size,
                topology: value.topology,
            })
        } else {
            Err(VirtioBlockError::Config)
        }
    }
}

impl From<VirtioBlockConfig> for BlockDeviceConfig {
    fn from(value: VirtioBlockConfig) -> Self {
        Self {
            drive_id: value.drive_id,
            partuuid: value.partuuid,
            is_root_device: value.is_root_device,
            cache_type: value.cache_type,
            dmb_size_mib: value.dmb_size_mib,

            is_read_only: Some(value.is_read_only),
            discard: Some(value.discard),
            num_queues: value.num_queues,
            path_on_host: Some(value.path_on_host),
            rate_limiter: value.rate_limiter,
            file_engine_type: Some(value.file_engine_type),
            image_format: (value.image_format != DiskImageFormat::Raw)
                .then_some(value.image_format),
            blk_size: value.blk_size,
            topology: value.topology,

            socket: None,
        }
    }
}

/// Virtio device for exposing block level read/write operations on a host file.
#[derive(Debug)]
pub struct VirtioBlock {
    // Virtio fields.
    pub avail_features: u64,
    pub acked_features: u64,
    pub config_space: ConfigSpace,
    pub activate_evt: EventFd,

    pub(crate) config: VirtioBlockConfig,
    pub(crate) dmb_size_mib: Option<DmbSizeMib>,
    pub(crate) rate_limiter: Arc<Mutex<RateLimiter>>,
    pub(crate) state: BlockRuntimeState,
    pub metrics: Arc<BlockDeviceMetrics>,
}

/// State of the block data-path resources.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum BlockRuntimeState {
    // Vmm owns the runtime resources before activation
    // In threaded mode, it also owns parked worker threads
    Configuring(Vec<BlockResources>, Vec<WorkerHandle>),
    // Data path on VMM thread (single thread)
    Inline(BlockWorker),
    // Data path on a dedicated worker thread (multi thread)
    Threaded(ThreadedActive),
    // Placeholder to hold state when activating
    Placeholder,
}

/// VMM-side state when data paths run on worker threads
#[derive(Debug)]
pub(crate) struct ThreadedActive {
    pub(crate) worker_handles: Vec<WorkerHandle>,
    interrupt: Arc<dyn VirtioInterrupt>,
    queue_configs: Vec<QueueConfig>,
}

/// Runtime resources used by the block data path.
#[derive(Debug)]
pub(crate) struct BlockResources {
    pub(crate) queue: Queue,
    pub(crate) queue_evt: EventFd,
    pub(crate) queue_idx: u16,
    pub(crate) disk: DiskProperties,
    pub(crate) is_io_engine_throttled: bool,
}

impl BlockResources {
    /// Drain pending I/O and clear engine throttling
    fn reset(&mut self) {
        // The guest may reuse its buffers once the reset completes, so wait for every operation
        // still in flight. The wait retries EINTR; any other error leaves the engine in an unknown
        // state, so stop rather than complete the reset with operations in flight.
        // TODO: decide whether the wait should be bounded.
        // https://github.com/firecracker-microvm/firecracker/issues/6281
        self.disk
            .file_engine
            .drain(true)
            .expect("Failed to reset block IO engine");
        self.is_io_engine_throttled = false;
    }
}

impl VirtioBlock {
    /// Create a new virtio block device that operates on the given file.
    ///
    /// The given file must be seekable and sizable.
    pub fn new(mut config: VirtioBlockConfig) -> Result<VirtioBlock, VirtioBlockError> {
        if config.discard && config.is_read_only {
            return Err(VirtioBlockError::DiscardReadOnlyUnsupported);
        }

        if config.discard && config.file_engine_type == FileEngineType::Async {
            return Err(VirtioBlockError::DiscardAsyncUnsupported);
        }

        let num_queues = config
            .num_queues
            .map_or(DEFAULT_BLOCK_NUM_QUEUES, NonZeroU16::get);
        let mut resources = Vec::with_capacity(usize::from(num_queues));
        for queue_idx in 0..num_queues {
            resources.push(BlockResources {
                queue: Queue::new(BLOCK_QUEUE_SIZE),
                queue_evt: EventFd::new(libc::EFD_NONBLOCK).map_err(VirtioBlockError::EventFd)?,
                queue_idx,
                disk: DiskProperties::new(
                    &config.path_on_host,
                    config.is_read_only,
                    config.file_engine_type,
                    config.image_format,
                )?,
                is_io_engine_throttled: false,
            });
        }

        let rate_limiter = config
            .rate_limiter
            .map(RateLimiter::from)
            .unwrap_or_default();
        let rate_limiter_config: RateLimiterConfig = (&rate_limiter).into();
        config.rate_limiter = rate_limiter_config.into_option();

        let mut avail_features = (1u64 << VIRTIO_F_VERSION_1)
            | (1u64 << VIRTIO_RING_F_EVENT_IDX)
            | (1u64 << VIRTIO_BLK_F_BLK_SIZE)
            | (1u64 << VIRTIO_BLK_F_MQ)
            | (1u64 << VIRTIO_BLK_F_SEG_MAX);

        if config.cache_type == CacheType::Writeback {
            avail_features |= 1u64 << VIRTIO_BLK_F_FLUSH;
        }

        if config.is_read_only {
            avail_features |= 1u64 << VIRTIO_BLK_F_RO;
        }
        if config.discard {
            avail_features |= 1u64 << VIRTIO_BLK_F_DISCARD;
        }

        let mut config_space = ConfigSpace {
            capacity: resources[0].disk.nsectors.to_le(),
            seg_max: u32::from(BLOCK_SEG_MAX).to_le(),
            num_queues: num_queues.to_le(),
            ..Default::default()
        };

        // VIRTIO_BLK_F_TOPOLOGY is offered with the topology the drive config gives, the one
        // a host block device reports, or, for a plain file on a local filesystem, the
        // default (an optimal I/O size of 64 KiB). A Linux guest reads ahead twice the
        // optimal I/O size, so 128 KiB on a local file. A plain file on FUSE or NFS is offered
        // no topology, and the guest keeps its own default, twice its largest request (8 MiB
        // with a 4 MiB maximum): there each read is a request to a server, as on a nested
        // guest's drive. On a local file the larger readahead reads past what the guest
        // needs: each fault on a mapped file reads up to the readahead window around it, and
        // the extra pages crowd a small guest's page cache.
        let mut topology_known = false;
        if config.blk_size.is_none()
            && config.topology.is_none()
            && !matches!(resources[0].disk.file_engine, FileEngine::Vmdk(_))
        {
            if let Some((blk_size, topology)) =
                query_blk_attrs(resources[0].disk.file_engine.file())
                    .and_then(calculate_blk_size_and_topology)
            {
                config_space.blk_size = blk_size;
                config_space.topology = topology;
                config_space.discard_sector_alignment = blk_size / SECTOR_SIZE;
                topology_known = true;
            } else {
                topology_known =
                    !DiskProperties::file_reads_ask_a_server(resources[0].disk.file_engine.file());
            }
        } else {
            if let Some(blk_size) = config.blk_size {
                config_space.blk_size = blk_size;
                config_space.discard_sector_alignment = blk_size / SECTOR_SIZE;
            }
            if let Some(topology) = config.topology {
                config_space.topology = topology;
                topology_known = true;
            }
        }
        if topology_known {
            avail_features |= 1u64 << VIRTIO_BLK_F_TOPOLOGY;
        }

        config.blk_size = Some(config_space.blk_size);
        config.topology = topology_known.then_some(config_space.topology);

        // Device initialization may fail after this step. Avoid replacing an otherwise
        // valid entry in METRICS by adopting the existing entry.
        let metrics = Arc::clone(
            METRICS
                .write()
                .unwrap()
                .entry(config.drive_id.clone())
                .or_insert_with(|| Arc::new(BlockDeviceMetrics::default())),
        );

        Ok(VirtioBlock {
            avail_features,
            acked_features: 0u64,
            config_space,
            activate_evt: EventFd::new(libc::EFD_NONBLOCK).map_err(VirtioBlockError::EventFd)?,
            dmb_size_mib: config.dmb_size_mib,
            config,
            rate_limiter: Arc::new(Mutex::new(rate_limiter)),
            state: BlockRuntimeState::Configuring(resources, Vec::new()),
            metrics,
        })
    }

    /// Returns a copy of a device config
    pub fn config(&self) -> VirtioBlockConfig {
        VirtioBlockConfig {
            // The transport may have written back a default DMB size.
            dmb_size_mib: self.dmb_size_mib,
            ..self.config.clone()
        }
    }

    pub(crate) fn resources(&self) -> &[BlockResources] {
        match &self.state {
            BlockRuntimeState::Configuring(resources, _) => resources,
            BlockRuntimeState::Inline(worker) => std::slice::from_ref(&worker.resources),
            BlockRuntimeState::Threaded(_) => {
                unreachable!("worker thread owns the runtime resources")
            }
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }

    pub(crate) fn resources_mut(&mut self) -> &mut [BlockResources] {
        match &mut self.state {
            BlockRuntimeState::Configuring(resources, _) => resources,
            BlockRuntimeState::Inline(worker) => std::slice::from_mut(&mut worker.resources),
            BlockRuntimeState::Threaded(_) => {
                unreachable!("worker thread owns the runtime resources")
            }
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }

    #[cfg(test)]
    pub(crate) fn disk(&self) -> &DiskProperties {
        &self.resources()[0].disk
    }

    pub(crate) fn lock_rate_limiter(&self) -> MutexGuard<'_, RateLimiter> {
        self.rate_limiter
            .lock()
            .expect("Poisoned block rate limiter lock")
    }

    pub(crate) fn is_threaded_active(&self) -> bool {
        matches!(self.state, BlockRuntimeState::Threaded(_))
    }

    /// Process a single event in the Virtio queue.
    ///
    /// This function is called by the event manager when the guest notifies us
    /// about new buffers in the queue.
    pub(crate) fn process_queue_event(&mut self) {
        if let BlockRuntimeState::Inline(worker) = &mut self.state {
            worker.process_queue_event();
        }
    }

    /// Process device virtio queue(s).
    pub fn process_virtio_queues(&mut self) -> Result<(), InvalidAvailIdx> {
        if let BlockRuntimeState::Inline(worker) = &mut self.state {
            worker.process_queue()
        } else {
            Ok(())
        }
    }

    pub(crate) fn process_rate_limiter_event(&mut self) {
        self.metrics.rate_limiter_event_count.inc();
        if self.lock_rate_limiter().event_handler().is_err() {
            return;
        }

        // Upon rate limiter event, call the rate limiter handler
        // and restart processing the queue.
        match &mut self.state {
            BlockRuntimeState::Inline(worker) => {
                worker.process_queue().unwrap();
            }
            BlockRuntimeState::Threaded(active) => {
                for handle in &active.worker_handles {
                    handle.kick(false);
                }
            }
            BlockRuntimeState::Configuring(_, _) => {}
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }

    pub fn process_async_completion_event(&mut self) {
        if let BlockRuntimeState::Inline(worker) = &mut self.state {
            worker.process_async_completion_event();
        }
    }

    /// Update the backing file and the config space of the block device.
    pub fn update_disk_image(&mut self, disk_image_path: String) -> Result<(), VirtioBlockError> {
        let config_path = disk_image_path.clone();
        let read_only = self.config.is_read_only;
        let nsectors = match &mut self.state {
            BlockRuntimeState::Configuring(resources, _) => {
                let (last, rest) = resources
                    .split_last_mut()
                    .expect("block device must have at least one queue");
                for resource in rest {
                    resource.disk.update(disk_image_path.clone(), read_only)?;
                }
                last.disk.update(disk_image_path, read_only)?;
                last.disk.nsectors
            }
            BlockRuntimeState::Inline(worker) => {
                worker.update_disk_image(disk_image_path, read_only)?
            }
            BlockRuntimeState::Threaded(active) => {
                let (last, rest) = active
                    .worker_handles
                    .split_last()
                    .expect("threaded block device must have at least one worker");
                for handle in rest {
                    handle.update_disk_image(disk_image_path.clone(), read_only)?;
                }
                last.update_disk_image(disk_image_path, read_only)?
            }
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        };
        self.config_space.capacity = nsectors.to_le();
        self.config.path_on_host = config_path;

        // Kick the driver to pick up the changes. (But only if the device is already activated).
        if self.is_activated() {
            self.interrupt_trigger()
                .trigger(VirtioInterruptType::Config)
                .unwrap();
        }

        self.metrics.update_count.inc();
        Ok(())
    }

    /// Updates the parameters for the rate limiter
    pub fn update_rate_limiter(&mut self, bytes: BucketUpdate, ops: BucketUpdate) {
        let mut rate_limiter = self
            .rate_limiter
            .lock()
            .expect("Poisoned block rate limiter lock");
        rate_limiter.update_buckets(bytes, ops);
        self.config.rate_limiter = RateLimiterConfig::from(&*rate_limiter).into_option();
    }

    /// Retrieve the file engine type, which is fixed for the device lifetime.
    pub fn file_engine_type(&self) -> FileEngineType {
        self.config.file_engine_type
    }

    /// Prepare device for being snapshotted.
    pub fn prepare_save(&mut self) {
        match &mut self.state {
            BlockRuntimeState::Inline(worker) => worker.prepare_save(FlushMode::DrainAndFlush),
            BlockRuntimeState::Threaded(active) => {
                let (last, rest) = active
                    .worker_handles
                    .split_last()
                    .expect("threaded block device must have at least one worker");
                for handle in rest {
                    handle.pause(FlushMode::Drain);
                }
                last.pause(FlushMode::DrainAndFlush);
            }
            BlockRuntimeState::Configuring(_, _) => {}
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }

    /// Spawn a parked worker thread for the next activation.
    pub fn spawn_worker(
        &mut self,
        seccomp_filter: Arc<BpfProgram>,
    ) -> Result<(), VirtioBlockError> {
        if let BlockRuntimeState::Configuring(resources, worker_handles) = &mut self.state {
            if !worker_handles.is_empty() {
                assert_eq!(worker_handles.len(), resources.len());
                return Ok(());
            }

            let mut spawned: Vec<WorkerHandle> = Vec::with_capacity(resources.len());
            for resource in resources {
                let queue_evt = match resource.queue_evt.try_clone() {
                    Ok(queue_evt) => queue_evt,
                    Err(err) => {
                        for handle in spawned {
                            handle.finish(FlushMode::Drain);
                        }
                        return Err(VirtioBlockError::EventFd(err));
                    }
                };

                let name = format!("fc_q{}_{}", resource.queue_idx, self.config.drive_id);
                let worker = match WorkerHandle::spawn(seccomp_filter.clone(), queue_evt, name) {
                    Ok(worker) => worker,
                    Err(err) => {
                        for handle in spawned {
                            handle.finish(FlushMode::Drain);
                        }
                        return Err(VirtioBlockError::ThreadSpawn(err));
                    }
                };
                spawned.push(worker);
            }
            *worker_handles = spawned;
        }
        Ok(())
    }
}

impl VirtioDevice for VirtioBlock {
    impl_device_type!(VirtioDeviceType::Block);

    fn id(&self) -> &str {
        &self.config.drive_id
    }

    fn dmb_size_mib(&self) -> Option<DmbSizeMib> {
        self.dmb_size_mib
    }

    fn set_default_dmb_size(&mut self) {
        self.dmb_size_mib.get_or_insert_default();
    }

    fn avail_features(&self) -> u64 {
        self.avail_features
    }

    fn acked_features(&self) -> u64 {
        self.acked_features
    }

    fn set_acked_features(&mut self, acked_features: u64) {
        self.acked_features = acked_features;
    }

    fn num_queues(&self) -> usize {
        usize::from(
            self.config
                .num_queues
                .map_or(DEFAULT_BLOCK_NUM_QUEUES, NonZeroU16::get),
        )
    }

    fn queue_config(&self, index: usize) -> Option<&QueueConfig> {
        match &self.state {
            BlockRuntimeState::Configuring(resources, _) => {
                resources.get(index).map(|r| &r.queue.config)
            }
            BlockRuntimeState::Inline(worker) => {
                (index == 0).then_some(&worker.resources.queue.config)
            }
            BlockRuntimeState::Threaded(active) => active.queue_configs.get(index),
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }

    fn queue_config_mut(&mut self, index: usize) -> Option<&mut QueueConfig> {
        match &mut self.state {
            BlockRuntimeState::Configuring(resources, _) => {
                resources.get_mut(index).map(|r| &mut r.queue.config)
            }
            BlockRuntimeState::Inline(worker) => {
                (index == 0).then_some(&mut worker.resources.queue.config)
            }
            BlockRuntimeState::Threaded(active) => active.queue_configs.get_mut(index),
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }

    fn queue_event(&self, index: usize) -> Option<&EventFd> {
        match &self.state {
            BlockRuntimeState::Configuring(resources, _) => {
                resources.get(index).map(|r| &r.queue_evt)
            }
            BlockRuntimeState::Inline(worker) => {
                (index == 0).then_some(&worker.resources.queue_evt)
            }
            BlockRuntimeState::Threaded(active) => active
                .worker_handles
                .get(index)
                .map(WorkerHandle::queue_event),
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }

    fn interrupt_trigger(&self) -> &dyn VirtioInterrupt {
        match &self.state {
            BlockRuntimeState::Inline(worker) => worker.active_state.interrupt.deref(),
            BlockRuntimeState::Threaded(active) => active.interrupt.deref(),
            BlockRuntimeState::Configuring(_, _) => panic!("Device is not initialized"),
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }

    fn config_as_bytes(&self) -> &[u8] {
        self.config_space.as_slice()
    }

    fn write_config(&mut self, offset: u64, data: &[u8]) {
        self.metrics.cfg_fails.inc();
        warn!(
            "virtio-block: guest driver attempted to write device config (offset={:#x}, len={:#x})",
            offset,
            data.len()
        );
    }

    fn activate(
        &mut self,
        mem: GuestMemoryMmap,
        interrupt: Arc<dyn VirtioInterrupt>,
    ) -> Result<(), ActivateError> {
        assert!(!self.is_activated());

        let event_idx = self.has_feature(u64::from(VIRTIO_RING_F_EVENT_IDX));

        let BlockRuntimeState::Configuring(resources, _) = &mut self.state else {
            unreachable!("inactive device is not configurable");
        };

        // The driver can use fewer queues than the device exposes.
        for resource in resources.iter_mut() {
            if resource.queue.config.ready {
                resource
                    .queue
                    .initialize(&mem)
                    .map_err(ActivateError::QueueMemoryError)?;
                if event_idx {
                    resource.queue.enable_notif_suppression();
                }
            }
        }

        if self.activate_evt.write(1).is_err() {
            self.metrics.activate_fails.inc();
            return Err(ActivateError::EventFd);
        }

        // rate limiter updates modify buckets in place, preserving the shared flag
        let is_blocked = self.lock_rate_limiter().clone_blocked_flag();

        let BlockRuntimeState::Configuring(mut resources, worker_handles) =
            std::mem::replace(&mut self.state, BlockRuntimeState::Placeholder)
        else {
            unreachable!("state checked before activation");
        };

        if worker_handles.is_empty() {
            assert_eq!(resources.len(), 1, "inline block must have one queue");
            self.state = BlockRuntimeState::Inline(BlockWorker {
                resources: resources.pop().unwrap(),
                rate_limiter: self.rate_limiter.clone(),
                is_blocked,
                discard_supported: self.acked_features & (1u64 << VIRTIO_BLK_F_DISCARD) != 0,
                active_state: ActiveState { mem, interrupt },
                metrics: self.metrics.clone(),
            });
        } else {
            assert_eq!(
                worker_handles.len(),
                resources.len(),
                "one worker must be spawned for each block queue"
            );
            let queue_configs = resources.iter().map(|r| r.queue.config.clone()).collect();
            for (resources, handle) in resources.into_iter().zip(&worker_handles) {
                handle.start(BlockWorker {
                    resources,
                    rate_limiter: self.rate_limiter.clone(),
                    is_blocked: is_blocked.clone(),
                    discard_supported: self.acked_features & (1u64 << VIRTIO_BLK_F_DISCARD) != 0,
                    active_state: ActiveState {
                        mem: mem.clone(),
                        interrupt: interrupt.clone(),
                    },
                    metrics: self.metrics.clone(),
                });
            }
            self.state = BlockRuntimeState::Threaded(ThreadedActive {
                worker_handles,
                interrupt,
                queue_configs,
            });
        }
        Ok(())
    }

    fn is_activated(&self) -> bool {
        matches!(
            &self.state,
            BlockRuntimeState::Inline(_) | BlockRuntimeState::Threaded(_)
        )
    }

    fn deactivate(&mut self) {
        // `_reset` moves data-path resources back into the configuring state.
    }

    fn _reset(&mut self) -> bool {
        let state = std::mem::replace(&mut self.state, BlockRuntimeState::Placeholder);
        let (mut resources, worker_handles) = match state {
            BlockRuntimeState::Threaded(active) => {
                assert_eq!(
                    active.worker_handles.len(),
                    active.queue_configs.len(),
                    "active block queues must have one worker each"
                );
                let resources = active
                    .worker_handles
                    .iter()
                    .map(WorkerHandle::reset)
                    .collect();
                (resources, active.worker_handles)
            }
            BlockRuntimeState::Inline(worker) => (vec![worker.resources], Vec::new()),
            BlockRuntimeState::Configuring(resources, worker_handles) => {
                (resources, worker_handles)
            }
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        };

        assert_eq!(
            resources.len(),
            self.num_queues(),
            "reset must recover every block queue"
        );

        for resource in &mut resources {
            resource.reset();
        }

        self.state = BlockRuntimeState::Configuring(resources, worker_handles);
        true
    }

    fn reset_queues(&mut self) {
        if let BlockRuntimeState::Configuring(resources, _) = &mut self.state {
            for resource in resources {
                resource.queue.reset();
            }
        }
    }

    fn kick(&mut self) {
        match &self.state {
            BlockRuntimeState::Threaded(active) => {
                for handle in &active.worker_handles {
                    handle.kick(true);
                }
            }
            BlockRuntimeState::Inline(_) => self.notify_queue_events(),
            BlockRuntimeState::Configuring(_, _) => {}
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }

    fn commit_dirty(&self) {
        match &self.state {
            BlockRuntimeState::Configuring(resources, _) => {
                for resource in resources {
                    resource.queue.commit_dirty();
                }
            }
            BlockRuntimeState::Inline(worker) => worker.resources.queue.commit_dirty(),
            BlockRuntimeState::Threaded(active) => {
                for handle in &active.worker_handles {
                    handle.commit_dirty();
                }
            }
            BlockRuntimeState::Placeholder => unreachable!("not a runtime state"),
        }
    }
}

impl Drop for VirtioBlock {
    fn drop(&mut self) {
        let flush_mode = match self.config.cache_type {
            CacheType::Unsafe => FlushMode::Drain,
            CacheType::Writeback => FlushMode::DrainAndFlush,
        };

        match std::mem::replace(&mut self.state, BlockRuntimeState::Placeholder) {
            BlockRuntimeState::Inline(mut worker) => match flush_mode {
                FlushMode::Drain => worker.drain(true),
                FlushMode::DrainAndFlush => worker.drain_and_flush(true),
            },
            BlockRuntimeState::Threaded(mut active) => {
                let last = active
                    .worker_handles
                    .pop()
                    .expect("threaded block device must have at least one worker");
                for handle in active.worker_handles {
                    handle.finish(FlushMode::Drain);
                }
                last.finish(flush_mode);
            }
            BlockRuntimeState::Configuring(mut resources, worker_handles) => {
                let (last, rest) = resources
                    .split_last_mut()
                    .expect("block device must have at least one queue");
                for resource in rest {
                    if let Err(err) = resource.disk.file_engine.drain(true) {
                        error!("Failed to drain ops on drop: {:?}", err);
                    }
                }
                let result = match flush_mode {
                    FlushMode::Drain => last.disk.file_engine.drain(true),
                    FlushMode::DrainAndFlush => last.disk.file_engine.drain_and_flush(true),
                };
                if let Err(err) = result {
                    error!("Failed to drain ops and flush block data: {:?}", err);
                }
                for handle in worker_handles {
                    // a parked worker owns no runtime resources, it just joins the thread
                    handle.finish(FlushMode::Drain);
                }
            }
            BlockRuntimeState::Placeholder => {}
        };
    }
}

#[cfg(test)]
mod tests {
    use std::fs::metadata;
    use std::io::{Read, Write};
    use std::os::unix::ffi::OsStrExt;
    use std::thread;
    use std::time::Duration;

    use vmm_sys_util::tempfile::TempFile;

    use super::*;
    use crate::devices::virtio::block::virtio::io::format::vmdk::tests::create_test_vmdk;
    use crate::devices::virtio::block::virtio::request::*;
    use crate::devices::virtio::block::virtio::test_utils::{
        RequestDescriptorChain, SCATTERED_STATUS_ADDR, default_block, default_config,
        default_mq_block, default_threaded_block, read_blk_req_descriptors, set_queue,
        set_rate_limiter, set_scattered_request, simulate_async_completion_event,
        simulate_queue_and_async_completion_events, simulate_queue_event,
    };
    use crate::devices::virtio::block::virtio::{DEFAULT_BLOCK_NUM_QUEUES, IO_URING_NUM_ENTRIES};
    use crate::devices::virtio::queue::{VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE};
    use crate::devices::virtio::test_utils::{VirtQueue, default_interrupt, default_mem};
    use crate::rate_limiter::{TokenBucket, TokenType};
    use crate::seccomp::BPF_MAX_LEN;
    use crate::test_utils::single_region_mem_dirty_tracking;
    use crate::utils::u64_to_usize;
    use crate::vstate::memory::{Address, Bitmap, Bytes, GuestAddress, GuestMemoryExtension};
    use utils::time::MockClock;
    use vm_memory::GuestMemoryBackend;

    #[test]
    fn test_calculate_blk_size_and_topology() {
        let attrs = BlockDeviceAttributes {
            logical_block_size: 0,
            physical_block_size: 0,
            min_io_size: 0,
            opt_io_size: 0,
        };
        assert!(calculate_blk_size_and_topology(attrs).is_none());

        let attrs = BlockDeviceAttributes {
            logical_block_size: 512,
            physical_block_size: 512 * (1 << 3),
            min_io_size: 64 * 512,
            opt_io_size: 128 * 512,
        };
        let (logical_size, topology) = calculate_blk_size_and_topology(attrs).unwrap();
        assert_eq!(logical_size, 512);
        assert_eq!(topology.physical_block_exp, 3);
        assert_eq!(topology.alignment_offset, 0);
        assert_eq!(topology.min_io_size, 64);
        assert_eq!(topology.opt_io_size, 128);
    }

    #[test]
    fn test_from_config() {
        let block_config = BlockDeviceConfig {
            drive_id: "".to_string(),
            partuuid: None,
            is_root_device: false,
            cache_type: CacheType::Unsafe,
            dmb_size_mib: None,

            is_read_only: Some(true),
            discard: None,
            num_queues: None,
            path_on_host: Some("path".to_string()),
            rate_limiter: None,
            file_engine_type: Default::default(),
            image_format: None,
            blk_size: None,
            topology: None,

            socket: None,
        };
        VirtioBlockConfig::try_from(&block_config).unwrap();

        let block_config = BlockDeviceConfig {
            drive_id: "".to_string(),
            partuuid: None,
            is_root_device: false,
            cache_type: CacheType::Unsafe,
            dmb_size_mib: None,

            is_read_only: None,
            discard: None,
            num_queues: None,
            path_on_host: None,
            rate_limiter: None,
            file_engine_type: Default::default(),
            image_format: None,
            blk_size: None,
            topology: None,

            socket: Some("sock".to_string()),
        };
        VirtioBlockConfig::try_from(&block_config).unwrap_err();

        let block_config = BlockDeviceConfig {
            drive_id: "".to_string(),
            partuuid: None,
            is_root_device: false,
            cache_type: CacheType::Unsafe,
            dmb_size_mib: None,

            is_read_only: Some(true),
            discard: None,
            num_queues: None,
            path_on_host: Some("path".to_string()),
            rate_limiter: None,
            file_engine_type: Default::default(),
            image_format: None,
            blk_size: None,
            topology: None,

            socket: Some("sock".to_string()),
        };
        VirtioBlockConfig::try_from(&block_config).unwrap_err();
    }

    /// A drive's backing file is read without host readahead: a 4 KiB read of a cold file
    /// brings in that page and not the ones after it. The file is written where the crate is
    /// (tmpfs, often /tmp, reads ahead nothing, so the test could not fail there) and holds
    /// bytes that do not compress (on a compressing btrfs a read loads its whole compressed
    /// extent, readahead or not).
    #[test]
    fn test_disk_backing_file_has_no_readahead() {
        use std::io::Write;
        use std::os::unix::fs::FileExt;
        let dir = vmm_sys_util::tempdir::TempDir::new_with_prefix(
            std::env::current_dir().unwrap().join("readahead-test-"),
        )
        .unwrap();
        let path = dir.as_path().join("disk.img");
        let len = 8 << 20;
        // xorshift64: bytes no compressor can shrink.
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let bytes: Vec<u8> = (0..len / 8)
            .flat_map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x.to_le_bytes()
            })
            .collect();
        let mut f = File::create(&path).unwrap();
        f.write_all(&bytes).unwrap();
        f.sync_all().unwrap();
        // SAFETY: an open descriptor; drops the file's clean pages from the page cache.
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        drop(f);

        let disk = DiskProperties::open_file(path.to_str().unwrap(), true).unwrap();
        let mut page = [0u8; 4096];
        disk.read_exact_at(&mut page, 0).unwrap();
        // SAFETY: a read-only shared mapping of the open file, unmapped below.
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                disk.as_raw_fd(),
                0,
            )
        };
        assert_ne!(map, libc::MAP_FAILED);
        let mut resident = vec![0u8; len / 4096];
        // SAFETY: `map` is `len` bytes and `resident` has one byte per page of it.
        let ret = unsafe { libc::mincore(map, len, resident.as_mut_ptr()) };
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(map, len) };
        assert_eq!(ret, 0);
        let pages = resident.iter().filter(|b| *b & 1 == 1).count();
        assert!(pages <= 2, "{pages} pages resident after one 4 KiB read");
    }

    /// The system calls that the shipped seccomp filters allow the threads that serve a drive (the
    /// VMM thread, and the drive's workers when it has `num_queues`), by architecture and thread.
    fn syscalls_of_the_threads_that_serve_a_drive() -> Vec<(String, Vec<String>)> {
        let mut allowed = Vec::new();
        for arch in ["aarch64", "x86_64"] {
            let path = format!(
                "{}/../../resources/seccomp/{arch}-unknown-linux-musl.json",
                env!("CARGO_MANIFEST_DIR")
            );
            let filter: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            for category in ["vmm", "blk_worker"] {
                let calls = filter[category]["filter"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|rule| rule["syscall"].as_str().unwrap().to_string())
                    .collect();
                allowed.push((format!("{arch} {category}"), calls));
            }
        }
        allowed
    }

    /// A drive's backing file is opened by the VMM thread when the drive is attached, and by
    /// the drive's worker thread when a drive that runs on worker threads is patched. The
    /// open asks the file's filesystem for its type and may advise the kernel about
    /// readahead, so both thread categories of the shipped filters allow both calls: a
    /// category without them ends the process at the patch.
    #[test]
    fn test_both_threads_that_open_a_backing_file_may_make_its_calls() {
        for (thread, calls) in syscalls_of_the_threads_that_serve_a_drive() {
            for needed in ["fstatfs", "fadvise64"] {
                assert!(
                    calls.iter().any(|call| call == needed),
                    "{thread}: no {needed}"
                );
            }
        }
    }

    /// The sync engine reads and writes with these calls.
    #[test]
    fn test_both_threads_that_serve_a_drive_may_read_and_write_it() {
        for (thread, calls) in syscalls_of_the_threads_that_serve_a_drive() {
            for needed in ["preadv", "pwritev"] {
                assert!(
                    calls.iter().any(|call| call == needed),
                    "{thread}: no {needed}"
                );
            }
        }
    }

    /// Only a file that is read by asking a server keeps its readahead: FUSE and NFS, and
    /// not the local filesystems a drive usually sits on.
    #[test]
    fn test_a_drive_on_fuse_or_nfs_keeps_the_hosts_readahead() {
        assert!(DiskProperties::reads_ask_a_server(0x6573_5546)); // FUSE
        assert!(DiskProperties::reads_ask_a_server(0x6969)); // NFS
        for local in [0x9123_683e_i64, 0xef53, 0x5846_5342, 0x0102_1994] {
            // btrfs, ext4, xfs, tmpfs
            assert!(!DiskProperties::reads_ask_a_server(local), "{local:#x}");
        }
    }

    #[test]
    fn test_disk_backing_file_helper() {
        let num_sectors = 2;
        let f = TempFile::new().unwrap();
        let size = u64::from(SECTOR_SIZE) * num_sectors;
        f.as_file().set_len(size).unwrap();

        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let disk_properties = DiskProperties::new(
                f.as_path().to_str().unwrap(),
                true,
                engine,
                DiskImageFormat::Raw,
            )
            .unwrap();

            assert_eq!(size, u64::from(SECTOR_SIZE) * num_sectors);
            assert_eq!(disk_properties.nsectors, num_sectors);
            // Testing `backing_file.virtio_block_disk_image_id()` implies
            // duplicating that logic in tests, so skipping it.

            let res = DiskProperties::new("invalid-disk-path", true, engine, DiskImageFormat::Raw);
            assert!(
                matches!(res, Err(VirtioBlockError::BackingFile(_, _))),
                "{:?}",
                res
            );
        }
    }

    #[test]
    fn test_vmdk_disk_properties() {
        let (_dir, descriptor) = create_test_vmdk("extent", 0);
        let path = descriptor.to_string_lossy().into_owned();

        assert!(matches!(
            DiskProperties::new(&path, false, FileEngineType::Sync, DiskImageFormat::Vmdk),
            Err(VirtioBlockError::FileEngine(block_io::BlockIoError::Vmdk(
                block_io::VmdkIoError::RequiresReadOnly
            )))
        ));
        assert!(matches!(
            DiskProperties::new(&path, true, FileEngineType::Async, DiskImageFormat::Vmdk),
            Err(VirtioBlockError::FileEngine(block_io::BlockIoError::Vmdk(
                block_io::VmdkIoError::AsyncNotSupported
            )))
        ));

        let mut disk =
            DiskProperties::new(&path, true, FileEngineType::Sync, DiskImageFormat::Vmdk).unwrap();
        assert!(matches!(disk.file_engine, FileEngine::Vmdk(_)));
        assert_eq!(disk.nsectors, 2048);

        let (_dir2, descriptor2) = create_test_vmdk("extent", 0);
        disk.update(descriptor2.to_string_lossy().into_owned(), true)
            .unwrap();
        assert_eq!(disk.nsectors, 2048);
    }

    #[test]
    fn test_vmdk_disk_update_error_preserves_state() {
        let (_dir, descriptor) = create_test_vmdk("extent", 0);
        let mut disk = DiskProperties::new(
            descriptor.to_str().unwrap(),
            true,
            FileEngineType::Sync,
            DiskImageFormat::Vmdk,
        )
        .unwrap();
        let original_image_id = disk.image_id;
        let original_nsectors = disk.nsectors;

        let (_invalid_dir, invalid_descriptor) = create_test_vmdk("extent", 0);
        std::fs::write(&invalid_descriptor, b"not a VMDK descriptor").unwrap();
        let (_missing_dir, missing_extent_descriptor) = create_test_vmdk("missing-extent", 0);

        for replacement in [invalid_descriptor, missing_extent_descriptor] {
            let replacement_file = File::open(&replacement).unwrap();
            assert_ne!(
                DiskProperties::build_disk_image_id(&replacement_file),
                original_image_id
            );
            assert!(matches!(
                disk.update(replacement.to_str().unwrap().to_string(), true),
                Err(VirtioBlockError::FileEngine(block_io::BlockIoError::Vmdk(
                    block_io::VmdkIoError::Open(_)
                )))
            ));
            assert_eq!(disk.image_id, original_image_id);
            assert_eq!(disk.nsectors, original_nsectors);

            let FileEngine::Vmdk(engine) = &mut disk.file_engine else {
                panic!("VMDK engine was replaced after a failed update");
            };
            assert_eq!(engine.disk_size(), original_nsectors << SECTOR_SHIFT);
            let mem = default_mem();
            let piece = DataPiece {
                addr: GuestAddress(0),
                len: 512,
            };
            engine.read(0, &mem, &[piece], 512).unwrap();
            let mut buf = [0u8; 28];
            mem.read_slice(&mut buf, GuestAddress(0)).unwrap();
            assert_eq!(&buf, b"Hello VMDK from Firecracker!");
        }
    }

    #[test]
    fn test_default_dmb_size_preserves_explicit_size() {
        let mut block = default_block(FileEngineType::Sync);
        assert_eq!(block.config().dmb_size_mib, None);
        block.set_default_dmb_size();
        assert_eq!(block.config().dmb_size_mib, Some(DmbSizeMib::default()));

        let explicit = DmbSizeMib::try_from(32).unwrap();
        block.dmb_size_mib = Some(explicit);
        block.set_default_dmb_size();
        assert_eq!(block.config().dmb_size_mib, Some(explicit));
    }

    #[test]
    fn test_virtio_features() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);

            assert_eq!(block.device_type(), VirtioDeviceType::Block);

            let features: u64 = (1u64 << VIRTIO_F_VERSION_1)
                | (1u64 << VIRTIO_RING_F_EVENT_IDX)
                | (1u64 << VIRTIO_BLK_F_BLK_SIZE)
                | (1u64 << VIRTIO_BLK_F_TOPOLOGY)
                | (1u64 << VIRTIO_BLK_F_MQ)
                | (1u64 << VIRTIO_BLK_F_SEG_MAX);

            assert_eq!(
                block.avail_features_by_page(0),
                (features & 0xffffffff) as u32,
            );
            assert_eq!(block.avail_features_by_page(1), (features >> 32) as u32);

            for i in 2..10 {
                assert_eq!(block.avail_features_by_page(i), 0u32);
            }

            for i in 0..10 {
                block.ack_features_by_page(i, u32::MAX);
            }
            assert_eq!(block.acked_features, features);
        }
    }

    /// A drive on a plain file on a local filesystem is offered the default topology, whose
    /// 64 KiB optimal I/O size a Linux guest reads ahead twice of. A file on FUSE or NFS is
    /// offered none, so the guest reads ahead twice its largest request. A topology the
    /// config gives is offered as given.
    #[test]
    fn test_topology_is_offered_only_when_known() {
        let block = default_block(FileEngineType::Sync);
        assert!(!DiskProperties::file_reads_ask_a_server(
            block.disk().file_engine.file()
        ));
        assert_eq!(
            block.avail_features & (1u64 << VIRTIO_BLK_F_TOPOLOGY),
            1u64 << VIRTIO_BLK_F_TOPOLOGY
        );
        assert_eq!(block.config_space.topology, ConfigSpace::default().topology);
        assert_eq!(block.config_space.topology.opt_io_size, 128);
        assert_eq!(
            block.config().topology,
            Some(ConfigSpace::default().topology)
        );

        assert!(DiskProperties::reads_ask_a_server(0x6573_5546)); // FUSE: no topology
        assert!(DiskProperties::reads_ask_a_server(0x6969)); // NFS: no topology

        let f = TempFile::new().unwrap();
        f.as_file().set_len(0x1000).unwrap();
        let topology = VirtioBlkTopology {
            physical_block_exp: 3,
            alignment_offset: 0,
            min_io_size: 8,
            opt_io_size: 2048,
        };
        let config = VirtioBlockConfig {
            drive_id: "topology_given".to_string(),
            path_on_host: f.as_path().to_str().unwrap().to_string(),
            is_root_device: false,
            partuuid: None,
            is_read_only: false,
            discard: false,
            num_queues: None,
            cache_type: CacheType::Unsafe,
            dmb_size_mib: None,
            rate_limiter: None,
            file_engine_type: FileEngineType::Sync,
            image_format: DiskImageFormat::Raw,
            blk_size: None,
            topology: Some(topology),
        };
        let block = VirtioBlock::new(config).unwrap();
        assert_eq!(
            block.avail_features & (1u64 << VIRTIO_BLK_F_TOPOLOGY),
            1u64 << VIRTIO_BLK_F_TOPOLOGY
        );
        assert_eq!(block.config_space.topology, topology);
        assert_eq!(block.config().topology, Some(topology));
    }

    #[test]
    fn test_discard_feature() {
        let f = TempFile::new().unwrap();
        f.as_file().set_len(0x1000).unwrap();
        let path = f.as_path().to_str().unwrap().to_string();
        let config = VirtioBlockConfig {
            drive_id: "discard_feature".to_string(),
            path_on_host: path.clone(),
            is_root_device: false,
            partuuid: None,
            is_read_only: false,
            discard: true,
            num_queues: None,
            cache_type: CacheType::Unsafe,
            dmb_size_mib: None,
            rate_limiter: None,
            file_engine_type: FileEngineType::Sync,
            image_format: DiskImageFormat::Raw,
            blk_size: Some(4096),
            topology: None,
        };

        let mut block = VirtioBlock::new(config).unwrap();
        assert_eq!(
            block.avail_features & (1u64 << VIRTIO_BLK_F_DISCARD),
            1u64 << VIRTIO_BLK_F_DISCARD
        );
        assert_eq!(block.config_space.discard_sector_alignment, 8);

        let replacement = TempFile::new().unwrap();
        replacement.as_file().set_len(0x1000).unwrap();
        block
            .update_disk_image(replacement.as_path().to_str().unwrap().to_string())
            .unwrap();
        assert_eq!(block.config_space.discard_sector_alignment, 8);

        let async_config = VirtioBlockConfig {
            drive_id: "discard_async_unsupported".to_string(),
            path_on_host: path,
            is_root_device: false,
            partuuid: None,
            is_read_only: false,
            discard: true,
            num_queues: None,
            cache_type: CacheType::Unsafe,
            dmb_size_mib: None,
            rate_limiter: None,
            file_engine_type: FileEngineType::Async,
            image_format: DiskImageFormat::Raw,
            blk_size: None,
            topology: None,
        };
        assert!(matches!(
            VirtioBlock::new(async_config),
            Err(VirtioBlockError::DiscardAsyncUnsupported)
        ));

        let f = TempFile::new().unwrap();
        f.as_file().set_len(0x1000).unwrap();
        let read_only_config = VirtioBlockConfig {
            drive_id: "discard_read_only_unsupported".to_string(),
            path_on_host: f.as_path().to_str().unwrap().to_string(),
            is_root_device: false,
            partuuid: None,
            is_read_only: true,
            discard: true,
            num_queues: None,
            cache_type: CacheType::Unsafe,
            dmb_size_mib: None,
            rate_limiter: None,
            file_engine_type: FileEngineType::Sync,
            image_format: DiskImageFormat::Raw,
            blk_size: None,
            topology: None,
        };
        assert!(matches!(
            VirtioBlock::new(read_only_config),
            Err(VirtioBlockError::DiscardReadOnlyUnsupported)
        ));
    }

    #[test]
    fn test_discard_requires_negotiated_feature() {
        let f = TempFile::new().unwrap();
        f.as_file().set_len(0x1000).unwrap();
        let config = VirtioBlockConfig {
            drive_id: "discard_negotiation".to_string(),
            path_on_host: f.as_path().to_str().unwrap().to_string(),
            is_root_device: false,
            partuuid: None,
            is_read_only: false,
            discard: true,
            num_queues: None,
            cache_type: CacheType::Unsafe,
            dmb_size_mib: None,
            rate_limiter: None,
            file_engine_type: FileEngineType::Sync,
            image_format: DiskImageFormat::Raw,
            blk_size: None,
            topology: None,
        };

        let mut block = VirtioBlock::new(config).unwrap();
        let mem = default_mem();
        let interrupt = default_interrupt();
        let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
        set_queue(&mut block, 0, vq.create_queue());
        block.activate(mem.clone(), interrupt).unwrap();

        let chain = RequestDescriptorChain::new(&vq);
        chain.set_header(RequestHeader::new(VIRTIO_BLK_T_DISCARD, 0));
        chain.data_desc.flags.set(VIRTQ_DESC_F_NEXT);
        chain.data_desc.len.set(16);

        let mut discard_range = [0_u8; 16];
        discard_range[8..12].copy_from_slice(&1_u32.to_le_bytes());
        mem.write_slice(&discard_range, GuestAddress(chain.data_desc.addr.get()))
            .unwrap();

        simulate_queue_event(&mut block, Some(true));

        assert_eq!(vq.used.idx.get(), 1);
        assert_eq!(vq.used.ring[0].get().id, 0);
        assert_eq!(vq.used.ring[0].get().len, 1);
        assert_eq!(
            mem.read_obj::<u32>(GuestAddress(chain.status_desc.addr.get()))
                .unwrap(),
            VIRTIO_BLK_S_UNSUPP
        );
    }

    #[test]
    fn test_config_as_bytes() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let block = default_block(engine);

            let config = block.config_as_bytes();
            // The block's backing file size is 0x1000, so there are 8 (4096/512) sectors.
            let expected_config_space = ConfigSpace {
                capacity: 8,
                seg_max: u32::from(BLOCK_SEG_MAX),
                ..Default::default()
            };
            assert_eq!(config, expected_config_space.as_slice());
        }
    }

    #[test]
    fn test_virtio_device_config_space_is_read_only() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);

            // Snapshot the config space before any write attempt.
            let initial_config = block.config_as_bytes().to_vec();

            // A guest write must be rejected: the config space is left unchanged
            // and the attempt is counted under cfg_fails.
            let cfg_fails_before = block.metrics.cfg_fails.count();
            block.write_config(
                0,
                ConfigSpace {
                    capacity: 0x1122334455667788,
                    ..Default::default()
                }
                .as_slice(),
            );
            assert_eq!(block.config_as_bytes(), initial_config);
            assert_eq!(block.metrics.cfg_fails.count(), cfg_fails_before + 1);
        }
    }

    #[test]
    fn test_invalid_request() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), interrupt).unwrap();
            read_blk_req_descriptors(&vq);

            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());

            // Request is invalid because the first descriptor is write-only.
            vq.dtable[0]
                .flags
                .set(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE);
            mem.write_obj::<u32>(VIRTIO_BLK_T_IN, request_type_addr)
                .unwrap();

            simulate_queue_event(&mut block, Some(true));

            assert_eq!(vq.used.idx.get(), 1);
            assert_eq!(vq.used.ring[0].get().id, 0);
            assert_eq!(vq.used.ring[0].get().len, 0);
        }
    }

    #[test]
    fn test_addr_out_of_bounds() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            // Default mem size is 0x10000
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), interrupt).unwrap();
            read_blk_req_descriptors(&vq);
            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());

            // Read at out of bounds address.
            {
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());

                // Mark the next available descriptor.
                vq.avail.idx.set(1);

                vq.dtable[1].set(0x20000, 0x1000, VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE, 2);
                mem.write_obj::<u32>(VIRTIO_BLK_T_IN, request_type_addr)
                    .unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);

                assert_eq!(vq.used.idx.get(), 1);

                let used = vq.used.ring[0].get();
                let status_addr = GuestAddress(vq.dtable[2].addr.get());
                assert_eq!(used.len, 1);
                assert_eq!(
                    u32::from(mem.read_obj::<u8>(status_addr).unwrap()),
                    VIRTIO_BLK_S_IOERR
                );
            }

            // Write at out of bounds address.
            {
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());

                // Mark the next available descriptor.
                vq.avail.idx.set(1);

                vq.dtable[1].set(0x20000, 0x1000, VIRTQ_DESC_F_NEXT, 2);
                mem.write_obj::<u32>(VIRTIO_BLK_T_OUT, request_type_addr)
                    .unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);

                assert_eq!(vq.used.idx.get(), 1);

                let used = vq.used.ring[0].get();
                let status_addr = GuestAddress(vq.dtable[2].addr.get());
                assert_eq!(used.len, 1);
                assert_eq!(
                    u32::from(mem.read_obj::<u8>(status_addr).unwrap()),
                    VIRTIO_BLK_S_IOERR
                );
            }
        }
    }

    #[test]
    fn test_request_parse_failures() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), interrupt).unwrap();
            read_blk_req_descriptors(&vq);

            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());

            {
                // First descriptor no longer writable.
                vq.dtable[0].flags.set(VIRTQ_DESC_F_NEXT);
                vq.dtable[1].flags.set(VIRTQ_DESC_F_NEXT);

                // Generate a seek execute error caused by a very large sector number.
                let request_header = RequestHeader::new(VIRTIO_BLK_T_OUT, 0x000f_ffff_ffff);
                mem.write_obj::<RequestHeader>(request_header, request_type_addr)
                    .unwrap();

                simulate_queue_event(&mut block, Some(true));

                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                assert_eq!(vq.used.ring[0].get().len, 0);
            }

            {
                // Reset the queue to reuse descriptors and memory.
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());

                vq.dtable[1]
                    .flags
                    .set(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE);
                // Set sector to a valid number large enough that the full 0x1000 read will fail.
                let request_header = RequestHeader::new(VIRTIO_BLK_T_IN, 10);
                mem.write_obj::<RequestHeader>(request_header, request_type_addr)
                    .unwrap();

                simulate_queue_event(&mut block, Some(true));

                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                assert_eq!(vq.used.ring[0].get().len, 0);
            }
        }
    }

    #[test]
    fn test_unsupported_request_type() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), interrupt).unwrap();
            read_blk_req_descriptors(&vq);

            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());
            let status_addr = GuestAddress(vq.dtable[2].addr.get());

            // Currently only VIRTIO_BLK_T_IN, VIRTIO_BLK_T_OUT,
            // VIRTIO_BLK_T_FLUSH and VIRTIO_BLK_T_GET_ID  are supported.
            // Generate an unsupported request.
            let request_header = RequestHeader::new(42, 0);
            mem.write_obj::<RequestHeader>(request_header, request_type_addr)
                .unwrap();

            simulate_queue_event(&mut block, Some(true));

            assert_eq!(vq.used.idx.get(), 1);
            assert_eq!(vq.used.ring[0].get().id, 0);
            assert_eq!(vq.used.ring[0].get().len, 1);
            assert_eq!(
                mem.read_obj::<u32>(status_addr).unwrap(),
                VIRTIO_BLK_S_UNSUPP
            );
        }
    }

    #[test]
    fn test_end_of_region() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), interrupt).unwrap();
            read_blk_req_descriptors(&vq);
            vq.dtable[1].set(0xf000, 0x1000, VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE, 2);

            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());
            let status_addr = GuestAddress(vq.dtable[2].addr.get());

            vq.used.idx.set(0);

            mem.write_obj::<u32>(VIRTIO_BLK_T_IN, request_type_addr)
                .unwrap();
            vq.dtable[1]
                .flags
                .set(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE);

            simulate_queue_and_async_completion_events(&mut block, true);
            assert_eq!(block.metrics.read_count.count(), 1);

            assert_eq!(vq.used.idx.get(), 1);
            assert_eq!(vq.used.ring[0].get().id, 0);
            // Added status byte length.
            assert_eq!(vq.used.ring[0].get().len, vq.dtable[1].len.get() + 1);
            assert_eq!(mem.read_obj::<u32>(status_addr).unwrap(), VIRTIO_BLK_S_OK);
        }
    }

    /// A read of a file that another process is still filling answers with what arrives, and
    /// with an error where a piece does not.
    #[test]
    fn test_read_of_an_arriving_file() {
        use std::os::unix::fs::FileExt;

        use crate::devices::virtio::block::virtio::io::arrival;

        for arrives in [true, false] {
            let file = TempFile::new().unwrap();
            file.as_file().set_len(4096).unwrap();
            let path = file.as_path().to_str().unwrap().to_string();
            let table_path = format!("{path}.arriving");
            let words = [4096, arrival::MISSING].map(u32::to_ne_bytes).concat();
            std::fs::write(&table_path, words).unwrap();
            let mut block =
                crate::devices::virtio::block::virtio::test_utils::default_block_with_path(
                    path,
                    FileEngineType::Sync,
                );
            let mem = default_mem();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), default_interrupt()).unwrap();
            read_blk_req_descriptors(&vq);
            let data_addr = GuestAddress(vq.dtable[1].addr.get());
            mem.write_obj::<u32>(VIRTIO_BLK_T_IN, GuestAddress(vq.dtable[0].addr.get()))
                .unwrap();
            vq.dtable[1].len.set(512);

            let table = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&table_path)
                .unwrap();
            let disk = file.as_file().try_clone().unwrap();
            let filler = std::thread::spawn(move || {
                let started = std::time::Instant::now();
                let mut state = [0; 4];
                while u32::from_ne_bytes(state) != arrival::WANTED {
                    assert!(started.elapsed().as_secs() < 10, "the read did not wait");
                    table.read_exact_at(&mut state, 4).unwrap();
                }
                disk.write_all_at(&[7; 4096], 0).unwrap();
                let state = if arrives {
                    arrival::PRESENT
                } else {
                    arrival::FAILED
                };
                table.write_all_at(&state.to_ne_bytes(), 4).unwrap();
            });
            simulate_queue_event(&mut block, Some(true));
            filler.join().unwrap();

            let status = mem
                .read_obj::<u8>(GuestAddress(vq.dtable[2].addr.get()))
                .unwrap();
            let mut data = [0; 512];
            mem.read_slice(&mut data, data_addr).unwrap();
            if arrives {
                assert_eq!(u32::from(status), VIRTIO_BLK_S_OK);
                assert_eq!(data, [7; 512]);
            } else {
                assert_eq!(u32::from(status), VIRTIO_BLK_S_IOERR);
            }
            std::fs::remove_file(&table_path).unwrap();
        }
    }

    /// A drive that cannot open the table of its new file keeps the old file.
    #[test]
    fn test_an_update_with_a_bad_table_keeps_the_file() {
        use std::os::fd::AsRawFd;

        let engine_fd = |disk: &DiskProperties| match &disk.file_engine {
            FileEngine::Sync(engine) => engine.file().as_raw_fd(),
            _ => unreachable!(),
        };
        let [old, new] = [4096, 8192].map(|size| {
            let file = TempFile::new().unwrap();
            file.as_file().set_len(size).unwrap();
            file
        });
        let path = |file: &TempFile| file.as_path().to_str().unwrap().to_string();
        let mut disk = DiskProperties::new(
            &path(&old),
            false,
            FileEngineType::Sync,
            DiskImageFormat::Raw,
        )
        .unwrap();
        let inode = |fd| {
            std::fs::metadata(format!("/proc/self/fd/{fd}"))
                .unwrap()
                .st_ino()
        };
        let before = inode(engine_fd(&disk));

        let table = format!("{}.arriving", path(&new));
        std::fs::write(&table, [0; 3]).unwrap();
        disk.update(path(&new), false).unwrap_err();
        std::fs::remove_file(&table).unwrap();

        assert_eq!(inode(engine_fd(&disk)), before);
        assert_eq!(disk.nsectors, 4096 >> SECTOR_SHIFT);
        disk.update(path(&new), false).unwrap();
        assert_ne!(inode(engine_fd(&disk)), before);
    }

    #[test]
    fn test_read_write() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), interrupt).unwrap();
            read_blk_req_descriptors(&vq);

            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());
            let data_addr = GuestAddress(vq.dtable[1].addr.get());
            let status_addr = GuestAddress(vq.dtable[2].addr.get());

            let empty_data = vec![0; 512];
            let rand_data = vmm_sys_util::rand::rand_alphanumerics(1024)
                .as_bytes()
                .to_vec();

            // Write with invalid data len (not a multiple of 512).
            {
                mem.write_obj::<u32>(VIRTIO_BLK_T_OUT, request_type_addr)
                    .unwrap();
                // Make data read only, 512 bytes in len, and set the actual value to be written.
                vq.dtable[1].flags.set(VIRTQ_DESC_F_NEXT);
                vq.dtable[1].len.set(511);
                mem.write_slice(&rand_data[..511], data_addr).unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);

                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                assert_eq!(vq.used.ring[0].get().len, 0);

                // Check that the data wasn't written to the file
                let mut buf = [0u8; 512];
                block
                    .disk()
                    .file_engine
                    .file()
                    .seek(SeekFrom::Start(0))
                    .unwrap();
                block
                    .disk()
                    .file_engine
                    .file()
                    .read_exact(&mut buf)
                    .unwrap();
                assert_eq!(buf, empty_data.as_slice());
            }

            // Write from valid address, with an overflowing length.
            {
                let mut block = default_block(engine);

                // Default mem size is 0x10000
                let mem = default_mem();
                let interrupt = default_interrupt();
                let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
                set_queue(&mut block, 0, vq.create_queue());
                block.activate(mem.clone(), interrupt).unwrap();
                read_blk_req_descriptors(&vq);
                let request_type_addr = GuestAddress(vq.dtable[0].addr.get());

                vq.dtable[1].set(0xff00, 0x1000, VIRTQ_DESC_F_NEXT, 2);
                mem.write_obj::<u32>(VIRTIO_BLK_T_OUT, request_type_addr)
                    .unwrap();

                // Mark the next available descriptor.
                vq.avail.idx.set(1);
                vq.used.idx.set(0);

                simulate_queue_and_async_completion_events(&mut block, true);
                assert_eq!(block.metrics.invalid_reqs_count.count(), 1);

                let used_idx = vq.used.idx.get();
                assert_eq!(used_idx, 1);

                let status_addr = GuestAddress(vq.dtable[2].addr.get());
                assert_eq!(
                    u32::from(mem.read_obj::<u8>(status_addr).unwrap()),
                    VIRTIO_BLK_S_IOERR
                );
            }

            // Write.
            {
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());

                mem.write_obj::<u32>(VIRTIO_BLK_T_OUT, request_type_addr)
                    .unwrap();
                // Make data read only, 512 bytes in len, and set the actual value to be written.
                vq.dtable[1].flags.set(VIRTQ_DESC_F_NEXT);
                vq.dtable[1].len.set(512);
                mem.write_slice(&rand_data[..512], data_addr).unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);
                assert_eq!(block.metrics.write_count.count(), 1);

                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                assert_eq!(vq.used.ring[0].get().len, 1);
                assert_eq!(mem.read_obj::<u32>(status_addr).unwrap(), VIRTIO_BLK_S_OK);
            }

            // Read with invalid data len (not a multiple of 512).
            {
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());

                mem.write_obj::<u32>(VIRTIO_BLK_T_IN, request_type_addr)
                    .unwrap();
                vq.dtable[1]
                    .flags
                    .set(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE);
                vq.dtable[1].len.set(511);
                mem.write_slice(empty_data.as_slice(), data_addr).unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);

                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                // The descriptor should have been discarded.
                assert_eq!(vq.used.ring[0].get().len, 0);

                // Check that no data was read.
                let mut buf = [0u8; 512];
                mem.read_slice(&mut buf, data_addr).unwrap();
                assert_eq!(buf, empty_data.as_slice());
            }

            // Read.
            {
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());

                mem.write_obj::<u32>(VIRTIO_BLK_T_IN, request_type_addr)
                    .unwrap();
                vq.dtable[1]
                    .flags
                    .set(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE);
                vq.dtable[1].len.set(512);
                mem.write_slice(empty_data.as_slice(), data_addr).unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);
                assert_eq!(block.metrics.read_count.count(), 1);

                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                // Added status byte length.
                assert_eq!(vq.used.ring[0].get().len, vq.dtable[1].len.get() + 1);
                assert_eq!(mem.read_obj::<u32>(status_addr).unwrap(), VIRTIO_BLK_S_OK);

                // Check that the data is the same that we wrote before
                let mut buf = [0u8; 512];
                mem.read_slice(&mut buf, data_addr).unwrap();
                assert_eq!(buf, &rand_data[..512]);
            }

            // Read with error.
            {
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());

                mem.write_obj::<u32>(VIRTIO_BLK_T_IN, request_type_addr)
                    .unwrap();
                vq.dtable[1]
                    .flags
                    .set(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE);
                mem.write_slice(empty_data.as_slice(), data_addr).unwrap();

                let size = block
                    .disk()
                    .file_engine
                    .file()
                    .seek(SeekFrom::End(0))
                    .unwrap();
                block.disk().file_engine.file().set_len(size / 2).unwrap();
                mem.write_obj(10, GuestAddress(request_type_addr.0 + 8))
                    .unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);

                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                // The descriptor should have been discarded.
                assert_eq!(vq.used.ring[0].get().len, 0);

                // Check that no data was read.
                let mut buf = [0u8; 512];
                mem.read_slice(&mut buf, data_addr).unwrap();
                assert_eq!(buf, empty_data.as_slice());
            }

            // Partial buffer error on read.
            {
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());

                mem.write_obj::<u32>(VIRTIO_BLK_T_IN, request_type_addr)
                    .unwrap();
                vq.dtable[1]
                    .flags
                    .set(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE);

                let size = block
                    .disk()
                    .file_engine
                    .file()
                    .seek(SeekFrom::End(0))
                    .unwrap();
                block.disk().file_engine.file().set_len(size / 2).unwrap();
                // Update sector number: stored at `request_type_addr.0 + 8`
                mem.write_obj(5, GuestAddress(request_type_addr.0 + 8))
                    .unwrap();

                // This will attempt to read past end of file.
                simulate_queue_and_async_completion_events(&mut block, true);

                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);

                // No data since can't read past end of file, only status byte length.
                assert_eq!(vq.used.ring[0].get().len, 1);
                assert_eq!(
                    mem.read_obj::<u32>(status_addr).unwrap(),
                    VIRTIO_BLK_S_IOERR
                );

                // Check that no data was read since we can't read past the end of the file.
                let mut buf = [0u8; 512];
                mem.read_slice(&mut buf, data_addr).unwrap();
                assert_eq!(buf, empty_data.as_slice());
            }

            {
                // Note: this test case only works because when we truncated the file above (with
                // set_len), we did not update the sector count stored in the block device
                // itself (is still 8, even though the file length is 1024 now, e.g. has 2 sectors).
                // Normally, requests that reach past the final sector are rejected by
                // Request::parse.
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());

                mem.write_obj::<u32>(VIRTIO_BLK_T_IN, request_type_addr)
                    .unwrap();
                vq.dtable[1]
                    .flags
                    .set(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE);
                vq.dtable[1].len.set(1024);

                mem.write_obj(1, GuestAddress(request_type_addr.0 + 8))
                    .unwrap();

                block
                    .disk()
                    .file_engine
                    .file()
                    .seek(SeekFrom::Start(512))
                    .unwrap();
                block
                    .disk()
                    .file_engine
                    .file()
                    .write_all(&rand_data[512..])
                    .unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);

                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);

                assert_eq!(
                    mem.read_obj::<u32>(status_addr).unwrap(),
                    VIRTIO_BLK_S_IOERR
                );

                // Check that we correctly read the second file sector.
                let mut buf = [0u8; 512];
                mem.read_slice(&mut buf, data_addr).unwrap();
                assert_eq!(buf, rand_data[512..]);
            }

            // Read at valid address, with an overflowing length.
            {
                let mut block = default_block(engine);

                // Default mem size is 0x10000
                let mem = default_mem();
                let interrupt = default_interrupt();
                let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
                set_queue(&mut block, 0, vq.create_queue());
                block.activate(mem.clone(), interrupt).unwrap();
                read_blk_req_descriptors(&vq);
                vq.dtable[1].set(0xff00, 0x1000, VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE, 2);

                let request_type_addr = GuestAddress(vq.dtable[0].addr.get());

                // Mark the next available descriptor.
                vq.avail.idx.set(1);
                vq.used.idx.set(0);

                mem.write_obj::<u32>(VIRTIO_BLK_T_IN, request_type_addr)
                    .unwrap();
                vq.dtable[1]
                    .flags
                    .set(VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE);

                simulate_queue_and_async_completion_events(&mut block, true);
                assert_eq!(block.metrics.invalid_reqs_count.count(), 1);

                let used_idx = vq.used.idx.get();
                assert_eq!(used_idx, 1);

                let status_addr = GuestAddress(vq.dtable[2].addr.get());
                assert_eq!(
                    u32::from(mem.read_obj::<u8>(status_addr).unwrap()),
                    VIRTIO_BLK_S_IOERR
                );
            }
        }
    }

    #[test]
    fn test_flush() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), interrupt).unwrap();
            read_blk_req_descriptors(&vq);

            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());
            let status_addr = GuestAddress(vq.dtable[2].addr.get());

            // Flush completes successfully without a data descriptor.
            {
                vq.dtable[0].next.set(2);

                mem.write_obj::<u32>(VIRTIO_BLK_T_FLUSH, request_type_addr)
                    .unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);
                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                assert_eq!(vq.used.ring[0].get().len, 1);
                assert_eq!(mem.read_obj::<u32>(status_addr).unwrap(), VIRTIO_BLK_S_OK);
            }

            // Flush completes successfully even with a data descriptor.
            {
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());
                vq.dtable[0].next.set(1);

                mem.write_obj::<u32>(VIRTIO_BLK_T_FLUSH, request_type_addr)
                    .unwrap();

                simulate_queue_and_async_completion_events(&mut block, true);
                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                // status byte length.
                assert_eq!(vq.used.ring[0].get().len, 1);
                assert_eq!(mem.read_obj::<u32>(status_addr).unwrap(), VIRTIO_BLK_S_OK);
            }
        }
    }

    #[test]
    fn test_get_device_id() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), interrupt).unwrap();
            read_blk_req_descriptors(&vq);

            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());
            let data_addr = GuestAddress(vq.dtable[1].addr.get());
            let status_addr = GuestAddress(vq.dtable[2].addr.get());
            let blk_metadata = block.disk().file_engine.file().metadata();

            // Test that the driver receives the correct device id.
            {
                vq.dtable[1].len.set(VIRTIO_BLK_ID_BYTES);

                mem.write_obj::<u32>(VIRTIO_BLK_T_GET_ID, request_type_addr)
                    .unwrap();

                simulate_queue_event(&mut block, Some(true));
                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                assert_eq!(vq.used.ring[0].get().len, 21);
                assert_eq!(mem.read_obj::<u32>(status_addr).unwrap(), VIRTIO_BLK_S_OK);

                let blk_meta = blk_metadata.unwrap();
                let expected_device_id = format!(
                    "{}{}{}",
                    blk_meta.st_dev(),
                    blk_meta.st_rdev(),
                    blk_meta.st_ino()
                );

                let mut buf = [0; VIRTIO_BLK_ID_BYTES as usize];
                mem.read_slice(&mut buf, data_addr).unwrap();
                let chars_to_trim: &[char] = &['\u{0}'];
                let received_device_id = String::from_utf8(buf.to_ascii_lowercase())
                    .unwrap()
                    .trim_matches(chars_to_trim)
                    .to_string();
                assert_eq!(received_device_id, expected_device_id);
            }

            // Test that a device ID request will be discarded, if it fails to provide enough buffer
            // space.
            {
                vq.used.idx.set(0);
                set_queue(&mut block, 0, vq.create_queue());
                vq.dtable[1].len.set(VIRTIO_BLK_ID_BYTES - 1);

                mem.write_obj::<u32>(VIRTIO_BLK_T_GET_ID, request_type_addr)
                    .unwrap();

                simulate_queue_event(&mut block, Some(true));
                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                assert_eq!(vq.used.ring[0].get().len, 0);
            }
        }
    }

    const PAGE: u64 = 0x1000;
    /// The first page after everything that a scattered request puts into memory besides data.
    const SCATTERED_DATA: u64 = 0x10_0000;

    /// Pieces of `count` lengths that are no multiple of a sector or a page, whose sum is a multiple
    /// of a sector, each on two pages of its own that it does not fill. In memory they lie in the
    /// opposite order of the disk.
    fn scattered_pieces(count: u32) -> Vec<(u64, u32)> {
        let mut pieces: Vec<_> = (0..count)
            .map(|i| {
                let slot = SCATTERED_DATA + u64::from(count - 1 - i) * 3 * PAGE;
                (slot + 100 + u64::from(i), 4000 + i)
            })
            .collect();
        let sum: u32 = pieces.iter().map(|piece| piece.1).sum();
        pieces.last_mut().unwrap().1 += sum.next_multiple_of(SECTOR_SIZE) - sum;
        pieces
    }

    /// A block device on `disk`, and guest memory for it that tracks dirty pages.
    fn scattered_block(disk: &TempFile, engine: FileEngineType) -> (VirtioBlock, GuestMemoryMmap) {
        let path = disk.as_path().to_str().unwrap().to_string();
        let mut config = default_config(path.clone(), engine);
        // Drives with the same id share their metrics.
        config.drive_id = path;
        let mem = single_region_mem_dirty_tracking(0x100_0000);
        (VirtioBlock::new(config).unwrap(), mem)
    }

    /// Runs the request that is available in `vq` and returns its used length and its status.
    fn run_scattered(block: &mut VirtioBlock, mem: &GuestMemoryMmap, vq: &VirtQueue) -> (u32, u32) {
        set_queue(block, 0, vq.create_queue());
        block.activate(mem.clone(), default_interrupt()).unwrap();
        mem.reset_dirty();
        simulate_queue_and_async_completion_events(block, true);
        block.commit_dirty();
        assert_eq!(vq.used.idx.get(), 1);
        assert_eq!(vq.used.ring[0].get().id, 0);
        let status: u8 = mem.read_obj(SCATTERED_STATUS_ADDR).unwrap();
        (vq.used.ring[0].get().len, u32::from(status))
    }

    /// Asserts that the data area of guest memory holds `data` in `pieces` and 0 elsewhere, and
    /// that exactly the pages of `pieces` are dirty.
    fn assert_scattered(mem: &GuestMemoryMmap, pieces: &[(u64, u32)], data: &[u8]) {
        let mut expected = vec![0; 0x100_0000 - u64_to_usize(SCATTERED_DATA)];
        let mut dirty = std::collections::BTreeSet::new();
        let mut done = 0;
        for &(addr, len) in pieces {
            let start = u64_to_usize(addr - SCATTERED_DATA);
            let len = (len as usize).min(data.len() - done);
            expected[start..start + len].copy_from_slice(&data[done..done + len]);
            done += len;
            if len > 0 {
                dirty.extend(addr / PAGE..=(addr + len as u64 - 1) / PAGE);
            }
        }
        assert_eq!(done, data.len());
        let mut actual = vec![0; expected.len()];
        mem.read_slice(&mut actual, GuestAddress(SCATTERED_DATA))
            .unwrap();
        assert!(actual == expected, "wrong contents of guest memory");
        for page in SCATTERED_DATA / PAGE..0x100_0000 / PAGE {
            let slice = mem.get_slice(GuestAddress(page * PAGE), 1).unwrap();
            assert_eq!(
                slice.bitmap().dirty_at(0),
                dirty.contains(&page),
                "{page:#x}"
            );
        }
    }

    #[test]
    fn test_read_into_several_pieces() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            for count in [1, 2, u32::from(BLOCK_SEG_MAX)] {
                let pieces = scattered_pieces(count);
                let len: u32 = pieces.iter().map(|piece| piece.1).sum();
                let disk = TempFile::new().unwrap();
                let contents = vmm_sys_util::rand::rand_bytes(len as usize + 1024);
                disk.as_file().write_all(&contents).unwrap();
                let (mut block, mem) = scattered_block(&disk, engine);
                let vq = VirtQueue::new(GuestAddress(0), &mem, BLOCK_QUEUE_SIZE);

                let header = RequestHeader::new(VIRTIO_BLK_T_IN, 1);
                set_scattered_request(&vq, header, &pieces, VIRTQ_DESC_F_WRITE);
                assert_eq!(
                    run_scattered(&mut block, &mem, &vq),
                    (len + 1, VIRTIO_BLK_S_OK)
                );
                assert_scattered(&mem, &pieces, &contents[512..][..len as usize]);
                assert_eq!(block.metrics.read_count.count(), 1);
                assert_eq!(block.metrics.read_bytes.count(), u64::from(len));
            }
        }
    }

    #[test]
    fn test_write_from_several_pieces() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            for count in [1, 2, u32::from(BLOCK_SEG_MAX)] {
                let pieces = scattered_pieces(count);
                let len: u32 = pieces.iter().map(|piece| piece.1).sum();
                let disk = TempFile::new().unwrap();
                disk.as_file().set_len(u64::from(len) + 1024).unwrap();
                let (mut block, mem) = scattered_block(&disk, engine);
                let vq = VirtQueue::new(GuestAddress(0), &mem, BLOCK_QUEUE_SIZE);

                let mut expected = vec![0; 512];
                for &(addr, len) in &pieces {
                    let data = vmm_sys_util::rand::rand_bytes(len as usize);
                    mem.write_slice(&data, GuestAddress(addr)).unwrap();
                    expected.extend(data);
                }
                expected.extend([0; 512]);
                let header = RequestHeader::new(VIRTIO_BLK_T_OUT, 1);
                set_scattered_request(&vq, header, &pieces, 0);
                assert_eq!(run_scattered(&mut block, &mem, &vq), (1, VIRTIO_BLK_S_OK));
                let actual = std::fs::read(disk.as_path()).unwrap();
                assert!(actual == expected, "wrong contents of the disk");
                assert_eq!(block.metrics.write_count.count(), 1);
                assert_eq!(block.metrics.write_bytes.count(), u64::from(len));
            }
        }
    }

    #[test]
    fn test_a_piece_outside_guest_memory_fails_the_whole_request() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            // Wholly outside, and across the end.
            for bad in [(0x100_0000, 512), (0x100_0000 - 256, 512)] {
                let pieces = [(SCATTERED_DATA, 512), bad, (SCATTERED_DATA + PAGE, 512)];
                let disk = TempFile::new().unwrap();
                disk.as_file().write_all(&[0x5a; 4096]).unwrap();

                let (mut block, mem) = scattered_block(&disk, engine);
                let vq = VirtQueue::new(GuestAddress(0), &mem, BLOCK_QUEUE_SIZE);
                let header = RequestHeader::new(VIRTIO_BLK_T_IN, 0);
                set_scattered_request(&vq, header, &pieces, VIRTQ_DESC_F_WRITE);
                assert_eq!(
                    run_scattered(&mut block, &mem, &vq),
                    (1, VIRTIO_BLK_S_IOERR)
                );
                assert_scattered(&mem, &pieces[..1], &[]);

                let (mut block, mem) = scattered_block(&disk, engine);
                let vq = VirtQueue::new(GuestAddress(0), &mem, BLOCK_QUEUE_SIZE);
                let header = RequestHeader::new(VIRTIO_BLK_T_OUT, 0);
                set_scattered_request(&vq, header, &pieces, 0);
                assert_eq!(
                    run_scattered(&mut block, &mem, &vq),
                    (1, VIRTIO_BLK_S_IOERR)
                );
                assert_eq!(std::fs::read(disk.as_path()).unwrap(), [0x5a; 4096]);
            }
        }
    }

    /// A guest may name the same memory twice. What it then holds is the guest's problem, and the
    /// rest of its memory is not touched.
    #[test]
    fn test_overlapping_pieces() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let disk = TempFile::new().unwrap();
            disk.as_file().write_all(&[0x5a; 4096]).unwrap();
            let (mut block, mem) = scattered_block(&disk, engine);
            let vq = VirtQueue::new(GuestAddress(0), &mem, BLOCK_QUEUE_SIZE);
            let at = SCATTERED_DATA + 256;
            let header = RequestHeader::new(VIRTIO_BLK_T_IN, 0);
            set_scattered_request(
                &vq,
                header,
                &[(at, 1024), (at + 512, 1024), (at, 1024)],
                VIRTQ_DESC_F_WRITE,
            );
            assert_eq!(
                run_scattered(&mut block, &mem, &vq),
                (3 * 1024 + 1, VIRTIO_BLK_S_OK)
            );
            assert_scattered(&mem, &[(at, 1536)], &[0x5a; 1536]);
        }
    }

    /// The file is shorter than the disk that the guest was told of, and ends in the second piece.
    #[test]
    fn test_a_short_read_into_several_pieces() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let pieces = [
                (SCATTERED_DATA, 4096),
                (SCATTERED_DATA + 2 * PAGE, 8192),
                (SCATTERED_DATA + 5 * PAGE, 4096),
            ];
            let disk = TempFile::new().unwrap();
            let contents = vmm_sys_util::rand::rand_bytes(4 * 4096);
            disk.as_file().write_all(&contents).unwrap();
            let (mut block, mem) = scattered_block(&disk, engine);
            disk.as_file().set_len(5000).unwrap();
            let vq = VirtQueue::new(GuestAddress(0), &mem, BLOCK_QUEUE_SIZE);
            let header = RequestHeader::new(VIRTIO_BLK_T_IN, 0);
            set_scattered_request(&vq, header, &pieces, VIRTQ_DESC_F_WRITE);
            let (_, status) = run_scattered(&mut block, &mem, &vq);
            assert_eq!(status, VIRTIO_BLK_S_IOERR);
            assert_scattered(&mem, &pieces, &contents[..5000]);
        }
    }

    #[test]
    fn test_get_device_id_into_several_pieces() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let disk = TempFile::new().unwrap();
            disk.as_file().set_len(4096).unwrap();
            let (mut block, mem) = scattered_block(&disk, engine);
            let image_id = block.disk().image_id;
            let vq = VirtQueue::new(GuestAddress(0), &mem, BLOCK_QUEUE_SIZE);
            let pieces = [
                (SCATTERED_DATA + PAGE - 7, 7),
                (SCATTERED_DATA + 3 * PAGE, 13),
            ];
            let header = RequestHeader::new(VIRTIO_BLK_T_GET_ID, 0);
            set_scattered_request(&vq, header, &pieces, VIRTQ_DESC_F_WRITE);
            assert_eq!(
                run_scattered(&mut block, &mem, &vq),
                (VIRTIO_BLK_ID_BYTES + 1, VIRTIO_BLK_S_OK)
            );
            assert_scattered(&mem, &pieces, &image_id);
        }
    }

    fn add_flush_requests_batch(block: &mut VirtioBlock, vq: &VirtQueue, count: u16) {
        let mem = vq.memory();
        vq.avail.idx.set(0);
        vq.used.idx.set(0);
        set_queue(block, 0, vq.create_queue());

        let hdr_addr = vq
            .end()
            .checked_align_up(std::mem::align_of::<RequestHeader>() as u64)
            .unwrap();
        // Write request header. All requests will use the same header.
        mem.write_obj(RequestHeader::new(VIRTIO_BLK_T_FLUSH, 0), hdr_addr)
            .unwrap();

        let mut status_addr = hdr_addr
            .checked_add(std::mem::size_of::<RequestHeader>() as u64)
            .unwrap()
            .checked_align_up(4)
            .unwrap();

        for i in 0..count {
            let idx = i * 2;

            let hdr_desc = &vq.dtable[idx as usize];
            hdr_desc.addr.set(hdr_addr.0);
            hdr_desc.flags.set(VIRTQ_DESC_F_NEXT);
            hdr_desc.next.set(idx + 1);

            let status_desc = &vq.dtable[idx as usize + 1];
            status_desc.addr.set(status_addr.0);
            status_desc.flags.set(VIRTQ_DESC_F_WRITE);
            status_desc.len.set(4);
            status_addr = status_addr.checked_add(4).unwrap();

            vq.avail.ring[i as usize].set(idx);
            vq.avail.idx.set(i + 1);
        }
    }

    fn check_flush_requests_batch(count: u16, vq: &VirtQueue) {
        let used_idx = vq.used.idx.get();
        assert_eq!(used_idx, count);

        for i in 0..count {
            let used = vq.used.ring[i as usize].get();
            let status_addr = vq.dtable[used.id as usize + 1].addr.get();
            assert_eq!(used.len, 1);
            assert_eq!(
                u32::from(
                    vq.memory()
                        .read_obj::<u8>(GuestAddress(status_addr))
                        .unwrap(),
                ),
                VIRTIO_BLK_S_OK
            );
        }
    }

    #[test]
    fn test_io_engine_throttling() {
        // FullSQueue BlockError
        {
            let mut block = default_block(FileEngineType::Async);

            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, IO_URING_NUM_ENTRIES * 4);
            block.resources_mut()[0].queue = vq.create_queue();
            block.activate(mem.clone(), interrupt).unwrap();

            // Run scenario that doesn't trigger FullSq BlockError: Add sq_size flush requests.
            add_flush_requests_batch(&mut block, &vq, IO_URING_NUM_ENTRIES);
            simulate_queue_event(&mut block, Some(false));
            assert!(!block.resources()[0].is_io_engine_throttled);
            simulate_async_completion_event(&mut block, true);
            check_flush_requests_batch(IO_URING_NUM_ENTRIES, &vq);

            // Run scenario that triggers FullSqError : Add sq_size + 10 flush requests.
            add_flush_requests_batch(&mut block, &vq, IO_URING_NUM_ENTRIES + 10);
            simulate_queue_event(&mut block, Some(false));
            assert!(block.resources()[0].is_io_engine_throttled);
            // When the async_completion_event is triggered:
            // 1. sq_size requests should be processed processed.
            // 2. is_io_engine_throttled should be set back to false.
            // 3. process_queue() should be called again.
            simulate_async_completion_event(&mut block, true);
            assert!(!block.resources()[0].is_io_engine_throttled);
            check_flush_requests_batch(IO_URING_NUM_ENTRIES, &vq);
            // check that process_queue() was called again resulting in the processing of the
            // remaining 10 ops.
            simulate_async_completion_event(&mut block, true);
            assert!(!block.resources()[0].is_io_engine_throttled);
            check_flush_requests_batch(IO_URING_NUM_ENTRIES + 10, &vq);
        }

        // FullCQueue BlockError
        {
            let mut block = default_block(FileEngineType::Async);

            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, IO_URING_NUM_ENTRIES * 4);
            block.resources_mut()[0].queue = vq.create_queue();
            block.activate(mem.clone(), interrupt).unwrap();

            // Run scenario that triggers FullCqError. Push 2 * IO_URING_NUM_ENTRIES and wait for
            // completion. Then try to push another entry.
            add_flush_requests_batch(&mut block, &vq, IO_URING_NUM_ENTRIES);
            simulate_queue_event(&mut block, Some(false));
            assert!(!block.resources()[0].is_io_engine_throttled);
            thread::sleep(Duration::from_millis(150));
            add_flush_requests_batch(&mut block, &vq, IO_URING_NUM_ENTRIES);
            simulate_queue_event(&mut block, Some(false));
            assert!(!block.resources()[0].is_io_engine_throttled);
            thread::sleep(Duration::from_millis(150));

            add_flush_requests_batch(&mut block, &vq, 1);
            simulate_queue_event(&mut block, Some(false));
            assert!(block.resources()[0].is_io_engine_throttled);
            simulate_async_completion_event(&mut block, true);
            assert!(!block.resources()[0].is_io_engine_throttled);
            check_flush_requests_batch(IO_URING_NUM_ENTRIES * 2, &vq);
        }
    }

    #[test]
    fn test_prepare_save() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);

            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            block.resources_mut()[0].queue = vq.create_queue();
            block.activate(mem.clone(), interrupt).unwrap();

            // Add a batch of flush requests.
            add_flush_requests_batch(&mut block, &vq, 5);
            simulate_queue_event(&mut block, None);
            block.prepare_save();

            // Check that all the pending flush requests were processed during `prepare_save()`.
            check_flush_requests_batch(5, &vq);
        }
    }

    #[test]
    fn test_bandwidth_rate_limiter() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            read_blk_req_descriptors(&vq);

            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());
            let data_addr = GuestAddress(vq.dtable[1].addr.get());
            let status_addr = GuestAddress(vq.dtable[2].addr.get());

            // Create bandwidth rate limiter that allows only 5120 bytes/s with bucket size of 8
            // bytes.
            let clock = MockClock::new();
            let mut rl = RateLimiter::new_mocked(512, 0, 100, 0, 0, 0, &clock);
            // Use up the budget.
            assert!(rl.consume(512, TokenType::Bytes));

            set_rate_limiter(&mut block, rl);
            block.activate(mem.clone(), interrupt).unwrap();

            mem.write_obj::<u32>(VIRTIO_BLK_T_OUT, request_type_addr)
                .unwrap();
            // Make data read only, 512 bytes in len, and set the actual value to be written
            vq.dtable[1].flags.set(VIRTQ_DESC_F_NEXT);
            vq.dtable[1].len.set(512);
            mem.write_obj::<u64>(123_456_789, data_addr).unwrap();

            // Following write procedure should fail because of bandwidth rate limiting.
            {
                // Trigger the attempt to write.
                simulate_queue_event(&mut block, Some(false));
                assert_eq!(block.metrics.rate_limiter_throttled_events.count(), 1);

                // Assert that limiter is blocked.
                assert!(block.lock_rate_limiter().is_blocked());
                // Make sure the data is still queued for processing.
                assert_eq!(vq.used.idx.get(), 0);
            }

            // Advance the shared virtual clock past the refill timer (100ms).
            clock.advance(Duration::from_millis(100));

            // Following write procedure should succeed because bandwidth should now be available.
            {
                block.process_rate_limiter_event();
                assert_eq!(block.metrics.rate_limiter_throttled_events.count(), 1);
                // Validate the rate_limiter is no longer blocked.
                assert!(!block.lock_rate_limiter().is_blocked());
                // Complete async IO ops if needed
                simulate_async_completion_event(&mut block, true);

                // Make sure the data queue advanced.
                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                assert_eq!(vq.used.ring[0].get().len, 1);
                assert_eq!(mem.read_obj::<u32>(status_addr).unwrap(), VIRTIO_BLK_S_OK);
            }
        }
    }

    #[test]
    fn test_ops_rate_limiter() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            read_blk_req_descriptors(&vq);

            let request_type_addr = GuestAddress(vq.dtable[0].addr.get());
            let data_addr = GuestAddress(vq.dtable[1].addr.get());
            let status_addr = GuestAddress(vq.dtable[2].addr.get());

            // Create ops rate limiter that allows only 10 ops/s with bucket size of 1 ops.
            let clock = MockClock::new();
            let mut rl = RateLimiter::new_mocked(0, 0, 0, 1, 0, 100, &clock);
            // Use up the budget.
            assert!(rl.consume(1, TokenType::Ops));

            set_rate_limiter(&mut block, rl);
            block.activate(mem.clone(), interrupt).unwrap();

            mem.write_obj::<u32>(VIRTIO_BLK_T_OUT, request_type_addr)
                .unwrap();
            // Make data read only, 512 bytes in len, and set the actual value to be written.
            vq.dtable[1].flags.set(VIRTQ_DESC_F_NEXT);
            vq.dtable[1].len.set(512);
            mem.write_obj::<u64>(123_456_789, data_addr).unwrap();

            // Following write procedure should fail because of ops rate limiting.
            {
                // Trigger the attempt to write.
                simulate_queue_event(&mut block, Some(false));
                assert_eq!(block.metrics.rate_limiter_throttled_events.count(), 1);

                // Assert that limiter is blocked.
                assert!(block.lock_rate_limiter().is_blocked());
                // Make sure the data is still queued for processing.
                assert_eq!(vq.used.idx.get(), 0);
            }

            // Do a second write that still fails but this time on the fast path.
            {
                // Trigger the attempt to write.
                simulate_queue_event(&mut block, Some(false));
                assert_eq!(block.metrics.rate_limiter_throttled_events.count(), 2);

                // Assert that limiter is blocked.
                assert!(block.lock_rate_limiter().is_blocked());
                // Make sure the data is still queued for processing.
                assert_eq!(vq.used.idx.get(), 0);
            }

            // Advance the shared virtual clock past the refill timer (100ms).
            clock.advance(Duration::from_millis(100));

            // Following write procedure should succeed because ops budget should now be available.
            {
                block.process_rate_limiter_event();
                assert_eq!(block.metrics.rate_limiter_throttled_events.count(), 2);
                // Validate the rate_limiter is no longer blocked.
                assert!(!block.lock_rate_limiter().is_blocked());
                // Complete async IO ops if needed
                simulate_async_completion_event(&mut block, true);

                // Make sure the data queue advanced.
                assert_eq!(vq.used.idx.get(), 1);
                assert_eq!(vq.used.ring[0].get().id, 0);
                assert_eq!(vq.used.ring[0].get().len, 1);
                assert_eq!(mem.read_obj::<u32>(status_addr).unwrap(), VIRTIO_BLK_S_OK);
            }
        }
    }

    #[test]
    fn test_update_disk_image() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_block(engine);
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem, interrupt).unwrap();
            let f = TempFile::new().unwrap();
            let path = f.as_path();
            let mdata = metadata(path).unwrap();
            let mut id = vec![0; VIRTIO_BLK_ID_BYTES as usize];
            let str_id = format!("{}{}{}", mdata.st_dev(), mdata.st_rdev(), mdata.st_ino());
            let part_id = str_id.as_bytes();
            id[..cmp::min(part_id.len(), VIRTIO_BLK_ID_BYTES as usize)].clone_from_slice(
                &part_id[..cmp::min(part_id.len(), VIRTIO_BLK_ID_BYTES as usize)],
            );

            block
                .update_disk_image(String::from(path.to_str().unwrap()))
                .unwrap();

            assert_eq!(block.config().path_on_host, path.to_str().unwrap());
            assert_eq!(
                block.disk().file_engine.file().metadata().unwrap().st_ino(),
                mdata.st_ino()
            );
            assert_eq!(block.disk().image_id, id.as_slice());
        }
    }

    #[test]
    fn test_threaded_activation() {
        let mut block = default_threaded_block(FileEngineType::Sync);
        let mem = default_mem();
        let interrupt = default_interrupt();
        let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
        set_queue(&mut block, 0, vq.create_queue());

        block.activate(mem.clone(), interrupt).unwrap();

        assert!(block.is_threaded_active());
        assert_eq!(block.num_queues(), usize::from(DEFAULT_BLOCK_NUM_QUEUES));
        assert_eq!(block.queue_config(0).unwrap().size, vq.size());
        assert!(block.queue_config_mut(0).is_some());
        assert!(block.queue_event(0).is_some());
    }

    #[test]
    fn test_threaded_update_disk_error() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_threaded_block(engine);
            let original_config = block.config();
            let original_capacity = block.config_space.capacity;

            let mem = default_mem();
            let interrupt = default_interrupt();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.activate(mem.clone(), interrupt.clone()).unwrap();

            let mut missing_disk = TempFile::new().unwrap();
            let missing_path = missing_disk.as_path().to_str().unwrap().to_string();
            missing_disk.remove().unwrap();

            assert!(block.update_disk_image(missing_path).is_err());
            assert_eq!(block.config(), original_config);
            assert_eq!(block.config_space.capacity, original_capacity);
            assert!(!interrupt.has_pending_interrupt(VirtioInterruptType::Config));
        }
    }

    #[test]
    fn test_threaded_rate_limiter() {
        let mut block = default_threaded_block(FileEngineType::Sync);
        let mem = default_mem();
        let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
        set_queue(&mut block, 0, vq.create_queue());
        block.activate(mem.clone(), default_interrupt()).unwrap();

        let bandwidth = TokenBucket::new(1000, 1001, 1002).unwrap();
        let ops = TokenBucket::new(1003, 1004, 1005).unwrap();
        block.update_rate_limiter(BucketUpdate::Update(bandwidth), BucketUpdate::Update(ops));

        // Reset the device before reactivation.
        assert!(block.reset());
        assert_eq!(
            block.config().rate_limiter,
            RateLimiterConfig::from(&*block.lock_rate_limiter()).into_option()
        );

        set_queue(&mut block, 0, vq.create_queue());
        block.activate(mem, default_interrupt()).unwrap();
        block.update_rate_limiter(BucketUpdate::Disabled, BucketUpdate::Disabled);

        assert!(block.reset());
        assert_eq!(block.config().rate_limiter, None);
        assert!(block.lock_rate_limiter().bandwidth().is_none());
        assert!(block.lock_rate_limiter().ops().is_none());
    }

    /// Whether the page holding `vq`'s used ring is marked dirty in `mem`'s bitmap.
    fn used_ring_dirty(mem: &GuestMemoryMmap, vq: &VirtQueue) -> bool {
        use vm_memory::GuestMemoryBackend;

        use crate::utils::u64_to_usize;
        use crate::vstate::memory::Bitmap;

        mem.find_region(GuestAddress(0))
            .unwrap()
            .bitmap()
            .dirty_at(u64_to_usize(vq.used_start().raw_value()))
    }

    /// Commits while queue 0's worker runs, then has the worker complete a request. Returns with
    /// the worker paused and its used ring write recorded but not committed.
    fn complete_request_after_commit(
        block: &mut VirtioBlock,
        mem: &GuestMemoryMmap,
        vq: &VirtQueue,
    ) {
        use crate::vstate::memory::GuestMemoryExtension;

        // A running worker answers a commit request too.
        block.commit_dirty();

        block.prepare_save();
        read_blk_req_descriptors(vq);
        vq.dtable[1].len.set(VIRTIO_BLK_ID_BYTES);
        mem.write_obj::<u32>(VIRTIO_BLK_T_GET_ID, GuestAddress(vq.dtable[0].addr.get()))
            .unwrap();
        mem.reset_dirty();
        block.kick();
        block.prepare_save();
        assert_eq!(vq.used.idx.get(), 1);
        assert!(!used_ring_dirty(mem, vq));
    }

    #[test]
    fn test_queue_dirty_readiness() {
        use crate::test_utils::single_region_mem_dirty_tracking;

        // Queue 1 is never enabled by the driver, so only queue 0 has a used ring to report.
        let mut block = default_mq_block(FileEngineType::Sync, 2);
        let mem = single_region_mem_dirty_tracking(0x10000);
        let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
        set_queue(&mut block, 0, vq.create_queue());
        assert!(block.queue_config(0).unwrap().ready);
        assert!(!block.queue_config(1).unwrap().ready);
        block.activate(mem.clone(), default_interrupt()).unwrap();

        complete_request_after_commit(&mut block, &mem, &vq);

        // The worker records its used ring writes; a commit reports them.
        block.commit_dirty();
        assert!(used_ring_dirty(&mem, &vq));
    }

    #[test]
    fn test_threaded_drop_commits_dirty() {
        use crate::test_utils::single_region_mem_dirty_tracking;

        let mut block = default_threaded_block(FileEngineType::Sync);
        let mem = single_region_mem_dirty_tracking(0x10000);
        let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
        set_queue(&mut block, 0, vq.create_queue());
        block.activate(mem.clone(), default_interrupt()).unwrap();

        // As on teardown, the VMM commits while the worker runs, the worker then completes a
        // request, and it is still running when the device is dropped.
        complete_request_after_commit(&mut block, &mem, &vq);
        block.kick();

        // The worker commits the used ring write before it drops the queue.
        drop(block);
        assert!(used_ring_dirty(&mem, &vq));
    }

    #[test]
    fn test_threaded_resume() {
        let mut block = default_threaded_block(FileEngineType::Sync);
        let mem = default_mem();
        let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
        set_queue(&mut block, 0, vq.create_queue());
        block.activate(mem.clone(), default_interrupt()).unwrap();

        block.prepare_save();
        read_blk_req_descriptors(&vq);
        let request_type_addr = GuestAddress(vq.dtable[0].addr.get());
        let status_addr = GuestAddress(vq.dtable[2].addr.get());
        vq.dtable[1].len.set(VIRTIO_BLK_ID_BYTES);
        mem.write_obj::<u32>(VIRTIO_BLK_T_GET_ID, request_type_addr)
            .unwrap();

        block.kick();
        // A second pause waits until the resumed worker has processed its queue.
        block.prepare_save();

        assert_eq!(vq.used.idx.get(), 1);
        assert_eq!(vq.used.ring[0].get().id, 0);
        assert_eq!(vq.used.ring[0].get().len, VIRTIO_BLK_ID_BYTES + 1);
        assert_eq!(mem.read_obj::<u32>(status_addr).unwrap(), VIRTIO_BLK_S_OK);
    }

    #[test]
    fn test_threaded_reset_paused() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_threaded_block(engine);
            let mem = default_mem();
            let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
            set_queue(&mut block, 0, vq.create_queue());
            block.set_acked_features(1);
            block.activate(mem, default_interrupt()).unwrap();
            block.prepare_save();

            assert!(block.reset());
            assert!(!block.is_activated());
            assert_eq!(block.acked_features(), 0);
            assert!(!block.queue_config(0).unwrap().ready);
        }
    }

    // The worker thread dies asynchronously, so the panic can come from `start` or from
    // `reset`. Both name the block worker.
    #[test]
    #[should_panic(expected = "block worker")]
    fn test_threaded_worker_failure() {
        let mut block = default_block(FileEngineType::Sync);
        block.config.num_queues = NonZeroU16::new(1);
        block
            .spawn_worker(Arc::new(vec![0; BPF_MAX_LEN + 1]))
            .unwrap();

        let mem = default_mem();
        let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
        set_queue(&mut block, 0, vq.create_queue());
        block.set_acked_features(1);
        block.activate(mem, default_interrupt()).unwrap();

        block.reset();
    }

    #[test]
    fn test_num_queues() {
        let block = default_block(FileEngineType::Sync);
        assert_eq!(block.num_queues(), 1);
        assert_eq!(u16::from_le(block.config_space.num_queues), 1);
        assert_ne!(block.avail_features() & (1u64 << VIRTIO_BLK_F_MQ), 0);

        let block = default_mq_block(FileEngineType::Sync, 3);
        assert_eq!(block.num_queues(), 3);
        assert_eq!(u16::from_le(block.config_space.num_queues), 3);
        assert_ne!(block.avail_features() & (1u64 << VIRTIO_BLK_F_MQ), 0);
        for idx in 0u16..3 {
            assert_eq!(block.resources()[usize::from(idx)].queue_idx, idx);
            assert!(block.queue_config(usize::from(idx)).is_some());
            assert!(block.queue_event(usize::from(idx)).is_some());
        }
        assert!(block.queue_config(3).is_none());
        assert!(block.queue_event(3).is_none());
    }

    #[test]
    fn test_mq_activate_reset() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_mq_block(engine, 2);
            let mem = default_mem();
            let vq0 = VirtQueue::new(GuestAddress(0), &mem, 16);
            let vq1 = VirtQueue::new(GuestAddress(0x4000), &mem, 16);
            set_queue(&mut block, 0, vq0.create_queue());
            set_queue(&mut block, 1, vq1.create_queue());
            block.activate(mem.clone(), default_interrupt()).unwrap();
            assert!(block.is_threaded_active());
            assert!(block.queue_config(1).unwrap().ready);

            assert!(block.reset());
            assert!(!block.queue_config(1).unwrap().ready);
            let BlockRuntimeState::Configuring(resources, worker_handles) = &block.state else {
                panic!("reset must leave the block device configuring");
            };
            assert_eq!(resources.len(), 2);
            assert_eq!(worker_handles.len(), 2);

            set_queue(&mut block, 0, vq0.create_queue());
            set_queue(&mut block, 1, vq1.create_queue());
            block.activate(mem, default_interrupt()).unwrap();
            assert!(block.is_threaded_active());
        }
    }

    #[test]
    fn test_mq_update_disk() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            let mut block = default_mq_block(engine, 2);

            // Before activation, every queue's disk is updated on the VMM thread.
            let disk = TempFile::new().unwrap();
            disk.as_file().set_len(0x2000).unwrap();
            let disk_path = disk.as_path().to_str().unwrap().to_string();
            block.update_disk_image(disk_path.clone()).unwrap();
            assert_eq!(u64::from_le(block.config_space.capacity), 16);
            for resources in block.resources() {
                assert_eq!(resources.disk.nsectors, 16);
            }

            // Once active, every worker is updated.
            let mem = default_mem();
            let interrupt = default_interrupt();
            let vqs = [
                VirtQueue::new(GuestAddress(0), &mem, 16),
                VirtQueue::new(GuestAddress(0x4000), &mem, 16),
            ];
            for (idx, vq) in vqs.iter().enumerate() {
                set_queue(&mut block, idx, vq.create_queue());
            }
            block.activate(mem, interrupt.clone()).unwrap();
            let disk = TempFile::new().unwrap();
            disk.as_file().set_len(0x3000).unwrap();
            let disk_path = disk.as_path().to_str().unwrap().to_string();
            block.update_disk_image(disk_path.clone()).unwrap();
            assert_eq!(block.config().path_on_host, disk_path);
            assert_eq!(u64::from_le(block.config_space.capacity), 24);
            assert!(
                interrupt.has_pending_interrupt(VirtioInterruptType::Config),
                "updating an active disk must notify the guest"
            );

            assert!(block.reset());
            for resources in block.resources() {
                assert_eq!(resources.disk.nsectors, 24);
            }
        }
    }

    #[test]
    fn test_reset_and_reactivation() {
        for engine in [FileEngineType::Sync, FileEngineType::Async] {
            for threaded in [false, true] {
                let mut block = default_block(engine);
                if threaded {
                    block.config.num_queues = NonZeroU16::new(1);
                    block.spawn_worker(Arc::new(vec![])).unwrap();
                }

                let mem = default_mem();
                let vq = VirtQueue::new(GuestAddress(0), &mem, 16);
                set_queue(&mut block, 0, vq.create_queue());
                block.set_acked_features(1);
                block.activate(mem.clone(), default_interrupt()).unwrap();

                assert!(block.is_activated());
                assert_eq!(block.is_threaded_active(), threaded);
                assert!(block.reset());
                assert!(!block.is_activated());
                assert_eq!(block.acked_features(), 0);
                assert!(!block.queue_config(0).unwrap().ready);
                let BlockRuntimeState::Configuring(_, worker_handles) = &block.state else {
                    panic!("reset must leave the block device configuring");
                };
                assert_eq!(!worker_handles.is_empty(), threaded);

                set_queue(&mut block, 0, vq.create_queue());
                block.activate(mem, default_interrupt()).unwrap();
                assert!(block.is_activated());
                assert_eq!(block.is_threaded_active(), threaded);
            }
        }
    }
}
