// Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Defines state structures for saving/restoring a Firecracker microVM.

use std::fmt::Debug;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::mem::forget;
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::utils::Version;
use serde::{Deserialize, Serialize};
use userfaultfd::{FeatureFlags, Uffd, UffdBuilder};
use vmm_sys_util::sock_ctrl_msg::ScmSocket;

#[cfg(target_arch = "aarch64")]
use crate::arch::aarch64::vcpu::get_manufacturer_id_from_host;
use crate::builder::{self, BuildMicrovmFromSnapshotError};
use crate::cpu_config::templates::StaticCpuTemplate;
#[cfg(target_arch = "x86_64")]
use crate::cpu_config::x86_64::cpuid::CpuidTrait;
#[cfg(target_arch = "x86_64")]
use crate::cpu_config::x86_64::cpuid::common::get_vendor_id_from_host;
use crate::device_manager::persist::{DeviceStates, VirtioDeviceState};
use crate::device_manager::{DevicePersistError, DevicesState};
// Re-exported so external crates inspecting a `MicrovmState` snapshot can match on the
// serialised virtio transport variant.
pub use crate::device_manager::VirtioDevicesState;
use crate::devices::virtio::block::persist::BlockState;
use crate::devices::virtio::device::VirtioDeviceType;
use crate::logger::{info, warn};
use crate::resources::VmResources;
use crate::seccomp::BpfThreadMap;
use crate::snapshot::Snapshot;
use crate::utils::u64_to_usize;
use crate::vmm_config::boot_source::BootSourceConfig;
use crate::vmm_config::instance_info::InstanceInfo;
use crate::vmm_config::machine_config::{HugePageConfig, MachineConfigError, MachineConfigUpdate};
use crate::vmm_config::memory_hotplug::MemoryHotplugConfigError;
use crate::vmm_config::snapshot::{
    CreateSnapshotParams, LoadSnapshotParams, MemBackendType, NetworkOverride, SnapshotType,
};
use crate::vstate::kvm::KvmState;
use crate::vstate::memory::{
    self, BackingFileSystem, GuestMemoryState, GuestRegionMmap, GuestRegionType, MemoryError,
};
use crate::vstate::vcpu::{VcpuSendEventError, VcpuState};
use crate::vstate::vm::{VmError, VmState};
use crate::{EventManager, Vmm, vstate};

// The existing fcvm wire greeting is declared protocol V1 here. Any incompatible future
// handshake must use a new magic rather than accepting ambiguous payloads on this stream.
const UFFD_MINOR_BACKING_HELLO_V1: &[u8] = b"FCVM_UFFD_MINOR_BACKING";
const UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
// `userfaultfd` 0.9 exposes MINOR registration but not these Linux UAPI capability-probe bits.
// Keep the values pinned to include/uapi/linux/userfaultfd.h in Linux v7.0.
const UFFD_FEATURE_MINOR_HUGETLBFS: u64 = 1 << 9;
const UFFD_FEATURE_MINOR_SHMEM: u64 = 1 << 10;

fn uffd_minor_required_features(huge_pages: HugePageConfig) -> FeatureFlags {
    let backing_feature = if huge_pages.is_hugetlbfs() {
        UFFD_FEATURE_MINOR_HUGETLBFS
    } else {
        UFFD_FEATURE_MINOR_SHMEM
    };
    FeatureFlags::EVENT_REMOVE | FeatureFlags::from_bits_retain(backing_feature)
}

trait UffdHandshakeSocket {
    fn set_write_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()>;

    fn send_with_fd_once(
        &mut self,
        payload: &[u8],
        fd: RawFd,
    ) -> Result<usize, vmm_sys_util::errno::Error>;

    fn write_some(&mut self, payload: &[u8]) -> io::Result<usize>;
}

impl UffdHandshakeSocket for UnixStream {
    fn set_write_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        UnixStream::set_write_timeout(self, timeout)
    }

    fn send_with_fd_once(
        &mut self,
        payload: &[u8],
        fd: RawFd,
    ) -> Result<usize, vmm_sys_util::errno::Error> {
        self.send_with_fd(payload, fd)
    }

    fn write_some(&mut self, payload: &[u8]) -> io::Result<usize> {
        self.write(payload)
    }
}

/// Holds information related to the VM that is not part of VmState.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
pub struct VmInfo {
    /// Guest memory size.
    pub mem_size_mib: u64,
    /// smt information
    pub smt: bool,
    /// CPU template type
    pub cpu_template: StaticCpuTemplate,
    /// Boot source information.
    pub boot_source: BootSourceConfig,
    /// Huge page configuration
    pub huge_pages: HugePageConfig,
    /// Number of PCIe hot-plug ports
    pub pcie_hotplug_ports: u8,
}

impl From<&VmResources> for VmInfo {
    fn from(value: &VmResources) -> Self {
        Self {
            mem_size_mib: value.machine_config.mem_size_mib as u64,
            smt: value.machine_config.smt,
            cpu_template: StaticCpuTemplate::from(&value.machine_config.cpu_template),
            boot_source: value.boot_source.config.clone(),
            huge_pages: value.machine_config.huge_pages,
            pcie_hotplug_ports: value.machine_config.pcie_hotplug_ports,
        }
    }
}

impl From<&Vmm> for VmInfo {
    fn from(value: &Vmm) -> Self {
        let machine_config = &value.machine_config;
        Self {
            mem_size_mib: machine_config.mem_size_mib as u64,
            smt: machine_config.smt,
            cpu_template: StaticCpuTemplate::from(&machine_config.cpu_template),
            boot_source: value.boot_source_config.clone(),
            huge_pages: machine_config.huge_pages,
            pcie_hotplug_ports: machine_config.pcie_hotplug_ports,
        }
    }
}

/// Contains the necessary state for saving/restoring a microVM.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct MicrovmState {
    /// Miscellaneous VM info.
    pub vm_info: VmInfo,
    /// KVM KVM state.
    pub kvm_state: KvmState,
    /// VM KVM state.
    pub vm_state: VmState,
    /// Vcpu states.
    pub vcpu_states: Vec<VcpuState>,
    /// Device states.
    pub device_states: DevicesState,
}

/// This describes the mapping between Firecracker base virtual address and
/// offset in the buffer or file backend for a guest memory region. It is used
/// to tell an external process/thread where to populate the guest memory data
/// for this range.
///
/// E.g. Guest memory contents for a region of `size` bytes can be found in the
/// backend at `offset` bytes from the beginning, and should be copied/populated
/// into `base_host_address`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GuestRegionUffdMapping {
    /// Base host virtual address where the guest memory contents for this
    /// region should be copied/populated.
    pub base_host_virt_addr: u64,
    /// Region size.
    pub size: usize,
    /// Offset in the backend file/buffer where the region contents are.
    pub offset: u64,
    /// The configured page size for this memory region.
    pub page_size: usize,
    /// The configured page size **in bytes** for this memory region. The name is
    /// wrong but cannot be changed due to being API, so this field is deprecated,
    /// to be removed in 2.0.
    #[deprecated]
    pub page_size_kib: usize,
}

/// Errors related to saving and restoring Microvm state.
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum MicrovmStateError {
    /// Operation not allowed: {0}
    NotAllowed(String),
    /// Cannot restore devices: {0}
    RestoreDevices(#[from] DevicePersistError),
    /// Cannot save Vcpu state: {0}
    SaveVcpuState(vstate::vcpu::VcpuError),
    /// Cannot save KvmVm state: {0}
    SaveVmState(vstate::vm::KvmVmError),
    /// Cannot signal Vcpu: {0}
    SignalVcpu(VcpuSendEventError),
    /// Vcpu is in unexpected state.
    UnexpectedVcpuResponse,
}

/// Errors associated with creating a snapshot.
#[rustfmt::skip]
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum CreateSnapshotError {
    /// Cannot take absent pages from base_mem_file_path: {0}
    Base(String),
    /// Cannot get dirty bitmap: {0}
    DirtyBitmap(#[from] VmError),
    /// Cannot write memory file: {0}
    Memory(#[from] MemoryError),
    /// Cannot perform {0} on the memory backing file: {1}
    MemoryBackingFile(&'static str, io::Error),
    /// Cannot save the microVM state: {0}
    MicrovmState(MicrovmStateError),
    /// Cannot serialize the microVM state: {0}
    SerializeMicrovmState(#[from] crate::snapshot::SnapshotError),
    /// Cannot perform {0} on the snapshot backing file: {1}
    SnapshotBackingFile(&'static str, io::Error),
}

/// Snapshot version
pub const SNAPSHOT_VERSION: Version = Version::new(13, 0, 0);

/// The layout of the state this build saves and loads, in the numbering of fcvm's patch chain
/// (ejc3/firecracker). A snapshot file ends with it (see [`crate::snapshot`]), and a load
/// refuses a file that ends with another number or with none before it decodes anything.
///
/// [`SNAPSHOT_VERSION`] cannot do this for the chain. It is upstream's number, so a build of
/// the chain that saves more state than upstream would share a version with builds that lay
/// the state out differently, and a load decodes the whole file before it looks at the
/// version, so what it reports for a file of another layout depends on how the decode fails.
///
/// Give it a number no earlier build of the chain used: when the chain moves to a new
/// upstream base, and when a commit of the chain changes a type that is saved.
/// `test_the_layout_was_chosen_for_this_snapshot_version` fails when upstream's version moves
/// under it.
///
/// 101 is layout 1 with a guest that may send a block request in several pieces
/// (`VIRTIO_BLK_F_SEG_MAX`). A build that reads only layout 1 fills the first piece of a read and
/// drops a write, and leaves the status byte of the request as it was. The guest can take that for
/// success, so such a build must not load it.
pub const FCVM_SNAPSHOT_LAYOUT: u32 = 101;

/// The layouts that this build loads: its own, and those whose state it decodes and whose guests
/// ask nothing of it that it does not do.
pub const FCVM_READABLE_SNAPSHOT_LAYOUTS: [u32; 2] = [FCVM_SNAPSHOT_LAYOUT, 1];

/// Creates a Microvm snapshot.
pub fn create_snapshot(
    vmm: &mut Vmm,
    vm_info: &VmInfo,
    params: &CreateSnapshotParams,
) -> Result<(), CreateSnapshotError> {
    vmm.can_snapshot(params.snapshot_type)
        .map_err(CreateSnapshotError::MicrovmState)?;
    if let Some(base) = &params.base_mem_file_path {
        check_base(vmm, params, base)?;
    }

    let microvm_state = vmm
        .save_state(vm_info)
        .map_err(CreateSnapshotError::MicrovmState)?;

    snapshot_state_to_file(
        &microvm_state,
        &params.snapshot_path,
        params.sync_snapshot_files,
    )?;

    let kvm_vm = vmm.vm.as_kvm().ok_or_else(|| {
        CreateSnapshotError::MicrovmState(MicrovmStateError::NotAllowed(
            "snapshot requires KVM".into(),
        ))
    })?;
    // Devices record which queue pages they wrote, but only report them to the dirty bitmap
    // when asked, to keep the data path free of contention on the bitmap.
    vmm.device_manager.commit_dirty();

    match &params.base_mem_file_path {
        Some(base) => kvm_vm.snapshot_memory_from_base(
            &params.mem_file_path,
            base,
            params.sync_snapshot_files,
        )?,
        None => kvm_vm.snapshot_memory_to_path(
            &params.mem_file_path,
            params.snapshot_type,
            params.sync_snapshot_files,
        )?,
    }
    // The memory file now holds all of the guest memory, so Diff snapshots can build on it
    vmm.can_create_diff_snapshots = true;

    Ok(())
}

/// Refuses a base where a page that is not in memory can hold something else than the base's
/// bytes, before anything is written.
fn check_base(
    vmm: &Vmm,
    params: &CreateSnapshotParams,
    base: &Path,
) -> Result<(), CreateSnapshotError> {
    let mut has_balloon = false;
    vmm.device_manager.for_each_virtio_device(|device_type, _| {
        has_balloon |= device_type == VirtioDeviceType::Balloon;
    });
    let refusal = if params.snapshot_type != SnapshotType::Full {
        Some("the snapshot is not a full one".to_string())
    } else if has_balloon {
        // The guest may have given a page back, which then reads as zeros.
        Some("the VM has a balloon".to_string())
    } else {
        vmm.vm
            .as_kvm()
            .and_then(|vm| vm.refuses_base(&params.mem_file_path, base))
    };
    match refusal {
        Some(why) => Err(CreateSnapshotError::Base(why)),
        None => Ok(()),
    }
}

fn snapshot_state_to_file(
    microvm_state: &MicrovmState,
    snapshot_path: &Path,
    sync_snapshot_files: bool,
) -> Result<(), CreateSnapshotError> {
    use self::CreateSnapshotError::*;
    let mut snapshot_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(snapshot_path)
        .map_err(|err| SnapshotBackingFile("open", err))?;

    let snapshot = Snapshot::new(microvm_state);
    snapshot.save(&mut snapshot_file)?;
    snapshot_file
        .flush()
        .map_err(|err| SnapshotBackingFile("flush", err))?;
    if sync_snapshot_files {
        snapshot_file
            .sync_all()
            .map_err(|err| SnapshotBackingFile("sync_all", err))?;
    }
    Ok(())
}

/// Validates that snapshot CPU vendor matches the host CPU vendor.
///
/// # Errors
///
/// When:
/// - Failed to read host vendor.
/// - Failed to read snapshot vendor.
#[cfg(target_arch = "x86_64")]
pub fn validate_cpu_vendor(microvm_state: &MicrovmState) {
    let host_vendor_id = get_vendor_id_from_host();
    let snapshot_vendor_id = microvm_state.vcpu_states[0].cpuid.vendor_id();
    match (host_vendor_id, snapshot_vendor_id) {
        (Ok(host_id), Some(snapshot_id)) => {
            info!("Host CPU vendor ID: {host_id:?}");
            info!("Snapshot CPU vendor ID: {snapshot_id:?}");
            if host_id != snapshot_id {
                warn!("Host CPU vendor ID differs from the snapshotted one",);
            }
        }
        (Ok(host_id), None) => {
            info!("Host CPU vendor ID: {host_id:?}");
            warn!("Snapshot CPU vendor ID: couldn't get from the snapshot");
        }
        (Err(_), Some(snapshot_id)) => {
            warn!("Host CPU vendor ID: couldn't get from the host");
            info!("Snapshot CPU vendor ID: {snapshot_id:?}");
        }
        (Err(_), None) => {
            warn!("Host CPU vendor ID: couldn't get from the host");
            warn!("Snapshot CPU vendor ID: couldn't get from the snapshot");
        }
    }
}

/// Validate that Snapshot Manufacturer ID matches
/// the one from the Host
///
/// The manufacturer ID for the Snapshot is taken from each VCPU state.
/// # Errors
///
/// When:
/// - Failed to read host vendor.
/// - Failed to read snapshot vendor.
#[cfg(target_arch = "aarch64")]
pub fn validate_cpu_manufacturer_id(microvm_state: &MicrovmState) {
    let host_cpu_id = get_manufacturer_id_from_host();
    let snapshot_cpu_id = microvm_state.vcpu_states[0].regs.manifacturer_id();
    match (host_cpu_id, snapshot_cpu_id) {
        (Some(host_id), Some(snapshot_id)) => {
            info!("Host CPU manufacturer ID: {host_id:?}");
            info!("Snapshot CPU manufacturer ID: {snapshot_id:?}");
            if host_id != snapshot_id {
                warn!("Host CPU manufacturer ID differs from the snapshotted one",);
            }
        }
        (Some(host_id), None) => {
            info!("Host CPU manufacturer ID: {host_id:?}");
            warn!("Snapshot CPU manufacturer ID: couldn't get from the snapshot");
        }
        (None, Some(snapshot_id)) => {
            warn!("Host CPU manufacturer ID: couldn't get from the host");
            info!("Snapshot CPU manufacturer ID: {snapshot_id:?}");
        }
        (None, None) => {
            warn!("Host CPU manufacturer ID: couldn't get from the host");
            warn!("Snapshot CPU manufacturer ID: couldn't get from the snapshot");
        }
    }
}
/// Error type for [`snapshot_state_sanity_check`].
#[derive(Debug, thiserror::Error, displaydoc::Display, PartialEq, Eq)]
pub enum SnapShotStateSanityCheckError {
    /// No memory region defined.
    NoMemory,
    /// No DRAM memory region defined.
    NoDramMemory,
    /// DRAM memory has more than a single slot.
    DramMemoryTooManySlots,
    /// DRAM memory is unplugged.
    DramMemoryUnplugged,
    /// Hotpluggable memory needs exactly one region and a memory hotplug device.
    HotpluggableMemoryMismatch,
    /// Memory hotplug device size of {0} bytes is not a whole number of MiB that fits in 32 bits.
    MemoryHotplugSizeNotMib(u64),
    /// Memory hotplug config error: {0}
    MemoryHotplugConfig(#[from] MemoryHotplugConfigError),
    /// Memory hotplug device {0} is not a multiple of its block size.
    MemoryHotplugDeviceUnaligned(&'static str),
    /// Memory hotplug device {0} is larger than its region.
    MemoryHotplugDeviceTooLarge(&'static str),
    /// Memory hotplug device does not have one plugged bit per block.
    MemoryHotplugBlockCountMismatch,
    /// Hotpluggable memory region does not match the device's address, size or slot count.
    MemoryHotplugRegionMismatch,
    /// Hotpluggable memory slot {0} plug state does not match its blocks.
    MemoryHotplugSlotMismatch(usize),
}

/// Performs sanity checks against the state file and returns specific errors.
pub fn snapshot_state_sanity_check(
    microvm_state: &MicrovmState,
) -> Result<(), SnapShotStateSanityCheckError> {
    // Check that the snapshot contains at least 1 mem region, that at least one is Dram,
    // that Dram region contains a single plugged slot, and that a hotpluggable region matches
    // the memory hotplug device.
    // Upper bound check will be done when creating guest memory by comparing against
    // KVM max supported value kvm_context.max_memslots().
    let regions = &microvm_state.vm_state.memory.regions;

    if regions.is_empty() {
        return Err(SnapShotStateSanityCheckError::NoMemory);
    }

    if !regions
        .iter()
        .any(|r| r.region_type == GuestRegionType::Dram)
    {
        return Err(SnapShotStateSanityCheckError::NoDramMemory);
    }

    for dram_region in regions
        .iter()
        .filter(|r| r.region_type == GuestRegionType::Dram)
    {
        if dram_region.plugged.len() != 1 {
            return Err(SnapShotStateSanityCheckError::DramMemoryTooManySlots);
        }

        if !dram_region.plugged[0] {
            return Err(SnapShotStateSanityCheckError::DramMemoryUnplugged);
        }
    }

    let memory_device = match &microvm_state.device_states.virtio_state {
        VirtioDevicesState::Mmio(mmio_state) => mmio_state
            .memory_device
            .as_ref()
            .map(|device| &device.device_state),
        VirtioDevicesState::Pci(pci_state) => pci_state
            .virtio_devices
            .memory_device
            .as_ref()
            .map(|device| &device.device_state),
    };
    let mut hotpluggable = regions
        .iter()
        .filter(|r| r.region_type == GuestRegionType::Hotpluggable);
    match (hotpluggable.next(), hotpluggable.next(), memory_device) {
        (None, _, None) => {}
        (Some(region), None, Some(device)) => device.validate_layout(region)?,
        _ => return Err(SnapShotStateSanityCheckError::HotpluggableMemoryMismatch),
    }

    #[cfg(target_arch = "x86_64")]
    validate_cpu_vendor(microvm_state);
    #[cfg(target_arch = "aarch64")]
    validate_cpu_manufacturer_id(microvm_state);

    Ok(())
}

/// Error type for [`restore_from_snapshot`].
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum RestoreFromSnapshotError {
    /// Failed to get snapshot state from file: {0}
    File(#[from] SnapshotStateFromFileError),
    /// Invalid snapshot state: {0}
    Invalid(#[from] SnapShotStateSanityCheckError),
    /// Failed to load guest memory: {0}
    GuestMemory(#[from] RestoreFromSnapshotGuestMemoryError),
    /// Failed to build microVM from snapshot: {0}
    Build(#[from] BuildMicrovmFromSnapshotError),
}
/// Sub-Error type for [`restore_from_snapshot`] to contain either [`GuestMemoryFromFileError`] or
/// [`GuestMemoryFromUffdError`] within [`RestoreFromSnapshotError`].
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum RestoreFromSnapshotGuestMemoryError {
    /// Error creating guest memory from file: {0}
    File(#[from] GuestMemoryFromFileError),
    /// Error creating guest memory from uffd: {0}
    Uffd(#[from] GuestMemoryFromUffdError),
}

/// Loads a Microvm snapshot producing a 'paused' Microvm.
pub fn restore_from_snapshot(
    instance_info: &InstanceInfo,
    event_manager: &mut EventManager,
    seccomp_filters: &BpfThreadMap,
    params: &LoadSnapshotParams,
    vm_resources: &mut VmResources,
) -> Result<Arc<Mutex<Vmm>>, RestoreFromSnapshotError> {
    let mut microvm_state = snapshot_state_from_file(&params.snapshot_path)?;
    if let Some(tap_fd) = repeated_inherited_queue(&params.network_overrides) {
        return Err(SnapshotStateFromFileError::RepeatedNetworkDescriptor(tap_fd).into());
    }
    match &mut microvm_state.device_states.virtio_state {
        VirtioDevicesState::Mmio(devices) => apply_device_overrides(devices, params)?,
        VirtioDevicesState::Pci(pci) => apply_device_overrides(&mut pci.virtio_devices, params)?,
    }

    let track_dirty_pages = params.track_dirty_pages;

    let vcpu_count = microvm_state
        .vcpu_states
        .len()
        .try_into()
        .map_err(|_| MachineConfigError::InvalidVcpuCount)
        .map_err(BuildMicrovmFromSnapshotError::VmUpdateConfig)?;

    // Due to questionable past API design decisions whether the restored VM
    // uses PCI is decided by the snapshot and not by the --enable-pci flag of
    // the process doing the restore. Set the option based on the snapshot
    // state.
    let pci_enabled = matches!(
        microvm_state.device_states.virtio_state,
        VirtioDevicesState::Pci(_)
    );
    if pci_enabled != vm_resources.pci_enabled {
        warn!(
            "The snapshot's PCI configuration does not match --enable-pci; \
             following the snapshot configuration."
        );
    }
    vm_resources.pci_enabled = pci_enabled;

    vm_resources
        .update_machine_config(&MachineConfigUpdate {
            vcpu_count: Some(vcpu_count),
            mem_size_mib: Some(u64_to_usize(microvm_state.vm_info.mem_size_mib)),
            smt: Some(microvm_state.vm_info.smt),
            cpu_template: Some(microvm_state.vm_info.cpu_template),
            track_dirty_pages: Some(track_dirty_pages),
            huge_pages: Some(params.huge_pages.resolve(microvm_state.vm_info.huge_pages)),
            pcie_hotplug_ports: Some(microvm_state.vm_info.pcie_hotplug_ports),
            prefault_memory: Some(false),
            #[cfg(feature = "gdb")]
            gdb_socket_path: None,
        })
        .map_err(BuildMicrovmFromSnapshotError::VmUpdateConfig)?;

    // Some sanity checks before building the microvm.
    snapshot_state_sanity_check(&microvm_state)?;

    let mem_backend_path = &params.mem_backend.backend_path;
    let mem_state = &microvm_state.vm_state.memory;

    let (guest_memory, uffd) = match params.mem_backend.backend_type {
        MemBackendType::File => {
            if vm_resources.machine_config.huge_pages.is_hugetlbfs() {
                return Err(RestoreFromSnapshotGuestMemoryError::File(
                    GuestMemoryFromFileError::HugetlbfsSnapshot,
                )
                .into());
            }
            let guest_memory = guest_memory_from_file(
                mem_backend_path,
                mem_state,
                track_dirty_pages,
                vm_resources.machine_config.huge_pages,
            )
            .map_err(RestoreFromSnapshotGuestMemoryError::File)?;
            if let Some(path) = &params.mem_backend.write_set_path {
                populate_write_set(&guest_memory, path);
            }
            (guest_memory, None)
        }
        MemBackendType::Uffd => guest_memory_from_uffd(
            mem_backend_path,
            mem_state,
            track_dirty_pages,
            vm_resources.machine_config.huge_pages,
        )
        .map_err(RestoreFromSnapshotGuestMemoryError::Uffd)?,
        MemBackendType::UffdMinor => guest_memory_from_uffd_minor(
            mem_backend_path,
            mem_state,
            track_dirty_pages,
            vm_resources.machine_config.huge_pages,
        )
        .map_err(RestoreFromSnapshotGuestMemoryError::Uffd)?,
    };
    builder::build_microvm_from_snapshot(
        instance_info,
        event_manager,
        microvm_state,
        guest_memory,
        uffd,
        seccomp_filters,
        vm_resources,
        params.clock_realtime,
    )
    .map_err(RestoreFromSnapshotError::Build)
}

/// Points the saved state of each device named in `params` at its new host resource, so that the
/// snapshot can be restored where that resource is at a different location.
fn apply_device_overrides<Tr>(
    devices: &mut DeviceStates<Tr>,
    params: &LoadSnapshotParams,
) -> Result<(), SnapshotStateFromFileError> {
    for entry in &params.network_overrides {
        let state = device_state_mut(&mut devices.net_devices, &entry.iface_id)
            .ok_or(SnapshotStateFromFileError::UnknownNetworkDevice)?;
        state.tap_if_name.clone_from(&entry.host_dev_name);
        state.inherited_tap_fd = entry.host_dev_fd;
    }
    if let Some(entry) = &params.vsock_override {
        devices
            .vsock_device
            .as_mut()
            .ok_or(SnapshotStateFromFileError::UnknownVsockDevice)?
            .device_state
            .backend
            .uds_path
            .clone_from(&entry.uds_path);
    }
    for entry in &params.drive_overrides {
        match device_state_mut(&mut devices.block_devices, &entry.drive_id)
            .ok_or(SnapshotStateFromFileError::UnknownBlockDevice)?
        {
            BlockState::Virtio(state) => state.disk_path.clone_from(&entry.path_on_host),
            // vhost-user-block devices cannot be snapshotted; only a crafted snapshot gets here.
            BlockState::VhostUser(_) => return Err(SnapshotStateFromFileError::VhostUserDrive),
        }
    }
    for entry in &params.pmem_overrides {
        device_state_mut(&mut devices.pmem_devices, &entry.id)
            .ok_or(SnapshotStateFromFileError::UnknownPmemDevice)?
            .config
            .path_on_host
            .clone_from(&entry.path_on_host);
    }
    Ok(())
}

/// Returns the saved state of the device with ID `device_id`.
fn device_state_mut<'a, T, Tr>(
    devices: &'a mut [VirtioDeviceState<T, Tr>],
    device_id: &str,
) -> Option<&'a mut T> {
    devices
        .iter_mut()
        .find(|dev| dev.device_id == device_id)
        .map(|dev| &mut dev.device_state)
}

/// Error type for [`snapshot_state_from_file`]
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum SnapshotStateFromFileError {
    /// Failed to open snapshot file: {0}
    Open(#[from] std::io::Error),
    /// Failed to load snapshot state from file: {0}
    Load(#[from] crate::snapshot::SnapshotError),
    /// Unknown Network Device.
    UnknownNetworkDevice,
    /// Two network overrides name descriptor {0} as their inherited TAP queue
    RepeatedNetworkDescriptor(i32),
    /// Unknown Vsock Device.
    UnknownVsockDevice,
    /// Unknown Block Device.
    UnknownBlockDevice,
    /// Cannot override the backing file of a vhost-user block device.
    VhostUserDrive,
    /// Unknown Pmem Device.
    UnknownPmemDevice,
}

/// The first descriptor two of `overrides` name as their inherited TAP queue, if any. One
/// inherited queue is one device's: two devices on it would read the same queue, and the
/// second to be dropped would close whatever the number names by then.
fn repeated_inherited_queue(overrides: &[NetworkOverride]) -> Option<i32> {
    let mut seen = std::collections::HashSet::new();
    overrides
        .iter()
        .filter_map(|entry| entry.host_dev_fd)
        .find(|tap_fd| !seen.insert(*tap_fd))
}

fn snapshot_state_from_file(
    snapshot_path: &Path,
) -> Result<MicrovmState, SnapshotStateFromFileError> {
    let mut snapshot_reader = File::open(snapshot_path)?;
    let snapshot = Snapshot::load(&mut snapshot_reader)?;

    Ok(snapshot.data)
}

/// Error type for [`guest_memory_from_file`].
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum GuestMemoryFromFileError {
    /// Failed to load guest memory: {0}
    File(#[from] std::io::Error),
    /// Failed to restore guest memory: {0}
    Restore(#[from] MemoryError),
    /// Cannot restore hugetlbfs backed snapshot by mapping the memory file. Please use uffd.
    HugetlbfsSnapshot,
}

fn guest_memory_from_file(
    mem_file_path: &Path,
    mem_state: &GuestMemoryState,
    track_dirty_pages: bool,
    huge_pages: HugePageConfig,
) -> Result<Vec<GuestRegionMmap>, GuestMemoryFromFileError> {
    let mem_file = File::open(mem_file_path)?;
    let guest_mem = memory::snapshot_file(
        mem_file,
        &mem_state.regions(),
        track_dirty_pages,
        huge_pages,
    )?;
    Ok(guest_mem)
}

/// A write set names at most 1/WRITE_SET_FRACTION of guest memory: every page it names becomes
/// private to the clone, so a foreign or broken set must not copy all of guest memory into it.
const WRITE_SET_FRACTION: u64 = 4;
/// The longest write-set line: two 20-digit numbers, a space and a newline.
const WRITE_SET_LINE_MAX: u64 = 42;

/// Reads the write-set file at `path` (`<offset> <length>` lines, decimal bytes of the memory
/// file) for `guest_memory`. A file longer than a set within the bound can be, or a set that
/// names more than 1/WRITE_SET_FRACTION of guest memory, is refused before anything is
/// populated.
fn read_write_set(
    path: &Path,
    guest_memory: &[GuestRegionMmap],
) -> Result<Vec<(u64, u64)>, String> {
    use vm_memory::GuestMemoryRegion as _;
    let memory: u64 = guest_memory.iter().map(|region| region.len()).sum();
    let longest = (memory / 4096 / WRITE_SET_FRACTION + 1) * WRITE_SET_LINE_MAX;
    let length = std::fs::metadata(path)
        .map_err(|err| err.to_string())?
        .len();
    if length > longest {
        return Err(format!(
            "the file is {length} bytes, longer than a set of 1/{WRITE_SET_FRACTION} of guest \
             memory can be ({longest})"
        ));
    }
    let text = std::fs::read_to_string(path).map_err(|err| err.to_string())?;
    let ranges = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut words = line.split_whitespace();
            let mut number = || -> Result<u64, String> {
                words
                    .next()
                    .and_then(|w| w.parse().ok())
                    .ok_or_else(|| format!("not '<offset> <length>': {line}"))
            };
            Ok((number()?, number()?))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let named = crate::vstate::memory::file_ranges_len(guest_memory, &ranges);
    if named > memory / WRITE_SET_FRACTION {
        return Err(format!(
            "it names {named} bytes, more than 1/{WRITE_SET_FRACTION} of guest memory ({memory})"
        ));
    }
    Ok(ranges)
}

/// Populates the write set at `path` into `guest_memory` before the VM runs. The set is a hint:
/// a file that cannot be read, one over the bound, or a populate the kernel refuses is logged
/// and the restore goes on, with the guest taking those pages' copy-on-write faults itself.
fn populate_write_set(guest_memory: &[GuestRegionMmap], path: &Path) {
    let started = std::time::Instant::now();
    let outcome = read_write_set(path, guest_memory).and_then(|ranges| {
        crate::vstate::memory::populate_write_file_ranges(guest_memory, &ranges)
            .map(|bytes| (ranges.len(), bytes))
            .map_err(|err| err.to_string())
    });
    match outcome {
        Ok((ranges, bytes)) => info!(
            "populated the write set: {ranges} ranges, {} KiB, in {} us",
            bytes / 1024,
            started.elapsed().as_micros()
        ),
        Err(err) => warn!(
            "did not populate the write set at {}: {err}",
            path.display()
        ),
    }
}

/// Error type for [`guest_memory_from_uffd`]
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum GuestMemoryFromUffdError {
    /// Failed to restore guest memory: {0}
    Restore(#[from] MemoryError),
    /// Failed to UFFD object: {0}
    Create(userfaultfd::Error),
    /// Failed to register memory address range with the userfaultfd object: {0}
    Register(userfaultfd::Error),
    /// Failed to connect to UDS Unix stream: {0}
    Connect(#[from] std::io::Error),
    /// Failed to sends file descriptor: {0}
    Send(#[from] vmm_sys_util::errno::Error),
    /// Failed to send the complete UFFD mappings payload: {0}
    SendPayload(std::io::Error),
    /// Timed out while sending the UFFD mappings and descriptor handshake.
    MappingsHandshakeTimeout,
    /// The UFFD handler did not send a guest memory backing file descriptor.
    NoBackingFile,
    /// The UFFD handler sent an invalid minor-backing protocol greeting.
    InvalidBackingHandshake,
    /// Timed out while receiving the UFFD minor-backing protocol greeting.
    BackingHandshakeTimeout,
    /// Failed to inspect the UFFD minor backing file: {0}
    BackingFileStat(std::io::Error),
    /// UFFD minor backing on {file_system} does not match huge_pages {huge_pages:?}.
    BackingFileMismatch {
        /// The page configuration the restore resolved to.
        huge_pages: HugePageConfig,
        /// The filesystem holding the handler's backing file.
        file_system: BackingFileSystem,
    },
}

fn guest_memory_from_uffd(
    mem_uds_path: &Path,
    mem_state: &GuestMemoryState,
    track_dirty_pages: bool,
    huge_pages: HugePageConfig,
) -> Result<(Vec<GuestRegionMmap>, Option<Uffd>), GuestMemoryFromUffdError> {
    let (guest_memory, backend_mappings) =
        create_guest_memory(mem_state, track_dirty_pages, huge_pages)?;

    let mut uffd_builder = UffdBuilder::new();

    // We only make use of this if balloon devices are present, but we can enable it unconditionally
    // because the only place the kernel checks this is in a hook from madvise, e.g. it doesn't
    // actively change the behavior of UFFD, only passively. Without balloon devices
    // we never call madvise anyway, so no need to put this into a conditional.
    uffd_builder.require_features(FeatureFlags::EVENT_REMOVE);

    let uffd = uffd_builder
        .close_on_exec(true)
        .non_blocking(true)
        .user_mode_only(false)
        .create()
        .map_err(GuestMemoryFromUffdError::Create)?;

    for mem_region in guest_memory.iter() {
        uffd.register(mem_region.as_ptr().cast(), mem_region.size() as _)
            .map_err(GuestMemoryFromUffdError::Register)?;
    }

    let socket = UnixStream::connect(mem_uds_path)?;
    send_uffd_handshake(socket, &backend_mappings, &uffd)?;

    Ok((guest_memory, Some(uffd)))
}

/// Restores guest memory from a handler-supplied shared backing file.
///
/// Firecracker connects once to `mem_uds_path`. The handler first sends the backing file
/// descriptor on that connection. Firecracker maps every memory region `MAP_PRIVATE`, registers
/// the mappings with `UFFDIO_REGISTER_MODE_MINOR`, and replies with the standard mappings JSON
/// and userfaultfd on the same connection. `UFFDIO_CONTINUE` then maps clean page-cache folios
/// read-only; guest writes use normal copy-on-write memory and never modify the backing file.
fn guest_memory_from_uffd_minor(
    mem_uds_path: &Path,
    mem_state: &GuestMemoryState,
    track_dirty_pages: bool,
    huge_pages: HugePageConfig,
) -> Result<(Vec<GuestRegionMmap>, Option<Uffd>), GuestMemoryFromUffdError> {
    let socket = UnixStream::connect(mem_uds_path)?;

    let backing = receive_uffd_minor_backing(&socket)?;

    // A hugetlbfs private mapping must reserve its CoW backing up front. Without a
    // reservation, pool exhaustion surfaces as SIGBUS after the guest has started. Reserving
    // converts it to a clean ENOMEM during restore and guarantees admitted guests can CoW every
    // page. Regular shmem mappings retain MAP_NORESERVE because their CoW pages are reclaimable
    // anonymous memory.
    let guest_memory = map_uffd_minor_backing(backing, mem_state, track_dirty_pages, huge_pages)?;
    let backend_mappings = create_backend_mappings(&guest_memory, huge_pages);

    let mut uffd_builder = UffdBuilder::new();
    uffd_builder.require_features(uffd_minor_required_features(huge_pages));
    let uffd = uffd_builder
        .close_on_exec(true)
        .non_blocking(true)
        // KVM and vhost fault guest memory from kernel context. USER_MODE_ONLY would make
        // those faults fail with EFAULT instead of being delivered to the handler.
        .user_mode_only(false)
        .create()
        .map_err(GuestMemoryFromUffdError::Create)?;

    register_uffd_minor_regions(&uffd, &guest_memory)
        .map_err(GuestMemoryFromUffdError::Register)?;

    send_uffd_handshake(socket, &backend_mappings, &uffd)?;

    Ok((guest_memory, Some(uffd)))
}

fn receive_uffd_minor_backing(socket: &UnixStream) -> Result<File, GuestMemoryFromUffdError> {
    receive_uffd_minor_backing_with_timeout(socket, UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT)
}

fn receive_uffd_minor_backing_with_timeout(
    socket: &UnixStream,
    timeout: Duration,
) -> Result<File, GuestMemoryFromUffdError> {
    let previous_timeout = socket.read_timeout()?;
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or(GuestMemoryFromUffdError::BackingHandshakeTimeout)?;

    let result = (|| {
        // One extra byte makes an overlong greeting fail closed instead of accepting a valid
        // prefix. UnixStream does not preserve sendmsg boundaries, so accumulate fragments while
        // retaining the descriptor delivered with any one of them.
        let mut hello = [0u8; UFFD_MINOR_BACKING_HELLO_V1.len() + 1];
        let mut hello_len = 0;
        let mut backing = None;

        loop {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .filter(|duration| !duration.is_zero())
                .ok_or(GuestMemoryFromUffdError::BackingHandshakeTimeout)?;
            socket.set_read_timeout(Some(remaining))?;

            let (fragment_len, fragment_backing) =
                match socket.recv_with_fd(&mut hello[hello_len..]) {
                    Ok(fragment) => fragment,
                    Err(err)
                        if matches!(
                            io::Error::from_raw_os_error(err.errno()).kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                    {
                        return Err(GuestMemoryFromUffdError::BackingHandshakeTimeout);
                    }
                    Err(err) => return Err(GuestMemoryFromUffdError::Send(err)),
                };

            if let Some(fragment_backing) = fragment_backing {
                if backing.is_some() {
                    return Err(GuestMemoryFromUffdError::InvalidBackingHandshake);
                }
                backing = Some(fragment_backing);
            }

            hello_len += fragment_len;
            if hello_len > UFFD_MINOR_BACKING_HELLO_V1.len()
                || hello[..hello_len] != UFFD_MINOR_BACKING_HELLO_V1[..hello_len]
            {
                return Err(GuestMemoryFromUffdError::InvalidBackingHandshake);
            }
            if fragment_len == 0 || hello_len == UFFD_MINOR_BACKING_HELLO_V1.len() {
                break;
            }
        }

        let backing = backing.ok_or(GuestMemoryFromUffdError::NoBackingFile)?;
        if hello_len != UFFD_MINOR_BACKING_HELLO_V1.len() {
            return Err(GuestMemoryFromUffdError::InvalidBackingHandshake);
        }
        Ok(backing)
    })();

    let restore_result = socket.set_read_timeout(previous_timeout);
    match (result, restore_result) {
        (Ok(backing), Ok(())) => Ok(backing),
        (Err(err), _) => Err(err),
        (Ok(_), Err(err)) => Err(GuestMemoryFromUffdError::Connect(err)),
    }
}

fn map_uffd_minor_backing(
    backing: File,
    mem_state: &GuestMemoryState,
    track_dirty_pages: bool,
    huge_pages: HugePageConfig,
) -> Result<Vec<GuestRegionMmap>, GuestMemoryFromUffdError> {
    check_uffd_minor_backing(&backing, huge_pages)?;
    Ok(memory::uffd_minor_backing(
        backing,
        &mem_state.regions(),
        track_dirty_pages,
        huge_pages,
    )?)
}

/// Firecracker maps the handler's backing file as given, while the userfaultfd feature, the
/// copy-on-write reservation and the page size in the mappings reply all follow `huge_pages`.
/// A hugetlbfs backing with 4 KiB pages leaves faults the handler cannot resolve, since
/// `UFFDIO_CONTINUE` on a 4 KiB range fails with `EINVAL`, and a shmem backing with 2M pages
/// works only when the kernel happens to 2 MiB-align the mapping. Require hugetlbfs with the
/// matching page size exactly when `huge_pages` selects hugetlbfs, and shmem otherwise.
fn check_uffd_minor_backing(
    backing: &File,
    huge_pages: HugePageConfig,
) -> Result<(), GuestMemoryFromUffdError> {
    let file_system =
        BackingFileSystem::of(backing).map_err(GuestMemoryFromUffdError::BackingFileStat)?;
    let matches = if huge_pages.is_hugetlbfs() {
        file_system.hugetlbfs_page_size() == u64::try_from(huge_pages.page_size()).ok()
    } else {
        file_system.is_shmem()
    };
    if matches {
        Ok(())
    } else {
        Err(GuestMemoryFromUffdError::BackingFileMismatch {
            huge_pages,
            file_system,
        })
    }
}

trait UffdRegistrar {
    type Error;

    fn register_with_mode(
        &self,
        address: *mut libc::c_void,
        len: usize,
        mode: userfaultfd::RegisterMode,
    ) -> Result<(), Self::Error>;
}

impl UffdRegistrar for Uffd {
    type Error = userfaultfd::Error;

    fn register_with_mode(
        &self,
        address: *mut libc::c_void,
        len: usize,
        mode: userfaultfd::RegisterMode,
    ) -> Result<(), Self::Error> {
        Uffd::register_with_mode(self, address, len, mode).map(|_| ())
    }
}

fn register_uffd_minor_regions<R: UffdRegistrar>(
    registrar: &R,
    guest_memory: &[GuestRegionMmap],
) -> Result<(), R::Error> {
    for mem_region in guest_memory {
        registrar.register_with_mode(
            mem_region.as_ptr().cast(),
            mem_region.size(),
            userfaultfd::RegisterMode::MINOR,
        )?;
    }
    Ok(())
}

fn create_guest_memory(
    mem_state: &GuestMemoryState,
    track_dirty_pages: bool,
    huge_pages: HugePageConfig,
) -> Result<(Vec<GuestRegionMmap>, Vec<GuestRegionUffdMapping>), GuestMemoryFromUffdError> {
    let guest_memory = memory::anonymous(&mem_state.regions(), track_dirty_pages, huge_pages)?;
    let backend_mappings = create_backend_mappings(&guest_memory, huge_pages);
    Ok((guest_memory, backend_mappings))
}

fn create_backend_mappings(
    guest_memory: &[GuestRegionMmap],
    huge_pages: HugePageConfig,
) -> Vec<GuestRegionUffdMapping> {
    let mut backend_mappings = Vec::with_capacity(guest_memory.len());
    let mut offset = 0;
    for mem_region in guest_memory {
        #[allow(deprecated)]
        backend_mappings.push(GuestRegionUffdMapping {
            base_host_virt_addr: mem_region.as_ptr() as u64,
            size: mem_region.size(),
            offset,
            page_size: huge_pages.page_size(),
            page_size_kib: huge_pages.page_size(),
        });
        offset += mem_region.size() as u64;
    }
    backend_mappings
}

fn send_uffd_payload(
    socket: &mut impl UffdHandshakeSocket,
    payload: &[u8],
    fd: RawFd,
    timeout: Duration,
) -> Result<(), GuestMemoryFromUffdError> {
    // One deadline covers the whole reply. A per-write timeout alone lets a peer that drains a
    // few bytes at a time hold the restore indefinitely.
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or(GuestMemoryFromUffdError::MappingsHandshakeTimeout)?;
    socket
        .set_write_timeout(Some(timeout))
        .map_err(map_uffd_payload_io_error)?;
    let written = socket.send_with_fd_once(payload, fd).map_err(|error| {
        if matches!(
            io::Error::from_raw_os_error(error.errno()).kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        ) {
            GuestMemoryFromUffdError::MappingsHandshakeTimeout
        } else {
            GuestMemoryFromUffdError::Send(error)
        }
    })?;
    if written == 0 {
        return Err(GuestMemoryFromUffdError::SendPayload(io::Error::new(
            io::ErrorKind::WriteZero,
            "descriptor-bearing UFFD mappings send wrote zero bytes",
        )));
    }
    if written > payload.len() {
        return Err(GuestMemoryFromUffdError::SendPayload(io::Error::new(
            io::ErrorKind::InvalidData,
            "descriptor-bearing UFFD mappings send reported too many bytes",
        )));
    }
    let mut sent = written;
    while sent < payload.len() {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|duration| !duration.is_zero())
            .ok_or(GuestMemoryFromUffdError::MappingsHandshakeTimeout)?;
        socket
            .set_write_timeout(Some(remaining))
            .map_err(map_uffd_payload_io_error)?;
        match socket.write_some(&payload[sent..]) {
            Ok(0) => {
                return Err(GuestMemoryFromUffdError::SendPayload(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "UFFD mappings write wrote zero bytes",
                )));
            }
            Ok(count) if count > payload.len() - sent => {
                return Err(GuestMemoryFromUffdError::SendPayload(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "UFFD mappings write reported too many bytes",
                )));
            }
            Ok(count) => sent += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(map_uffd_payload_io_error(error)),
        }
    }
    Ok(())
}

fn map_uffd_payload_io_error(error: io::Error) -> GuestMemoryFromUffdError {
    if matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    ) {
        GuestMemoryFromUffdError::MappingsHandshakeTimeout
    } else {
        GuestMemoryFromUffdError::SendPayload(error)
    }
}

fn send_uffd_handshake(
    mut socket: UnixStream,
    backend_mappings: &[GuestRegionUffdMapping],
    uffd: &impl AsRawFd,
) -> Result<(), GuestMemoryFromUffdError> {
    // This is safe to unwrap() because we control the contents of the vector
    // (i.e GuestRegionUffdMapping entries).
    let backend_mappings = serde_json::to_string(backend_mappings).unwrap();

    send_uffd_payload(
        &mut socket,
        backend_mappings.as_bytes(),
        // In the happy case we can close the fd since the other process has it open and is
        // using it to serve us pages.
        //
        // The problem is that if other process crashes/exits, firecracker guest memory
        // will simply revert to anon-mem behavior which would lead to silent errors and
        // undefined behavior.
        //
        // To tackle this scenario, the page fault handler can notify Firecracker of any
        // crashes/exits. There is no need for Firecracker to explicitly send its process ID.
        // The external process can obtain Firecracker's PID by calling `getsockopt` with
        // `libc::SO_PEERCRED` option like so:
        //
        // let mut val = libc::ucred { pid: 0, gid: 0, uid: 0 };
        // let mut ucred_size: u32 = mem::size_of::<libc::ucred>() as u32;
        // libc::getsockopt(
        //      socket.as_raw_fd(),
        //      libc::SOL_SOCKET,
        //      libc::SO_PEERCRED,
        //      &mut val as *mut _ as *mut _,
        //      &mut ucred_size as *mut libc::socklen_t,
        // );
        //
        // Per this linux man page: https://man7.org/linux/man-pages/man7/unix.7.html,
        // `SO_PEERCRED` returns the credentials (PID, UID and GID) of the peer process
        // connected to this socket. The returned credentials are those that were in effect
        // at the time of the `connect` call.
        //
        // Moreover, Firecracker holds a copy of the UFFD fd as well, so that even if the
        // page fault handler process does not tear down Firecracker when necessary, the
        // uffd will still be alive but with no one to serve faults, leading to guest freeze.
        uffd.as_raw_fd(),
        UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT,
    )?;

    // We prevent Rust from closing the socket file descriptor to avoid a potential race condition
    // between the mappings message and the connection shutdown. If the latter arrives at the UFFD
    // handler first, the handler never sees the mappings.
    forget(socket);

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::os::unix::net::UnixListener;
    use std::path::PathBuf;

    /// Two overrides that name one descriptor are refused; overrides by name alone, or on
    /// queues of their own, are not.
    #[test]
    fn test_one_inherited_queue_is_one_overrides() {
        let entry = |iface: &str, fd| NetworkOverride {
            iface_id: iface.to_string(),
            host_dev_name: "tap0".to_string(),
            host_dev_fd: fd,
        };
        assert_eq!(repeated_inherited_queue(&[]), None);
        assert_eq!(
            repeated_inherited_queue(&[entry("eth0", None), entry("eth1", None)]),
            None
        );
        assert_eq!(
            repeated_inherited_queue(&[entry("eth0", Some(7)), entry("eth1", Some(8))]),
            None
        );
        assert_eq!(
            repeated_inherited_queue(&[
                entry("eth0", Some(7)),
                entry("eth1", None),
                entry("eth2", Some(7))
            ]),
            Some(7)
        );
    }

    /// A write set over 1/4 of guest memory, or a file longer than such a set can be, is refused
    /// before anything is populated; a set within the bound is read.
    #[test]
    fn a_write_set_over_the_bound_is_refused() {
        use vmm_sys_util::tempfile::TempFile;
        let page = 0x1000usize;
        let page_bytes = 0x1000u64;
        let mut memory = TempFile::new().unwrap().into_file();
        std::io::Write::write_all(&mut memory, &vec![0u8; 16 * page]).unwrap();
        let regions = crate::vstate::memory::snapshot_file(
            memory,
            &[(vm_memory::GuestAddress(0), 16 * page)],
            false,
            crate::vmm_config::machine_config::HugePageConfig::None,
        )
        .unwrap();
        let set = TempFile::new().unwrap();
        std::fs::write(set.as_path(), format!("0 {}\n", 4 * page_bytes)).unwrap();
        assert_eq!(
            read_write_set(set.as_path(), &regions).unwrap(),
            vec![(0, 4 * page_bytes)]
        );
        std::fs::write(set.as_path(), format!("0 {}\n", 5 * page_bytes)).unwrap();
        let refused = read_write_set(set.as_path(), &regions).unwrap_err();
        assert!(refused.contains("more than 1/4"), "{refused}");
        std::fs::write(set.as_path(), format!("{}\n", "0 4096 ".repeat(100))).unwrap();
        let refused = read_write_set(set.as_path(), &regions).unwrap_err();
        assert!(refused.contains("longer than"), "{refused}");
    }

    use vm_memory::{Bytes, GuestAddress, MemoryRegionAddress};
    use vmm_sys_util::tempfile::TempFile;

    use super::*;
    use crate::Vmm;
    #[cfg(target_arch = "x86_64")]
    use crate::builder::tests::insert_vmclock_device;
    #[cfg(target_arch = "x86_64")]
    use crate::builder::tests::insert_vmgenid_device;
    use crate::builder::tests::{
        CustomBlockConfig, default_kernel_cmdline, default_vmm, default_vmm_with_pci,
        insert_balloon_device, insert_block_devices, insert_net_device, insert_pmem_devices,
        insert_virtio_mem_device, insert_vsock_device,
    };

    #[cfg(target_arch = "aarch64")]
    use crate::construct_kvm_mpidrs;
    use crate::devices::virtio::block::CacheType;
    use crate::devices::virtio::mem::device::test_utils::default_hotpluggable_region;
    use crate::snapshot::Persist;
    use crate::vmm_config::balloon::BalloonDeviceConfig;
    use crate::vmm_config::memory_hotplug::MemoryHotplugConfig;
    use crate::vmm_config::net::NetworkInterfaceConfig;
    use crate::vmm_config::pmem::PmemConfig;
    use crate::vmm_config::snapshot::SnapshotType;
    use crate::vmm_config::snapshot::{
        DriveOverride, MemBackendConfig, NetworkOverride, PmemOverride, SnapshotLoadHugePageConfig,
        VsockOverride,
    };
    use crate::vmm_config::vsock::tests::default_config;
    use crate::vstate::memory::{GuestMemoryRegionState, GuestRegionType};

    struct PartialHandshakeSocket {
        first_write_len: usize,
        payload: Vec<u8>,
        sent_fds: Vec<RawFd>,
        write_timeouts: Vec<Option<Duration>>,
        remaining_writes: usize,
        remaining_error: Option<io::ErrorKind>,
    }

    impl UffdHandshakeSocket for PartialHandshakeSocket {
        fn set_write_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
            self.write_timeouts.push(timeout);
            Ok(())
        }

        fn send_with_fd_once(
            &mut self,
            payload: &[u8],
            fd: RawFd,
        ) -> Result<usize, vmm_sys_util::errno::Error> {
            let recorded = self.first_write_len.min(payload.len());
            self.payload.extend_from_slice(&payload[..recorded]);
            self.sent_fds.push(fd);
            Ok(self.first_write_len)
        }

        fn write_some(&mut self, payload: &[u8]) -> io::Result<usize> {
            self.remaining_writes += 1;
            if let Some(error_kind) = self.remaining_error {
                return Err(io::Error::from(error_kind));
            }
            self.payload.extend_from_slice(payload);
            Ok(payload.len())
        }
    }

    fn vmm_with_devices(mut vmm: Vmm) -> Vmm {
        let mut event_manager = EventManager::new().expect("Cannot create EventManager");
        let mut cmdline = default_kernel_cmdline();

        // Add a balloon device.
        let balloon_config = BalloonDeviceConfig {
            amount_mib: 0,
            deflate_on_oom: false,
            stats_polling_interval_s: 0,
            free_page_hinting: false,
            free_page_reporting: false,
        };
        insert_balloon_device(&mut vmm, &mut cmdline, &mut event_manager, balloon_config);

        // Add a block device.
        let drive_id = String::from("root");
        let block_configs = vec![CustomBlockConfig::new(
            drive_id,
            true,
            None,
            true,
            CacheType::Unsafe,
        )];
        insert_block_devices(&mut vmm, &mut cmdline, &mut event_manager, block_configs);

        // Add net device.
        let network_interface = NetworkInterfaceConfig {
            iface_id: String::from("netif"),
            host_dev_name: String::from("hostname"),
            host_dev_fd: None,
            guest_mac: None,
            mtu: None,
            rx_rate_limiter: None,
            tx_rate_limiter: None,
            dmb_size_mib: None,
        };
        insert_net_device(
            &mut vmm,
            &mut cmdline,
            &mut event_manager,
            network_interface,
        );

        // Add vsock device.
        let mut tmp_sock_file = TempFile::new().unwrap();
        tmp_sock_file.remove().unwrap();
        let vsock_config = default_config(&tmp_sock_file);

        insert_vsock_device(&mut vmm, &mut cmdline, &mut event_manager, vsock_config);

        // Add pmem device. Its saved state only records the backing file path, so the file
        // does not need to outlive this function.
        let pmem_config = PmemConfig {
            id: String::from("pmem"),
            path_on_host: String::new(),
            root_device: false,
            read_only: false,
            rate_limiter: None,
        };
        insert_pmem_devices(
            &mut vmm,
            &mut cmdline,
            &mut event_manager,
            vec![pmem_config],
        );

        #[cfg(target_arch = "x86_64")]
        insert_vmgenid_device(&mut vmm);
        #[cfg(target_arch = "x86_64")]
        insert_vmclock_device(&mut vmm);

        vmm
    }

    #[test]
    fn test_microvm_state_snapshot() {
        let vmm = vmm_with_devices(default_vmm());
        let states = vmm.device_manager.save();

        // Only checking that all devices are saved, actual device state
        // is tested by that device's tests.
        let VirtioDevicesState::Mmio(mmio_state) = &states.virtio_state else {
            panic!("expected MMIO virtio device state");
        };
        assert_eq!(mmio_state.block_devices.len(), 1);
        assert_eq!(mmio_state.net_devices.len(), 1);
        assert!(mmio_state.vsock_device.is_some());
        assert!(mmio_state.balloon_device.is_some());

        let vcpu_states = vec![VcpuState::default()];
        #[cfg(target_arch = "aarch64")]
        let mpidrs = construct_kvm_mpidrs(&vcpu_states);
        let microvm_state = MicrovmState {
            device_states: states,
            vcpu_states,
            kvm_state: Default::default(),
            vm_info: VmInfo {
                mem_size_mib: 1u64,
                ..Default::default()
            },
            #[cfg(target_arch = "aarch64")]
            vm_state: vmm.vm.as_kvm().unwrap().save_state(&mpidrs).unwrap(),
            #[cfg(target_arch = "x86_64")]
            vm_state: vmm.vm.as_kvm().unwrap().save_state().unwrap(),
        };

        let serialized_data = bitcode::serialize(&microvm_state).unwrap();

        let restored_microvm_state: MicrovmState = bitcode::deserialize(&serialized_data).unwrap();

        assert_eq!(restored_microvm_state.vm_info, microvm_state.vm_info);
        let (VirtioDevicesState::Mmio(restored_mmio), VirtioDevicesState::Mmio(mmio)) = (
            &restored_microvm_state.device_states.virtio_state,
            &microvm_state.device_states.virtio_state,
        ) else {
            panic!("expected MMIO virtio device state");
        };
        assert_eq!(restored_mmio, mmio)
    }

    fn default_load_snapshot_params() -> LoadSnapshotParams {
        LoadSnapshotParams {
            snapshot_path: PathBuf::new(),
            mem_backend: MemBackendConfig {
                backend_path: PathBuf::new(),
                backend_type: MemBackendType::File,
                write_set_path: None,
            },
            track_dirty_pages: false,
            resume_vm: false,
            network_overrides: vec![],
            vsock_override: None,
            drive_overrides: vec![],
            pmem_overrides: vec![],
            clock_realtime: false,
            huge_pages: SnapshotLoadHugePageConfig::Snapshot,
        }
    }

    #[test]
    fn test_apply_device_overrides() {
        fn check<Tr>(devices: &mut DeviceStates<Tr>) {
            let params = LoadSnapshotParams {
                network_overrides: vec![NetworkOverride {
                    iface_id: String::from("netif"),
                    host_dev_name: String::from("tap_override"),
                    host_dev_fd: Some(7),
                }],
                vsock_override: Some(VsockOverride {
                    uds_path: String::from("/vsock_override"),
                }),
                drive_overrides: vec![DriveOverride {
                    drive_id: String::from("root"),
                    path_on_host: String::from("/root_override"),
                }],
                pmem_overrides: vec![PmemOverride {
                    id: String::from("pmem"),
                    path_on_host: String::from("/pmem_override"),
                }],
                ..default_load_snapshot_params()
            };
            apply_device_overrides(devices, &params).unwrap();

            let net = device_state_mut(&mut devices.net_devices, "netif").unwrap();
            assert_eq!(net.tap_if_name, "tap_override");
            assert_eq!(net.inherited_tap_fd, Some(7));
            let vsock = &devices.vsock_device.as_ref().unwrap().device_state;
            assert_eq!(vsock.backend.uds_path, "/vsock_override");
            let Some(BlockState::Virtio(block)) =
                device_state_mut(&mut devices.block_devices, "root")
            else {
                panic!("expected virtio-block device state");
            };
            assert_eq!(block.disk_path, "/root_override");
            let pmem = device_state_mut(&mut devices.pmem_devices, "pmem").unwrap();
            assert_eq!(pmem.config.path_on_host, "/pmem_override");
        }

        for (vmm, is_pci) in [(default_vmm(), false), (default_vmm_with_pci(), true)] {
            let mut states = vmm_with_devices(vmm).device_manager.save().virtio_state;
            assert_eq!(matches!(states, VirtioDevicesState::Pci(_)), is_pci);
            match &mut states {
                VirtioDevicesState::Mmio(devices) => check(devices),
                VirtioDevicesState::Pci(pci) => check(&mut pci.virtio_devices),
            }
        }
    }

    #[test]
    fn test_apply_device_overrides_unknown_device() {
        fn check<Tr>(devices: &mut DeviceStates<Tr>) {
            // "root" belongs to a block device, so it must not match a network override.
            let mut params = LoadSnapshotParams {
                network_overrides: vec![NetworkOverride {
                    iface_id: String::from("root"),
                    host_dev_name: String::from("tap_override"),
                    host_dev_fd: None,
                }],
                ..default_load_snapshot_params()
            };
            assert!(matches!(
                apply_device_overrides(devices, &params),
                Err(SnapshotStateFromFileError::UnknownNetworkDevice)
            ));

            params.network_overrides.clear();
            params.drive_overrides = vec![DriveOverride {
                drive_id: String::from("netif"),
                path_on_host: String::from("/netif_override"),
            }];
            assert!(matches!(
                apply_device_overrides(devices, &params),
                Err(SnapshotStateFromFileError::UnknownBlockDevice)
            ));
            params.drive_overrides.clear();
            params.pmem_overrides = vec![PmemOverride {
                id: String::from("root"),
                path_on_host: String::from("/root_override"),
            }];
            assert!(matches!(
                apply_device_overrides(devices, &params),
                Err(SnapshotStateFromFileError::UnknownPmemDevice)
            ));
            params.pmem_overrides.clear();
            params.vsock_override = Some(VsockOverride {
                uds_path: String::from("/vsock_override"),
            });
            devices.vsock_device = None;
            assert!(matches!(
                apply_device_overrides(devices, &params),
                Err(SnapshotStateFromFileError::UnknownVsockDevice)
            ));
        }

        for vmm in [default_vmm(), default_vmm_with_pci()] {
            let mut states = vmm_with_devices(vmm).device_manager.save().virtio_state;
            match &mut states {
                VirtioDevicesState::Mmio(devices) => check(devices),
                VirtioDevicesState::Pci(pci) => check(&mut pci.virtio_devices),
            }
        }
    }

    #[test]
    fn test_snapshot_state_sanity_check_memory_hotplug() {
        let without_device = DevicesState::default();
        let dram = GuestMemoryRegionState {
            base_address: 0,
            size: 0x20000,
            region_type: GuestRegionType::Dram,
            plugged: vec![true],
        };
        let hotpluggable = default_hotpluggable_region();
        let mut small_slots = hotpluggable.clone();
        small_slots.plugged = vec![false; 8192];

        let check = |regions: &[&GuestMemoryRegionState], device_states: &DevicesState| {
            let mut microvm_state = MicrovmState {
                device_states: device_states.clone(),
                vcpu_states: vec![VcpuState::default()],
                ..Default::default()
            };
            microvm_state.vm_state.memory.regions = regions.iter().copied().cloned().collect();
            snapshot_state_sanity_check(&microvm_state)
        };

        check(&[&dram], &without_device).unwrap();
        assert_eq!(
            check(&[&dram, &hotpluggable], &without_device),
            Err(SnapShotStateSanityCheckError::HotpluggableMemoryMismatch)
        );
        for mut vmm in [default_vmm(), default_vmm_with_pci()] {
            insert_virtio_mem_device(
                &mut vmm,
                &mut default_kernel_cmdline(),
                &mut EventManager::new().unwrap(),
                MemoryHotplugConfig {
                    total_size_mib: 1024,
                    block_size_mib: 2,
                    slot_size_mib: 128,
                },
            );
            let with_device = vmm.device_manager.save();

            check(&[&dram, &hotpluggable], &with_device).unwrap();
            assert_eq!(
                check(&[&dram], &with_device),
                Err(SnapShotStateSanityCheckError::HotpluggableMemoryMismatch)
            );
            assert_eq!(
                check(&[&dram, &hotpluggable, &hotpluggable], &with_device),
                Err(SnapShotStateSanityCheckError::HotpluggableMemoryMismatch)
            );
            assert_eq!(
                check(&[&dram, &small_slots], &with_device),
                Err(SnapShotStateSanityCheckError::MemoryHotplugRegionMismatch)
            );
        }
    }

    #[test]
    fn test_diff_snapshot_after_untracked_device() {
        let mut vmm = default_vmm();
        vmm.instance_info.state = crate::vmm_config::instance_info::VmState::Paused;
        let vm_info = VmInfo::from(&vmm);
        let snapshot_file = TempFile::new().unwrap();
        let mem_file = TempFile::new().unwrap();
        let mut params = CreateSnapshotParams {
            snapshot_type: SnapshotType::Diff,
            snapshot_path: snapshot_file.as_path().to_path_buf(),
            mem_file_path: mem_file.as_path().to_path_buf(),
            sync_snapshot_files: false,
            base_mem_file_path: None,
        };
        let diff_rejected = |vmm: &mut Vmm, params: &CreateSnapshotParams| {
            matches!(
                create_snapshot(vmm, &vm_info, params),
                Err(CreateSnapshotError::MicrovmState(MicrovmStateError::NotAllowed(msg)))
                    if msg.starts_with("Diff snapshots are not allowed")
            )
        };

        // As if a passthrough device was hot-plugged and unplugged
        vmm.can_create_diff_snapshots = false;
        assert!(diff_rejected(&mut vmm, &params));

        // A failed Full snapshot does not count
        params.snapshot_type = SnapshotType::Full;
        params.mem_file_path = "/nonexistent/mem".into();
        create_snapshot(&mut vmm, &vm_info, &params).unwrap_err();
        params.snapshot_type = SnapshotType::Diff;
        params.mem_file_path = mem_file.as_path().to_path_buf();
        assert!(diff_rejected(&mut vmm, &params));

        params.snapshot_type = SnapshotType::Full;
        create_snapshot(&mut vmm, &vm_info, &params).unwrap();
        params.snapshot_type = SnapshotType::Diff;
        create_snapshot(&mut vmm, &vm_info, &params).unwrap();
    }

    #[test]
    fn test_a_base_is_refused_before_anything_is_written() {
        let dir = vmm_sys_util::tempdir::TempDir::new().unwrap();
        let path = |name: &str| dir.as_path().join(name);
        let mut vmm = default_vmm();
        vmm.instance_info.state = crate::vmm_config::instance_info::VmState::Paused;
        let vm_info = VmInfo::from(&vmm);
        let size = crate::mem_size_mib(vmm.vm.as_kvm().unwrap().guest_memory()) << 20;
        File::create(path("base")).unwrap().set_len(size).unwrap();
        File::create(path("short")).unwrap().set_len(4096).unwrap();
        std::fs::write(path("used"), b"x").unwrap();
        let params = |snapshot_type, base: &str, memory: &str| CreateSnapshotParams {
            snapshot_type,
            snapshot_path: path("state"),
            mem_file_path: path(memory),
            sync_snapshot_files: false,
            base_mem_file_path: Some(path(base)),
        };
        let refusal = |vmm: &mut Vmm, params: &CreateSnapshotParams| {
            let Err(CreateSnapshotError::Base(why)) = create_snapshot(vmm, &vm_info, params) else {
                panic!("not refused: {params:?}");
            };
            assert!(!path("state").exists(), "the state was written: {why}");
            assert!(!path("memory").exists(), "the memory file was made: {why}");
            why
        };
        let full = SnapshotType::Full;
        assert!(refusal(&mut vmm, &params(SnapshotType::Diff, "base", "memory")).contains("full"));
        assert!(refusal(&mut vmm, &params(full, "short", "memory")).contains("4096 bytes"));
        assert!(refusal(&mut vmm, &params(full, "none", "memory")).contains("cannot be read"));
        assert!(refusal(&mut vmm, &params(full, "base", "used")).contains("not empty"));

        let mut cmdline = default_kernel_cmdline();
        let mut event_manager = EventManager::new().unwrap();
        let balloon = BalloonDeviceConfig {
            amount_mib: 0,
            deflate_on_oom: false,
            stats_polling_interval_s: 0,
            free_page_hinting: false,
            free_page_reporting: false,
        };
        insert_balloon_device(&mut vmm, &mut cmdline, &mut event_manager, balloon);
        assert!(refusal(&mut vmm, &params(full, "base", "memory")).contains("balloon"));
    }

    #[test]
    fn test_create_guest_memory() {
        let mem_state = GuestMemoryState {
            regions: vec![GuestMemoryRegionState {
                base_address: 0,
                size: 0x20000,
                region_type: GuestRegionType::Dram,
                plugged: vec![true],
            }],
        };

        let (_, uffd_regions) =
            create_guest_memory(&mem_state, false, HugePageConfig::None).unwrap();

        assert_eq!(uffd_regions.len(), 1);
        assert_eq!(uffd_regions[0].size, 0x20000);
        assert_eq!(uffd_regions[0].offset, 0);
        assert_eq!(uffd_regions[0].page_size, HugePageConfig::None.page_size());
    }

    #[test]
    fn test_uffd_minor_requires_matching_backing_feature() {
        // These independent literals come from Linux's UAPI, not the production constants:
        // UFFD_FEATURE_MINOR_HUGETLBFS is bit 9 and UFFD_FEATURE_MINOR_SHMEM is bit 10.
        let event_remove = FeatureFlags::EVENT_REMOVE.bits();
        assert_eq!(
            uffd_minor_required_features(HugePageConfig::None).bits(),
            event_remove | (1_u64 << 10)
        );
        assert_eq!(
            uffd_minor_required_features(HugePageConfig::Transparent).bits(),
            event_remove | (1_u64 << 10)
        );
        assert_eq!(
            uffd_minor_required_features(HugePageConfig::Hugetlbfs2M).bits(),
            event_remove | (1_u64 << 9)
        );
    }

    #[test]
    fn test_send_uffd_handshake() {
        #[allow(deprecated)]
        let uffd_regions = vec![
            GuestRegionUffdMapping {
                base_host_virt_addr: 0,
                size: 0x100000,
                offset: 0,
                page_size: HugePageConfig::None.page_size(),
                page_size_kib: HugePageConfig::None.page_size(),
            },
            GuestRegionUffdMapping {
                base_host_virt_addr: 0x100000,
                size: 0x200000,
                offset: 0,
                page_size: HugePageConfig::Hugetlbfs2M.page_size(),
                page_size_kib: HugePageConfig::Hugetlbfs2M.page_size(),
            },
        ];

        let uds_path = TempFile::new().unwrap();
        let uds_path = uds_path.as_path();
        std::fs::remove_file(uds_path).unwrap();

        let listener = UnixListener::bind(uds_path).expect("Cannot bind to socket path");

        let socket = UnixStream::connect(uds_path).expect("Cannot connect to socket path");
        send_uffd_handshake(socket, &uffd_regions, &std::io::stdin()).unwrap();

        let (stream, _) = listener.accept().expect("Cannot listen on UDS socket");

        let mut message_buf = vec![0u8; 1024];
        let (bytes_read, _) = stream
            .recv_with_fd(&mut message_buf[..])
            .expect("Cannot recv_with_fd");
        message_buf.resize(bytes_read, 0);

        let deserialized: Vec<GuestRegionUffdMapping> =
            serde_json::from_slice(&message_buf).unwrap();

        assert_eq!(uffd_regions, deserialized);
    }

    #[test]
    fn test_uffd_handshake_completes_partial_send() {
        let expected = b"complete mappings payload";
        let sent_fd = 42;
        let mut socket = PartialHandshakeSocket {
            first_write_len: 5,
            payload: Vec::new(),
            sent_fds: Vec::new(),
            write_timeouts: Vec::new(),
            remaining_writes: 0,
            remaining_error: None,
        };

        send_uffd_payload(
            &mut socket,
            expected,
            sent_fd,
            UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT,
        )
        .unwrap();

        assert_eq!(socket.payload, expected);
        assert_eq!(socket.sent_fds, [sent_fd]);
        // The tail write gets whatever is left of the one deadline.
        assert_eq!(socket.write_timeouts.len(), 2);
        assert_eq!(
            socket.write_timeouts[0],
            Some(UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT)
        );
        assert!(socket.write_timeouts[1].unwrap() <= UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT);
        assert_eq!(socket.remaining_writes, 1);
    }

    #[test]
    fn test_uffd_handshake_full_send_has_no_plain_tail() {
        let expected = b"complete mappings payload";
        let sent_fd = 42;
        let mut socket = PartialHandshakeSocket {
            first_write_len: expected.len(),
            payload: Vec::new(),
            sent_fds: Vec::new(),
            write_timeouts: Vec::new(),
            remaining_writes: 0,
            remaining_error: None,
        };

        send_uffd_payload(
            &mut socket,
            expected,
            sent_fd,
            UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT,
        )
        .unwrap();

        assert_eq!(socket.payload, expected);
        assert_eq!(socket.sent_fds, [sent_fd]);
        assert_eq!(socket.remaining_writes, 0);
    }

    #[test]
    fn test_uffd_handshake_rejects_invalid_send_lengths() {
        let expected = b"complete mappings payload";
        for (first_write_len, error_kind) in [
            (0, io::ErrorKind::WriteZero),
            (expected.len() + 1, io::ErrorKind::InvalidData),
        ] {
            let mut socket = PartialHandshakeSocket {
                first_write_len,
                payload: Vec::new(),
                sent_fds: Vec::new(),
                write_timeouts: Vec::new(),
                remaining_writes: 0,
                remaining_error: None,
            };

            let error = send_uffd_payload(
                &mut socket,
                expected,
                42,
                UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT,
            )
            .unwrap_err();

            assert!(matches!(
                error,
                GuestMemoryFromUffdError::SendPayload(error) if error.kind() == error_kind
            ));
            assert_eq!(socket.sent_fds, [42]);
            assert_eq!(socket.remaining_writes, 0);
        }
    }

    #[test]
    fn test_uffd_handshake_propagates_plain_tail_error() {
        let expected = b"complete mappings payload";
        let mut socket = PartialHandshakeSocket {
            first_write_len: 5,
            payload: Vec::new(),
            sent_fds: Vec::new(),
            write_timeouts: Vec::new(),
            remaining_writes: 0,
            remaining_error: Some(io::ErrorKind::BrokenPipe),
        };

        let error = send_uffd_payload(
            &mut socket,
            expected,
            42,
            UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT,
        )
        .unwrap_err();

        assert!(matches!(
            error,
            GuestMemoryFromUffdError::SendPayload(error)
                if error.kind() == io::ErrorKind::BrokenPipe
        ));
        assert_eq!(socket.payload, &expected[..5]);
        assert_eq!(socket.sent_fds, [42]);
        assert_eq!(socket.remaining_writes, 1);
    }

    #[test]
    fn test_uffd_handshake_bounds_the_whole_send() {
        // A peer that drains one byte at a time never trips a per-write timeout, so the deadline
        // has to cover the whole mappings reply.
        struct SlowTailSocket {
            tail_writes: usize,
        }

        impl UffdHandshakeSocket for SlowTailSocket {
            fn set_write_timeout(&mut self, _timeout: Option<Duration>) -> io::Result<()> {
                Ok(())
            }

            fn send_with_fd_once(
                &mut self,
                _payload: &[u8],
                _fd: RawFd,
            ) -> Result<usize, vmm_sys_util::errno::Error> {
                Ok(1)
            }

            fn write_some(&mut self, _payload: &[u8]) -> io::Result<usize> {
                self.tail_writes += 1;
                std::thread::sleep(Duration::from_millis(2));
                Ok(1)
            }
        }

        let payload = vec![b'x'; 1000];
        let mut socket = SlowTailSocket { tail_writes: 0 };
        let error =
            send_uffd_payload(&mut socket, &payload, 42, Duration::from_millis(20)).unwrap_err();

        assert!(
            matches!(error, GuestMemoryFromUffdError::MappingsHandshakeTimeout),
            "{error}"
        );
        assert!(
            socket.tail_writes < payload.len() - 1,
            "{} tail writes",
            socket.tail_writes
        );
    }

    #[test]
    fn test_uffd_handshake_maps_write_timeout() {
        let expected = b"complete mappings payload";
        let mut socket = PartialHandshakeSocket {
            first_write_len: 5,
            payload: Vec::new(),
            sent_fds: Vec::new(),
            write_timeouts: Vec::new(),
            remaining_writes: 0,
            remaining_error: Some(io::ErrorKind::TimedOut),
        };

        let error = send_uffd_payload(
            &mut socket,
            expected,
            42,
            UFFD_MINOR_BACKING_HANDSHAKE_TIMEOUT,
        )
        .unwrap_err();

        assert!(matches!(
            error,
            GuestMemoryFromUffdError::MappingsHandshakeTimeout
        ));
        assert_eq!(socket.sent_fds, [42]);
        assert_eq!(socket.remaining_writes, 1);
    }

    #[test]
    fn test_uffd_minor_same_stream_backing_and_reply() {
        let (firecracker, handler) = UnixStream::pair().unwrap();
        let mem_size = 0x20_000usize;
        let backing = memory::test_utils::test_memfd(mem_size, false, 0x5a);
        handler
            .send_with_fd(UFFD_MINOR_BACKING_HELLO_V1, backing.as_raw_fd())
            .unwrap();

        let received = receive_uffd_minor_backing(&firecracker).unwrap();
        let mem_state = GuestMemoryState {
            regions: vec![GuestMemoryRegionState {
                base_address: 0,
                size: mem_size,
                region_type: GuestRegionType::Dram,
                plugged: vec![true],
            }],
        };
        let guest_memory =
            map_uffd_minor_backing(received, &mem_state, false, HugePageConfig::None).unwrap();
        let mappings = create_backend_mappings(&guest_memory, HugePageConfig::None);

        send_uffd_handshake(firecracker, &mappings, &std::io::stdin()).unwrap();

        let mut reply = [0u8; 4096];
        let (reply_len, uffd_fd) = handler.recv_with_fd(&mut reply).unwrap();
        assert!(uffd_fd.is_some());
        let decoded: Vec<GuestRegionUffdMapping> =
            serde_json::from_slice(&reply[..reply_len]).unwrap();
        assert_eq!(decoded, mappings);

        let mut restored = vec![0; mem_size];
        guest_memory[0]
            .read(&mut restored, MemoryRegionAddress(0))
            .unwrap();
        assert!(restored.iter().all(|byte| *byte == 0x5a));
    }

    fn wait_until_socket_input_is_drained(socket: &UnixStream) {
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            let mut queued_bytes: libc::c_int = 0;
            // SAFETY: `socket` owns a valid Unix socket descriptor and `queued_bytes` points to
            // writable storage of the type required by FIONREAD.
            let result = unsafe {
                libc::ioctl(
                    socket.as_raw_fd(),
                    libc::FIONREAD,
                    std::ptr::addr_of_mut!(queued_bytes),
                )
            };
            assert_eq!(result, 0, "FIONREAD failed: {}", io::Error::last_os_error());
            if queued_bytes == 0 {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "receiver did not consume the first greeting fragment"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn test_uffd_minor_accepts_fragmented_greeting() {
        let (firecracker, mut handler) = UnixStream::pair().unwrap();
        let observer = firecracker.try_clone().unwrap();
        let backing = TempFile::new().unwrap().into_file();
        backing.set_len(0x20_000).unwrap();
        let split = UFFD_MINOR_BACKING_HELLO_V1.len() / 2;

        handler
            .send_with_fd(&UFFD_MINOR_BACKING_HELLO_V1[..split], backing.as_raw_fd())
            .unwrap();
        let receiver = std::thread::spawn(move || receive_uffd_minor_backing(&firecracker));

        // Wait for recvmsg to consume the descriptor-bearing fragment before sending the rest.
        // This makes the stream fragmentation deterministic instead of depending on scheduling.
        wait_until_socket_input_is_drained(&observer);
        handler
            .write_all(&UFFD_MINOR_BACKING_HELLO_V1[split..])
            .unwrap();

        let received = receiver.join().unwrap().unwrap();
        assert_eq!(received.metadata().unwrap().len(), 0x20_000);
        assert_eq!(observer.read_timeout().unwrap(), None);
    }

    #[test]
    fn test_uffd_minor_backing_handshake_times_out() {
        let (firecracker, _handler) = UnixStream::pair().unwrap();
        let previous_timeout = Duration::from_secs(7);
        firecracker
            .set_read_timeout(Some(previous_timeout))
            .unwrap();

        assert!(matches!(
            receive_uffd_minor_backing_with_timeout(&firecracker, Duration::from_millis(10)),
            Err(GuestMemoryFromUffdError::BackingHandshakeTimeout)
        ));
        assert_eq!(firecracker.read_timeout().unwrap(), Some(previous_timeout));
    }

    #[test]
    fn test_uffd_minor_rejects_missing_backing_fd() {
        let (firecracker, mut handler) = UnixStream::pair().unwrap();
        handler.write_all(UFFD_MINOR_BACKING_HELLO_V1).unwrap();
        assert!(matches!(
            receive_uffd_minor_backing(&firecracker),
            Err(GuestMemoryFromUffdError::NoBackingFile)
        ));
    }

    #[test]
    fn test_uffd_minor_rejects_invalid_or_overlong_greeting() {
        for greeting in [
            b"NOT_FCVM_UFFD_MINOR".as_slice(),
            b"FCVM_UFFD_MINOR_BACKING!".as_slice(),
        ] {
            let (firecracker, handler) = UnixStream::pair().unwrap();
            let backing = TempFile::new().unwrap().into_file();
            handler.send_with_fd(greeting, backing.as_raw_fd()).unwrap();
            assert!(matches!(
                receive_uffd_minor_backing(&firecracker),
                Err(GuestMemoryFromUffdError::InvalidBackingHandshake)
            ));
        }
    }

    #[test]
    fn test_uffd_minor_backing_must_match_huge_pages() {
        const HUGE_PAGE: usize = 2 << 20;
        // A hugetlbfs case holds one huge page for the memfd and, when it maps, one reserved for
        // the private copy-on-write. Without them only the shmem cases run.
        let huge_pages_lock = memory::test_utils::lock_free_huge_pages(2);
        let mem_state = GuestMemoryState {
            regions: vec![GuestMemoryRegionState {
                base_address: 0,
                size: HUGE_PAGE,
                region_type: GuestRegionType::Dram,
                plugged: vec![true],
            }],
        };

        // hugetlbfs with 4 KiB pages leaves faults the handler cannot resolve, and shmem with 2M
        // pages only works when the kernel happens to 2 MiB-align the mapping.
        for (hugetlbfs_backing, huge_pages) in [
            (true, HugePageConfig::None),
            (true, HugePageConfig::Transparent),
            (false, HugePageConfig::Hugetlbfs2M),
        ] {
            if hugetlbfs_backing && huge_pages_lock.is_none() {
                continue;
            }
            let backing = memory::test_utils::test_memfd(HUGE_PAGE, hugetlbfs_backing, 0x5a);
            let error = map_uffd_minor_backing(backing, &mem_state, false, huge_pages)
                .expect_err("a backing that does not match huge_pages must be rejected");
            assert!(
                matches!(error, GuestMemoryFromUffdError::BackingFileMismatch { .. })
                    && error.to_string().contains("does not match"),
                "hugetlbfs_backing={hugetlbfs_backing} huge_pages={huge_pages:?}: {error}"
            );
        }

        for (hugetlbfs_backing, huge_pages) in [
            (false, HugePageConfig::None),
            (false, HugePageConfig::Transparent),
            (true, HugePageConfig::Hugetlbfs2M),
        ] {
            if hugetlbfs_backing && huge_pages_lock.is_none() {
                continue;
            }
            let backing = memory::test_utils::test_memfd(HUGE_PAGE, hugetlbfs_backing, 0x5a);
            map_uffd_minor_backing(backing, &mem_state, false, huge_pages).unwrap();
        }
    }

    #[test]
    fn test_uffd_minor_rejects_undersized_backing() {
        let backing = memory::test_utils::test_memfd(0x1000, false, 0);
        let mem_state = GuestMemoryState {
            regions: vec![GuestMemoryRegionState {
                base_address: 0,
                size: 0x2000,
                region_type: GuestRegionType::Dram,
                plugged: vec![true],
            }],
        };
        assert!(matches!(
            map_uffd_minor_backing(backing, &mem_state, false, HugePageConfig::None),
            Err(GuestMemoryFromUffdError::Restore(
                MemoryError::OffsetTooLarge
            ))
        ));
    }

    #[test]
    fn test_uffd_minor_registration_mode_and_error_propagation() {
        struct RecordingRegistrar {
            calls: RefCell<Vec<(usize, usize, userfaultfd::RegisterMode)>>,
            fail_at: Option<usize>,
        }

        impl UffdRegistrar for RecordingRegistrar {
            type Error = &'static str;

            fn register_with_mode(
                &self,
                address: *mut libc::c_void,
                len: usize,
                mode: userfaultfd::RegisterMode,
            ) -> Result<(), Self::Error> {
                let mut calls = self.calls.borrow_mut();
                let index = calls.len();
                calls.push((address as usize, len, mode));
                if self.fail_at == Some(index) {
                    Err("register failed")
                } else {
                    Ok(())
                }
            }
        }

        let guest_memory = memory::anonymous(
            &[(GuestAddress(0), 0x1000), (GuestAddress(0x2000), 0x2000)],
            false,
            HugePageConfig::None,
        )
        .unwrap();
        let registrar = RecordingRegistrar {
            calls: RefCell::new(Vec::new()),
            fail_at: None,
        };
        register_uffd_minor_regions(&registrar, &guest_memory).unwrap();
        let calls = registrar.calls.borrow();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].1, 0x1000);
        assert_eq!(calls[1].1, 0x2000);
        assert!(
            calls
                .iter()
                .all(|(_, _, mode)| *mode == userfaultfd::RegisterMode::MINOR)
        );
        drop(calls);

        let failing = RecordingRegistrar {
            calls: RefCell::new(Vec::new()),
            fail_at: Some(1),
        };
        assert_eq!(
            register_uffd_minor_regions(&failing, &guest_memory),
            Err("register failed")
        );
        assert_eq!(failing.calls.borrow().len(), 2);
    }
}
