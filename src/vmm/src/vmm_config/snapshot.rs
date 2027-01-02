// Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Configurations used in the snapshotting context.

use std::path::PathBuf;

/// For crates that depend on `vmm` we export.
use serde::{Deserialize, Serialize};

use super::machine_config::HugePageConfig;

/// The snapshot type options that are available when
/// creating a new snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub enum SnapshotType {
    /// Diff snapshot.
    Diff,
    /// Full snapshot.
    #[default]
    Full,
}

/// Specifies the method through which guest memory will get populated when
/// resuming from a snapshot:
/// 1) A file that contains the guest memory to be loaded,
/// 2) An UDS where a custom page-fault handler process is listening for the UFFD set up by
///    Firecracker to handle its guest memory page faults,
/// 3) Like 2), but guest memory is backed by a memfd which is also handed to the process.
///    This one is also valid at boot (`machine-config.mem_backend`), without the UFFD.
/// 4) An UDS over which a handler process first hands Firecracker a shared backing file
///    and then serves minor faults on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum MemBackendType {
    /// Guest memory contents will be loaded from a file.
    File,
    /// Guest memory will be served through UFFD by a separate process.
    Uffd,
    /// Guest memory is backed by a memfd shared with a separate process. On restore, that
    /// process also serves page faults through UFFD.
    SharedMemfd,
    /// Guest memory is mapped `MAP_PRIVATE` over a backing file received from the handler
    /// over the UDS. The userfaultfd is registered in `UFFDIO_REGISTER_MODE_MINOR`, so the
    /// handler resolves faults with `UFFDIO_CONTINUE`. Clean pages are shared through the
    /// page cache and guest writes use ordinary copy-on-write memory.
    UffdMinor,
}

/// Stores the configuration that will be used for creating a snapshot.
#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateSnapshotParams {
    /// This marks the type of snapshot we want to create.
    /// The default value is `Full`, which means a full snapshot.
    #[serde(default = "SnapshotType::default")]
    pub snapshot_type: SnapshotType,
    /// Path to the file that will contain the microVM state.
    pub snapshot_path: PathBuf,
    /// Path to the file that will contain the guest memory. This or `mem_map_path` is required,
    /// not both.
    #[serde(default)]
    pub mem_file_path: Option<PathBuf>,
    /// Save the microVM state alone, and write to this new file where guest memory is in this
    /// process, as the JSON that a userfaultfd handler gets. The caller reads the memory from the
    /// paused process. Pages stay dirty, as nothing here has saved them.
    #[serde(default)]
    pub mem_map_path: Option<PathBuf>,
    /// With `mem_map_path`, after marks were taken while the microVM ran: the new file for the
    /// pages written since, the ones that saving the devices wrote included.
    #[serde(default)]
    pub marks_path: Option<PathBuf>,
    /// Whether to fsync the snapshot state and guest memory files.
    /// Activated virtio-block devices are always fsync'd, independently of this.
    #[serde(default = "default_sync_snapshot_files")]
    pub sync_snapshot_files: bool,
    /// The memory file that guest memory was restored from. A page that is not in memory is
    /// taken from it, not asked from the memory server. Only for a full snapshot into a new or
    /// empty file, of a VM without a balloon.
    #[serde(default)]
    pub base_mem_file_path: Option<PathBuf>,
}

/// What to copy ahead of a snapshot, while the microVM runs.
#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CopyAheadParams {
    /// The type of the snapshot that will be created.
    #[serde(default = "SnapshotType::default")]
    pub snapshot_type: SnapshotType,
    /// The `mem_file_path` of the snapshot that will be created: a new or empty file, or for a
    /// Diff also one that holds the guest memory of the last snapshot.
    pub mem_file_path: PathBuf,
}

/// Where to say which pages were written, while the microVM runs.
#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TakeMarksParams {
    /// The new file for the pages written or discarded since the last time: a bit for each page in
    /// the order of a memory file, in little-endian words of 64 pages.
    pub marks_path: PathBuf,
    /// A new file for where guest memory is in this process, as
    /// [`CreateSnapshotParams::mem_map_path`].
    #[serde(default)]
    pub mem_map_path: Option<PathBuf>,
}

/// Default value for [CreateSnapshotParams::sync_snapshot_files].
fn default_sync_snapshot_files() -> bool {
    true
}

/// Allows for changing the mapping between tap devices and host devices
/// during snapshot restore
#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct NetworkOverride {
    /// The index of the interface to modify
    pub iface_id: String,
    /// The new name of the interface to be assigned
    pub host_dev_name: String,
    /// An open descriptor of a queue of `host_dev_name` that this process inherited. The
    /// load uses it instead of opening the device: it attaches nothing to the device, and
    /// the device keeps its queue when this process exits, for as long as the process that
    /// attached it holds its own copy.
    #[serde(default)]
    pub host_dev_fd: Option<i32>,
}

/// Allows for changing the host UDS of the vsock backend during snapshot restore
#[derive(Debug, PartialEq, Eq, Deserialize)]
pub struct VsockOverride {
    /// The path to the UDS that will be used for the vsock interface
    pub uds_path: String,
}

/// Allows for changing the backing file of a block device during snapshot restore
#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriveOverride {
    /// The ID of the drive to modify
    pub drive_id: String,
    /// The new path of the drive's backing file
    pub path_on_host: String,
}

/// Allows for changing the backing file of a pmem device during snapshot restore
#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PmemOverride {
    /// The ID of the pmem device to modify
    pub id: String,
    /// The new path of the pmem device's backing file
    pub path_on_host: String,
}

/// Selects the huge-page configuration to use when loading a snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub enum SnapshotLoadHugePageConfig {
    /// Reuse the huge-page configuration serialized in the snapshot.
    #[default]
    Snapshot,
    /// Use the host's default memory-mapping behavior.
    None,
    /// Advise the kernel to use transparent huge pages for guest memory.
    Transparent,
    /// Back guest memory by 2 MiB hugetlbfs pages.
    #[serde(rename = "2M")]
    Hugetlbfs2M,
}

impl SnapshotLoadHugePageConfig {
    /// Resolves the configuration against the value serialized in the snapshot.
    pub fn resolve(self, snapshot: HugePageConfig) -> HugePageConfig {
        match self {
            Self::Snapshot => snapshot,
            Self::None => HugePageConfig::None,
            Self::Transparent => HugePageConfig::Transparent,
            Self::Hugetlbfs2M => HugePageConfig::Hugetlbfs2M,
        }
    }
}

/// Stores the configuration that will be used for loading a snapshot.
#[derive(Debug, PartialEq, Eq)]
pub struct LoadSnapshotParams {
    /// Path to the file that contains the microVM state to be loaded.
    pub snapshot_path: PathBuf,
    /// Specifies guest memory backend configuration.
    pub mem_backend: MemBackendConfig,
    /// Whether KVM dirty page tracking should be enabled, to space optimization
    /// of differential snapshots.
    pub track_dirty_pages: bool,
    /// When set to true, the vm is also resumed if the snapshot load
    /// is successful.
    pub resume_vm: bool,
    /// The network devices to override on load.
    pub network_overrides: Vec<NetworkOverride>,
    /// When set, the vsock backend UDS path will be overridden
    pub vsock_override: Option<VsockOverride>,
    /// The block devices whose backing files to override on load.
    pub drive_overrides: Vec<DriveOverride>,
    /// The pmem devices whose backing files to override on load.
    pub pmem_overrides: Vec<PmemOverride>,
    /// [x86_64 only] When set to true, passes `KVM_CLOCK_REALTIME` to `KVM_SET_CLOCK` on restore,
    /// advancing kvmclock by the wall-clock time elapsed since the snapshot was taken. When false
    /// (default), kvmclock resumes from where it was at snapshot time.
    pub clock_realtime: bool,
    /// Selects the huge-page configuration to use for the restored microVM.
    pub huge_pages: SnapshotLoadHugePageConfig,
    /// A list of the pages that the guest will soon touch, from an earlier restore of this
    /// snapshot (`vstate::prefault_list` has its format). The pages that it will write are copied
    /// before the load ends. A list that cannot be used is logged, and the load goes on.
    pub prefault_list_path: Option<PathBuf>,
    /// Also enter all pages of the list in the guest's stage-2 page tables, so that its first
    /// access to them does not leave the guest. x86_64 only.
    pub prefault_list_map: bool,
}

/// Stores the configuration for loading a snapshot that is provided by the user.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadSnapshotConfig {
    /// Path to the file that contains the microVM state to be loaded.
    pub snapshot_path: PathBuf,
    /// Path to the file that contains the guest memory to be loaded. To be used only if
    /// `mem_backend` is not specified.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mem_file_path: Option<PathBuf>,
    /// Guest memory backend configuration. Is not to be used in conjunction with `mem_file_path`.
    /// None value is allowed only if `mem_file_path` is present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mem_backend: Option<MemBackendConfig>,
    /// Whether or not to enable KVM dirty page tracking.
    #[serde(default)]
    #[deprecated]
    pub enable_diff_snapshots: bool,
    /// Whether KVM dirty page tracking should be enabled.
    #[serde(default)]
    pub track_dirty_pages: bool,
    /// Whether or not to resume the vm post snapshot load.
    #[serde(default)]
    pub resume_vm: bool,
    /// The network devices to override on load.
    #[serde(default)]
    pub network_overrides: Vec<NetworkOverride>,
    /// Whether or not to override the vsock backend UDS path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vsock_override: Option<VsockOverride>,
    /// The block devices whose backing files to override on load.
    #[serde(default)]
    pub drive_overrides: Vec<DriveOverride>,
    /// The pmem devices whose backing files to override on load.
    #[serde(default)]
    pub pmem_overrides: Vec<PmemOverride>,
    /// [x86_64 only] When set to true, passes `KVM_CLOCK_REALTIME` to `KVM_SET_CLOCK` on restore.
    #[serde(default)]
    pub clock_realtime: bool,
    /// Selects the huge-page configuration to use for the restored microVM.
    #[serde(default)]
    pub huge_pages: SnapshotLoadHugePageConfig,
    /// A list of the pages that the guest will soon touch, from an earlier restore of this
    /// snapshot (`vstate::prefault_list` has its format). The pages that it will write are copied
    /// before the load ends. A list that cannot be used is logged, and the load goes on.
    #[serde(default)]
    pub prefault_list_path: Option<PathBuf>,
    /// Also enter all pages of the list in the guest's stage-2 page tables, so that its first
    /// access to them does not leave the guest. x86_64 only.
    #[serde(default)]
    pub prefault_list_map: bool,
}

/// Stores the configuration used for managing snapshot memory.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MemBackendConfig {
    /// Path to the backend used to handle the guest memory.
    pub backend_path: PathBuf,
    /// Specifies the guest memory backend type.
    pub backend_type: MemBackendType,
    /// File backend only: a file of `<offset> <length>` lines, in bytes of the memory file,
    /// naming the pages the guest is expected to write soon after the restore. Each range is
    /// populated writable (MADV_POPULATE_WRITE) before the VM runs, so the guest's first write
    /// to such a page does not take a copy-on-write fault, and the two TLB invalidations it
    /// brings, while the vCPU waits. Ranges outside the memory file's regions are ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_set_path: Option<PathBuf>,
    /// File backend only: parts of the memory file, as offset and length in bytes, that hold only
    /// zeros. The guest gets fresh memory there, and what the file holds is not looked at, so a
    /// range with data in it corrupts the guest. Without the field the restore looks for the holes
    /// of the file itself, which is slow when many restores of one file do it at once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_ranges: Option<Vec<[u64; 2]>>,
}

/// The microVM state options.
#[derive(Debug, Deserialize, Serialize)]
pub enum VmState {
    /// The microVM is paused, which means that we can create a snapshot of it.
    Paused,
    /// The microVM is resumed; this state should be set after we load a snapshot.
    Resumed,
}

/// Keeps the microVM state necessary in the snapshotting context.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Vm {
    /// The microVM state, which can be `paused` or `resumed`.
    pub state: VmState,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_uffd_minor_backend_request() {
        let config: MemBackendConfig = serde_json::from_str(
            r#"{"backend_path":"/run/fcvm/uffd.sock","backend_type":"UffdMinor"}"#,
        )
        .unwrap();
        assert_eq!(config.backend_type, MemBackendType::UffdMinor);
        assert_eq!(config.backend_path, PathBuf::from("/run/fcvm/uffd.sock"));
    }
}
