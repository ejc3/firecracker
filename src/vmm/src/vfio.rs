// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ops::DerefMut;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::{Arc, Barrier};

use arrayvec::ArrayVec;
use kvm_bindings::{
    KVM_MEM_READONLY, kvm_create_device, kvm_device_type_KVM_DEV_TYPE_VFIO,
    kvm_userspace_memory_region,
};
use vfio_bindings::bindings::vfio::*;
pub use vfio_ioctls::{
    VfioContainer, VfioDevice as InternalVfioDevice, VfioDeviceFd, VfioRegionInfoCap,
    VfioRegionInfoCapSparseMmap, VfioRegionSparseMmapArea,
};
use vm_allocator::{AddressAllocator, AllocPolicy, RangeInclusive};
use vm_memory::{GuestMemoryBackend, GuestMemoryRegion};
use vmm_sys_util::eventfd::EventFd;
use zerocopy::IntoBytes;

use crate::arch::host_page_size;
use crate::logger::{debug, error, info, warn};
use crate::pci::configuration::{
    BAR0_REG_IDX, Bars, COMMAND_BUS_MASTER_ENABLE, COMMAND_INTX_DISABLE, COMMAND_IO_SPACE_ENABLE,
    COMMAND_MEMORY_SPACE_ENABLE, COMMAND_REG, NUM_BAR_REGS, ROM_BAR_REG,
};
use crate::pci::msix::{MsixCap, MsixConfig};
use crate::pci::{PciCapabilityId, PciDevice, PciExpressCapabilityId, PciSBDF};
use crate::utils::{
    align_down_host_page, align_up_host_page, is_host_page_aligned, offset_from_lower_host_page,
    u64_to_usize, usize_to_u64,
};
use crate::vmm_config::device_passthrough::DevicePassthroughConfig;
use crate::vstate::bus::{BusDevice, BusError};
use crate::vstate::interrupts::InterruptError;
use crate::vstate::memory::{GuestMemoryMmap, GuestRegionType};
use crate::vstate::resources::ResourceAllocator;
use crate::vstate::vm::{KvmVm, VmError};

// Number of 4 byte registers in the config space
const PCI_CONFIG_SPACE_REGS: u16 = 1024;
// First BAR offset in the PCI config space.
const PCI_CONFIG_BAR_OFFSET: u32 = 0x10;
// Capability register offset in the PCI config space.
const PCI_CONFIG_CAPABILITY_OFFSET: u32 = 0x34;
// Extended capabilities register offset in the PCI config space.
const PCI_CONFIG_EXTENDED_CAPABILITY_OFFSET: u16 = 0x100;
// IO BAR when first BAR bit is 1.
const PCI_CONFIG_IO_BAR: u32 = 1 << 0;
// 64-bit memory bar flag.
const PCI_CONFIG_MEMORY_BAR_64BIT: u32 = 1 << 2;
// Prefetchable BAR bit
const PCI_CONFIG_BAR_PREFETCHABLE: u32 = 1 << 3;

/// VfioError
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum VfioError {
    /// Failed to allocate guest address for BAR
    BarAllocation,
    /// Mmap failed: {0:?}
    Mmap(std::io::Error),
    /// Failed to allocate KVM slot
    KvmSlot,
    /// Failed to set KVM user memory region: {0}
    SetUserMemoryRegion(VmError),
    /// Failed to move MMIO bus range: {0}
    MoveBusRange(BusError),
    /// vfio-ioctls crate error: {0}
    VfioIoctls(#[from] vfio_ioctls::VfioError),
    /// Cannot create Msix vector group: {0}
    MsixConfig(#[from] InterruptError),
    /// Device does not provide MSIx irq
    NoMsixIrq,
    /// KVM failed to create KVM_DEV_TYPE_VFIO device: {0}
    KvmCreateVfioDevice(kvm_ioctls::Error),
    /// BAR{0} MSI-X table at offset {1:#x} size {2:#x} does not fit in region of size {3:#x}
    MsixTableOutOfRange(u8, u64, u64, u64),
    /// BAR{0} sparse mmap area at offset {1:#x} size {2:#x} does not fit in region of size {3:#x}
    SparseMmapAreaOutOfRange(u8, u64, u64, u64),
    /// BAR{0} sparse mmap area at gpa {1:#x} size {2:#x} overlaps MSI-X at gpa {3:#x} size {4:#x}
    SparseMmapAreaOverlapsMsixTable(u8, u64, u64, u64, u64),
    /// Failed to fault in guest memory [{0:#x}..{1:#x}) before pinning it for DMA: {2}
    PopulateGuestMemory(u64, u64, std::io::Error),
}

/// Each used BAR has exactly one emulated area covering the whole BAR.
pub type VfioBarEmulatedAreas = ArrayVec<VfioBarEmulatedArea, { NUM_BAR_REGS as usize }>;

/// Description of the BAR area where reads/writes are emulated. Since mmapped areas take
/// precedence, only accesses to the parts of the BAR which are not mmapped (including the MSIx
/// table) are trapped.
#[derive(Debug, Copy, Clone)]
pub struct VfioBarEmulatedArea {
    bar_idx: u8,
    /// GPA of the area
    pub gpa: u64,
    /// Size of the area
    pub size: u64,
}

/// Wrapper around `Bars` types to automate dropping
#[derive(Debug)]
struct VfioBars {
    /// BARs as the guest sees them, with the addresses the guest wrote to their registers.
    guest_bars: Bars,
    /// BARs as the VMM uses them: the ranges handed out by the resource allocator, so they are the
    /// ones to give back on drop. They follow `guest_bars` on BAR relocation.
    vmm_bars: Bars,
    vm: Arc<KvmVm>,
}

impl VfioBars {
    fn new(
        vm: Arc<KvmVm>,
        bar_infos: &[VfioBarInfo; NUM_BAR_REGS as usize],
    ) -> Result<Self, VfioError> {
        let bars = {
            let mut resource_allocator_lock = vm.resource_allocator();
            let resource_allocator = resource_allocator_lock.deref_mut();
            vfio_allocate_memory_ranges_for_bars(resource_allocator, bar_infos)?
        };
        Ok(Self {
            guest_bars: bars,
            vmm_bars: bars,
            vm,
        })
    }
}

impl Drop for VfioBars {
    fn drop(&mut self) {
        let mut resource_allocator_lock = self.vm.resource_allocator();
        let resource_allocator = resource_allocator_lock.deref_mut();
        vfio_deallocate_memory_ranges_for_bars(resource_allocator, &self.vmm_bars);
    }
}

/// Information about the bar mapping
#[derive(Debug, Copy, Clone)]
struct VfioBarMapping {
    kvm_slot: u32,
    kvm_flags: u32,
    gpa: u64,
    size: u64,
    hva: u64,
}

/// Container for everything MSIx related
#[derive(Debug)]
struct VfioMsixState {
    /// Register idx where the capability is in the configuration space
    register: u8,
    cap: MsixCap,
    config: MsixConfig,
}

/// Mask for specific register in the configuration space
#[derive(Debug)]
struct VfioRegisterMask {
    /// Register id to mask
    register: u16,
    /// Mask for bits which should remain intact.
    /// Applied as (R & mask) | value
    mask: u32,
    /// Value to use with the mask
    value: u32,
}

/// The VFIO device information
pub struct VfioDevice {
    /// Configuration with which the device was created
    pub config: DevicePassthroughConfig,
    /// SBDF of the device in the configuration space
    pub sbdf: PciSBDF,
    /// The open VFIO device. Shared only with a [`KeptVfioDevice`] taken by
    /// [`VfioDevice::keep_open`], which keeps it open after this is dropped.
    device: Arc<InternalVfioDevice>,
    bars: VfioBars,
    bar_mappings: Vec<VfioBarMapping>,
    /// Areas of the BARs which are emulated instead of being mapped into the guest.
    pub emulated_areas: VfioBarEmulatedAreas,
    msix_state: VfioMsixState,
    masks: Vec<VfioRegisterMask>,
    vm: Arc<KvmVm>,
}

impl std::fmt::Debug for VfioDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VfioDevice")
            .field("config", &self.config)
            .field("sbdf", &self.sbdf)
            .finish()
    }
}

/// A passthrough device detached from the guest whose VFIO device stays open.
///
/// While it is open its IOMMU group stays in the VFIO container, so the container keeps its
/// DMA mappings of guest memory. Without it, the last group leaving the container unmaps and
/// unpins all of guest memory, and an SMMUv3 without range invalidation (Graviton2) invalidates
/// its IOTLB one 4 KiB page per command: 9.5 s for a 6 GiB guest, measured with bpftrace on a
/// g5g.metal (`vfio_unmap_unpin`, 24,738 command lists). A later attach then has to fault in and
/// pin all of guest memory again.
pub struct KeptVfioDevice {
    /// The host address of the device.
    pub host_sbdf: PciSBDF,
    device: Arc<InternalVfioDevice>,
}

impl std::fmt::Debug for KeptVfioDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeptVfioDevice")
            .field("host_sbdf", &self.host_sbdf)
            .finish()
    }
}

impl VfioDevice {
    /// Create new VfioDevice. With `kept`, the device it names is reused, already open,
    /// instead of being opened again; it must be the device `config.sbdf` names.
    pub fn new(
        container: &Arc<VfioContainer>,
        vm: &Arc<KvmVm>,
        config: DevicePassthroughConfig,
        sbdf: PciSBDF,
        kept: Option<KeptVfioDevice>,
    ) -> Result<VfioDevice, VfioError> {
        if let Some(kept) = &kept {
            assert_eq!(kept.host_sbdf, config.sbdf);
        }
        vfio_init_device(container, vm, config, sbdf, kept.map(|kept| kept.device))
    }

    /// A handle that keeps this device's VFIO device open after this is dropped, which
    /// leaves its group, and the container's DMA mappings, in place (see [`KeptVfioDevice`]).
    pub fn keep_open(&self) -> KeptVfioDevice {
        KeptVfioDevice {
            host_sbdf: self.config.sbdf,
            device: self.device.clone(),
        }
    }

    fn maybe_relocate_all_bars(&mut self) {
        vfio_maybe_relocate_all_bars(self);
    }
}

impl Drop for VfioDevice {
    fn drop(&mut self) {
        vfio_deinit_device(self);
    }
}

// Internal type for distributing the emulated area accesses
// between different components
#[derive(Debug)]
enum HandleBarAccessResult {
    // Access partially overlaps MSIx table
    PartialOverlap,
    // Need to access MSIx table at some offset
    MsixTable(u64),
    // Need to pass access to the device to the specific BAR at specific offset
    Device { bar_idx: u8, offset: u64 },
    // The access is targeting area outside registered BARs
    Unhandled,
}

// Distribute BAR access aiming at the BAR containing MSIx table.
fn vfio_distribute_msix_access(
    emulated_area: &VfioBarEmulatedArea,
    msix_cap: &MsixCap,
    base: u64,
    offset: u64,
    data_len: u64,
) -> HandleBarAccessResult {
    // SAFETY: if this is ever hit it would mean we have a bug in the code which adds
    // VfioBarEmulatedArea into the MmioBus.
    assert_eq!(emulated_area.gpa, base);

    let data_start = offset;
    let data_end = offset + data_len;

    // Layers above must ensure this
    assert!(data_end <= emulated_area.size);

    let (t_off, t_size) = msix_cap.table_bar_offset_and_size();
    let (t_start, t_size) = (t_off as u64, t_size as u64);
    let t_end = t_start + t_size;
    if t_start <= data_start && data_end <= t_end {
        return HandleBarAccessResult::MsixTable(offset - t_start);
    }
    // Reject partial overlap with table.
    // This should not happen in normal operations, but malicious
    // driver can try this.
    // In this case it should be fine to ignore the access altogether
    if data_start < t_end && t_start < data_end {
        return HandleBarAccessResult::PartialOverlap;
    }

    HandleBarAccessResult::Device {
        bar_idx: emulated_area.bar_idx,
        offset,
    }
}

// Distribute BAR access aiming at the emulated areas
fn vfio_distribute_emulated_access(
    emulated_areas: &[VfioBarEmulatedArea],
    msix_cap: &MsixCap,
    base: u64,
    offset: u64,
    data_len: u64,
) -> HandleBarAccessResult {
    for area in emulated_areas.iter() {
        if area.gpa == base {
            let result = if area.bar_idx == msix_cap.table_bir() {
                vfio_distribute_msix_access(area, msix_cap, base, offset, data_len)
            } else {
                HandleBarAccessResult::Device {
                    bar_idx: area.bar_idx,
                    offset,
                }
            };
            return result;
        }
    }
    // All accesses must land within an emulated area
    // but there is a race condition which `Bus` dispatch code does not handle right now that can
    // sneak invalid `base` into dispatch code. Until we figure out how to handle this in the
    // `Bus`, we have to have a workaround here.
    HandleBarAccessResult::Unhandled
}

impl BusDevice for VfioDevice {
    fn read(&mut self, base: u64, offset: u64, data: &mut [u8]) {
        match vfio_distribute_emulated_access(
            &self.emulated_areas,
            &self.msix_state.cap,
            base,
            offset,
            usize_to_u64(data.len()),
        ) {
            HandleBarAccessResult::PartialOverlap => {
                warn!(
                    "[{}] BusDevice::read ignoring read with partial overlap: base: {base:#x} \
                     offset: {offset:#x}",
                    self.config.id
                );
                data.fill(0);
            }
            HandleBarAccessResult::MsixTable(offset) => {
                self.msix_state.config.read_table(offset, data);
            }
            HandleBarAccessResult::Device { bar_idx, offset } => {
                let region_size = self.device.get_region_size(bar_idx as u32);
                // If this ever fires, we have a bug in emulated area calculation code since
                // the area expands past the region end
                assert!(offset + usize_to_u64(data.len()) <= region_size);
                self.device.region_read(bar_idx as u32, data, offset);
            }
            HandleBarAccessResult::Unhandled => {
                warn!(
                    "[{}] Skipping read from the area outside any registered BAR: {:#x}@{:#x}",
                    self.config.id,
                    data.len(),
                    base
                );
            }
        }
    }

    fn write(&mut self, base: u64, offset: u64, data: &[u8]) -> Option<Arc<Barrier>> {
        match vfio_distribute_emulated_access(
            &self.emulated_areas,
            &self.msix_state.cap,
            base,
            offset,
            usize_to_u64(data.len()),
        ) {
            HandleBarAccessResult::PartialOverlap => {
                warn!(
                    "[{}] BusDevice::write ignoring write with partial overlap: base: {base:#x} \
                     offset: {offset:#x}",
                    self.config.id
                );
            }
            HandleBarAccessResult::MsixTable(offset) => {
                self.msix_state.config.write_table(offset, data);
            }
            HandleBarAccessResult::Device { bar_idx, offset } => {
                let region_size = self.device.get_region_size(bar_idx as u32);
                // If this ever fires, we have a bug in emulated area calculation code since
                // the area expands past the region end
                assert!(offset + usize_to_u64(data.len()) <= region_size);
                self.device.region_write(bar_idx as u32, data, offset);
            }
            HandleBarAccessResult::Unhandled => {
                warn!(
                    "[{}] Skipping write to the area outside any registered BAR: {:#x}@{:#x}",
                    self.config.id,
                    data.len(),
                    base
                );
            }
        }
        None
    }
}

fn vfio_device_memory_space_enabled(device: &InternalVfioDevice) -> bool {
    let command_reg_offset = COMMAND_REG as u64 * 4;
    let mut result: u32 = 0;
    device.region_read(
        VFIO_PCI_CONFIG_REGION_INDEX,
        result.as_mut_bytes(),
        command_reg_offset,
    );
    result & COMMAND_MEMORY_SPACE_ENABLE != 0
}

fn vfio_device_reset_command_reg(device: &InternalVfioDevice) {
    let command_reg_offset = COMMAND_REG as u64 * 4;
    let mut reg: u32 = 0;
    device.region_read(
        VFIO_PCI_CONFIG_REGION_INDEX,
        reg.as_mut_bytes(),
        command_reg_offset,
    );
    // Reset I/O space, memory space, bus master and INTx disable bits to their default
    // value of 0. This is the state the guest expects the device to be in during init.
    reg &= !(COMMAND_IO_SPACE_ENABLE
        | COMMAND_MEMORY_SPACE_ENABLE
        | COMMAND_BUS_MASTER_ENABLE
        | COMMAND_INTX_DISABLE);

    // Only write the command register, the status register has write-1-to-clear bits
    device.region_write(
        VFIO_PCI_CONFIG_REGION_INDEX,
        &reg.as_bytes()[..2],
        command_reg_offset,
    );
}

impl PciDevice for VfioDevice {
    fn write_config_register(
        &mut self,
        reg_idx: u16,
        offset: u8,
        data: &[u8],
    ) -> Option<Arc<Barrier>> {
        let mut handled: bool = false;
        if BAR0_REG_IDX <= reg_idx && reg_idx < BAR0_REG_IDX + u16::from(NUM_BAR_REGS) {
            // reg_idx is in [BAR0_REG, BAR0_REG+NUM_BAR_REGS), so the difference is 0..5.
            #[allow(clippy::cast_possible_truncation)]
            let bar_idx = (reg_idx - BAR0_REG_IDX) as u8;
            // offset is within a 4-byte PCI config register (0..3).
            self.bars.guest_bars.write(bar_idx, offset, data);

            // With memory decoding disabled, relocation happens once it is enabled
            // Also skip writes for the BAR size query dance
            if vfio_device_memory_space_enabled(&self.device) && data != [0xff; 4] {
                let bar_idx = if self.bars.vmm_bars.bar_idx_valid(bar_idx) {
                    bar_idx
                } else {
                    bar_idx - 1
                };
                vfio_maybe_relocate_bar(
                    &mut self.bars,
                    bar_idx,
                    &mut self.emulated_areas,
                    &mut self.bar_mappings,
                    &self.vm,
                );
            }

            // write is passed through to the kernel in case it needs to know
            // about them.
        } else if reg_idx == ROM_BAR_REG {
            // We don't support ROM BAR
            handled = true;
            warn!(
                "[{}] PciDevice::write_config_register ignoring write to the ROM BAR: offset: \
                 {offset:#x}",
                self.config.id
            );
        } else if reg_idx == u16::from(self.msix_state.register) {
            // offset is within a 4-byte PCI config register (0..3).
            self.msix_state.config.write_msg_ctl_register(offset, data);
            // Don't set `handled` since we need to passthrough write
            // to the msg_ctl register to the device, so it will enable Msix
            // interrupts
        } else if reg_idx == COMMAND_REG {
            // This is special write that can force us to relocate BARs
            handled = true;

            let mem_enabled_before = vfio_device_memory_space_enabled(&self.device);

            let config_offset = reg_idx as u64 * 4 + offset as u64;
            self.device
                .region_write(VFIO_PCI_CONFIG_REGION_INDEX, data, config_offset);

            if !mem_enabled_before && vfio_device_memory_space_enabled(&self.device) {
                self.maybe_relocate_all_bars();
            }
        } else {
            // If we mask some registers, there is no reason to allow writing to them
            handled |= self.masks.iter().any(|m| m.register == reg_idx);
        }
        if !handled {
            let config_offset = reg_idx as u64 * 4 + offset as u64;
            self.device
                .region_write(VFIO_PCI_CONFIG_REGION_INDEX, data, config_offset);
        }
        None
    }
    fn read_config_register(&mut self, reg_idx: u16) -> u32 {
        let mut result: u32 = 0;
        if BAR0_REG_IDX <= reg_idx && reg_idx < BAR0_REG_IDX + u16::from(NUM_BAR_REGS) {
            // reg_idx is in [BAR0_REG, BAR0_REG+NUM_BAR_REGS), so the difference is 0..5.
            #[allow(clippy::cast_possible_truncation)]
            let bar_idx = (reg_idx - BAR0_REG_IDX) as u8;
            self.bars.guest_bars.read(bar_idx, 0, result.as_mut_bytes());
        } else if reg_idx == ROM_BAR_REG {
            // We don't support ROM BAR
            warn!(
                "[{}] PciDevice::read_config_register ignoring read to the ROM BAR",
                self.config.id
            );
        } else {
            let config_offset = reg_idx as u64 * 4;
            self.device.region_read(
                VFIO_PCI_CONFIG_REGION_INDEX,
                result.as_mut_bytes(),
                config_offset,
            );
            if reg_idx == u16::from(self.msix_state.register) {
                // Since we emulate the MsixCap, we need to set the Mask and Msix enable bits to
                // values we have, and not what device has.
                let msg_ctl = self.msix_state.config.as_msg_ctl();
                result &= 0x0000ffff;
                result |= u32::from(msg_ctl) << 16;
            }
            if let Some(mask) = self.masks.iter().find(|mask| mask.register == reg_idx) {
                result = (result & mask.mask) | mask.value;
            }
        }
        result
    }
}

/// Go through the PCI config space and reads all legacy and PCIe capabilities. Find the MSIx
/// cap if present and construct an array of masks which should be used to overwrite values in the
/// config space during read operations.
fn vfio_get_pci_capabilities(
    config_space: &[u32; PCI_CONFIG_SPACE_REGS as usize],
) -> (Option<(MsixCap, u8)>, Vec<VfioRegisterMask>) {
    let (msix_cap_and_register, has_pci_express_cap) = vfio_read_legacy_caps(config_space);

    // PCIe extended capabilities only exist if the device exposes a PCI Express capability.
    let masks = if has_pci_express_cap {
        vfio_read_extended_caps(config_space)
    } else {
        Vec::new()
    };

    (msix_cap_and_register, masks)
}

/// Minor utility function to read `bytes.len()` bytes from `config_space` starting at `offset`.
fn vfio_config_space_read_bytes(
    config_space: &[u32; PCI_CONFIG_SPACE_REGS as usize],
    offset: u32,
    bytes: &mut [u8],
) {
    let reg_idx = offset / 4;
    let in_reg_offset = offset % 4;
    let reg = config_space[reg_idx as usize];
    bytes.copy_from_slice(&reg.as_bytes()[in_reg_offset as usize..][0..bytes.len()]);
}

/// Walk the legacy PCI capability list. Return the MSI-X capability together with the register it
/// resides in (if present) and whether the device exposes a PCI Express capability.
fn vfio_read_legacy_caps(
    config_space: &[u32; PCI_CONFIG_SPACE_REGS as usize],
) -> (Option<(MsixCap, u8)>, bool) {
    let mut next_cap_offset: u8 = 0;
    vfio_config_space_read_bytes(
        config_space,
        PCI_CONFIG_CAPABILITY_OFFSET,
        next_cap_offset.as_mut_bytes(),
    );
    debug!("PCI CAPS offset: {}", next_cap_offset);

    let mut msix_cap_and_register = None;
    let mut has_pci_express_cap = false;
    // The legacy region with PCI cap is 256 bytes long and
    // split into 4 byte registers.
    const LOOP_UPPER_BOUND: u32 = 256 / 4;
    let mut loop_counter: u32 = 0;
    while next_cap_offset != 0 && loop_counter < LOOP_UPPER_BOUND {
        loop_counter += 1;

        // clear low 2 bits just in case to get 4 byte aligned address
        next_cap_offset &= 0xfc;

        let mut cap_id_and_next_ptr: u16 = 0;
        vfio_config_space_read_bytes(
            config_space,
            next_cap_offset as u32,
            cap_id_and_next_ptr.as_mut_bytes(),
        );

        let current_cap_offset = next_cap_offset;

        // PCIe spec revision 6.0: 7.5.3.1 PCI Express Capability List Register
        // |       32-16     |          15-8           |      7-0      |
        // |   Cap register  | Next Capability Pointer | Capability ID |
        let cap_id: u8 = (cap_id_and_next_ptr & 0xff) as u8;
        next_cap_offset = ((cap_id_and_next_ptr & 0xff00) >> 8) as u8;
        debug!("PCI CAP id: {cap_id} next offset: {next_cap_offset:#x}");

        let cap = PciCapabilityId::from(cap_id);
        let register = current_cap_offset / 4;
        debug!("Found pci cap: {cap:?} at offset: {current_cap_offset:#x}({register})");

        match cap {
            PciCapabilityId::PciExpress => {
                has_pci_express_cap = true;
            }
            PciCapabilityId::MsiX => {
                // PCIe spec revision 6.0: 7.7.2 MSI-X Capability and Table Structure
                let mut msg_ctl: u16 = 0;
                let mut table: u32 = 0;
                let mut pba: u32 = 0;
                vfio_config_space_read_bytes(
                    config_space,
                    (current_cap_offset as u32) + 2,
                    msg_ctl.as_mut_bytes(),
                );
                vfio_config_space_read_bytes(
                    config_space,
                    (current_cap_offset as u32) + 4,
                    table.as_mut_bytes(),
                );
                vfio_config_space_read_bytes(
                    config_space,
                    (current_cap_offset as u32) + 8,
                    pba.as_mut_bytes(),
                );
                msix_cap_and_register = Some((
                    MsixCap {
                        msg_ctl,
                        table,
                        pba,
                    },
                    register,
                ));
            }
            _ => {
                // We don't mask legacy PCI capabilities, so all of them will be presented to the
                // guest.
            }
        };
    }

    (msix_cap_and_register, has_pci_express_cap)
}

/// Walk the PCIe extended capability list and construct an array of masks which should be used to
/// overwrite values in the config space during read operations.
fn vfio_read_extended_caps(
    config_space: &[u32; PCI_CONFIG_SPACE_REGS as usize],
) -> Vec<VfioRegisterMask> {
    let mut masks = Vec::new();
    let mut next_cap_offset: u16 = PCI_CONFIG_EXTENDED_CAPABILITY_OFFSET;

    // The PCIe region is 4K in size and split into 4 byte registers
    const LOOP_UPPER_BOUND: u16 = PCI_CONFIG_SPACE_REGS;
    let mut loop_counter: u16 = 0;
    while next_cap_offset != 0 && loop_counter < LOOP_UPPER_BOUND {
        loop_counter += 1;

        // clear high 4 bits and low 2 bits to get 12 bit value of 4 byte aligned address
        next_cap_offset &= 0x0ffc;

        let mut cap_id_and_next_ptr: u32 = 0;
        vfio_config_space_read_bytes(
            config_space,
            next_cap_offset as u32,
            cap_id_and_next_ptr.as_mut_bytes(),
        );

        let current_cap_offset = next_cap_offset;

        // PCIe spec revision 6.0: 7.7.3.1 Secondary PCI Express Extended Capability Header
        // |           31-20        |         19-16       |          15-0         |
        // | Next capability offset | Capability Version  |   PCIe Capability ID  |
        let cap_id: u16 = (cap_id_and_next_ptr & 0xffff) as u16;
        next_cap_offset = (cap_id_and_next_ptr >> 20) as u16;

        let pci_cap = PciExpressCapabilityId::from(cap_id);
        let register = current_cap_offset / 4;
        debug!("Found pci ext cap: {pci_cap:?} cap at offset: {current_cap_offset:#x}({register})");

        // Find registers which contain the headers of PCIe caps we want to filter out of the
        // capability list. The "filtering" is done by changing the "PCI Express Cap ID" part of
        // the register to 0 which represents the "null" capability in the PCIe spec. The actual
        // chain of capabilities is not broken by this action. When guest driver encounters this
        // capability it just jumps to the next one since the "Next Cap Pointer" is intact.
        //
        // NOTE: the list of capabilities is hard-coded for now. In the future this may be
        // configurable from the user side.
        match pci_cap {
            // Mask ARI since we don't implement it
            PciExpressCapabilityId::AlternativeRoutingIdentificationInterpretation |
            // Mask ReBAR since we don't implement it
            PciExpressCapabilityId::ResizeableBar |
            // Mask SR-IOV since it should not be exposed to the VM and it contains host
            // physical addresses of BARs.
            PciExpressCapabilityId::SingleRootIoVirtualization => {
                debug!(
                    "Found {pci_cap:?} cap to be masked: {register}({current_cap_offset:#x})"
                );
                masks.push(VfioRegisterMask {
                    register,
                    mask: 0xffff_0000,
                    value: 0x0000_0000,
                });
            }
            _ => {
                // Rest of PCI Extended capabilities are presented to the guest.
            }
        }
    }

    masks
}

/// Allocate memory ranges for BARs from mmio32 or mmio64 allocators.
fn vfio_allocate_memory_ranges_for_bars(
    resource_allocator: &mut ResourceAllocator,
    bar_infos: &[VfioBarInfo; NUM_BAR_REGS as usize],
) -> Result<Bars, VfioError> {
    let mut bars = Bars::default();
    let mut bar_idx = 0;
    let host_page_size = usize_to_u64(host_page_size());
    while bar_idx < NUM_BAR_REGS {
        let bar_value = bar_infos[bar_idx as usize].bar_value;
        let size = bar_infos[bar_idx as usize].size;

        let is_io_bar = bar_value & PCI_CONFIG_IO_BAR != 0;
        let is_64_bits = bar_value & PCI_CONFIG_MEMORY_BAR_64BIT != 0;
        let is_prefetchable = bar_value & PCI_CONFIG_BAR_PREFETCHABLE != 0;

        if is_64_bits && bar_idx == NUM_BAR_REGS - 1 {
            warn!("BAR{bar_idx} is last BAR but marked as 64bit. Skipping");
            break;
        }

        // This checks both size being power of 2 and size != 0
        if size.is_power_of_two() {
            // PCIe spec revision 6.0: 7.5.1.2.1 Base Address Registers
            // This design implies that all address spaces used are a power of two
            // in size and are naturally aligned.
            let alignment = std::cmp::max(host_page_size, size);

            let gpa;
            if is_io_bar {
                warn!(
                    "BAR{bar_idx} size: {size:>#10x} io_bar: {is_io_bar} 64bits: {is_64_bits} \
                     prefetchable: {is_prefetchable} Skipping IO BAR"
                );
                bar_idx += 1;
                continue;
            }

            if is_64_bits && is_prefetchable {
                match resource_allocator.mmio64_memory.allocate(
                    size,
                    alignment,
                    AllocPolicy::FirstMatch,
                ) {
                    Ok(range) => {
                        gpa = range.start();
                        bars.set_bar_64(bar_idx, gpa, size, is_prefetchable.into());
                    }
                    Err(_) => {
                        vfio_deallocate_memory_ranges_for_bars(resource_allocator, &bars);
                        return Err(VfioError::BarAllocation);
                    }
                }
            } else {
                match resource_allocator.mmio32_memory.allocate(
                    size,
                    alignment,
                    AllocPolicy::FirstMatch,
                ) {
                    Ok(range) => {
                        gpa = range.start();
                        // SAFETY: both `gpa` and `size` went through 32bit resource allocator,
                        // so they must fit in u32
                        #[allow(clippy::cast_possible_truncation)]
                        bars.set_bar_32(bar_idx, gpa as u32, size as u32, is_prefetchable.into());
                    }
                    Err(_) => {
                        vfio_deallocate_memory_ranges_for_bars(resource_allocator, &bars);
                        return Err(VfioError::BarAllocation);
                    }
                }
            }
            debug!(
                "BAR{bar_idx} gpa: [{:#x}..{:#x}] size: {size:>#10x} io_bar: {is_io_bar} 64bits: \
                 {is_64_bits} prefetchable: {is_prefetchable}",
                gpa,
                gpa + size
            );
        } else {
            if size == 0 {
                debug!("BAR{bar_idx} has 0 size. Skipping");
            } else {
                warn!("BAR{bar_idx} has non power of 2 size: {size}. Skipping");
            }
        }
        if is_64_bits {
            bar_idx += 1;
        }
        bar_idx += 1;
    }
    Ok(bars)
}

/// 64bit BARs can be placed in either MMIO window, so the allocator is picked by the address.
fn vfio_bar_allocator(ra: &mut ResourceAllocator, addr: u64) -> &mut AddressAllocator {
    if addr < ra.mmio64_memory.base() {
        &mut ra.mmio32_memory
    } else {
        &mut ra.mmio64_memory
    }
}

/// Give memory ranges allocated for BARs back to the resource allocator
fn vfio_deallocate_memory_ranges_for_bars(resource_allocator: &mut ResourceAllocator, bars: &Bars) {
    let mut bar_idx = 0;
    while bar_idx < NUM_BAR_REGS {
        if bars.bars[bar_idx as usize].used() {
            let start = bars.get_bar_addr(bar_idx);
            let size = bars.get_bar_size(bar_idx);

            // SAFETY: these values were provided by the allocator in the first place
            let range = RangeInclusive::new(start, start + size - 1).unwrap();
            let allocator = vfio_bar_allocator(resource_allocator, start);
            allocator.free(&range).unwrap();
            if bars.bars[bar_idx as usize].is_64bit() {
                bar_idx += 1;
            }
        }
        bar_idx += 1;
    }
}

/// Internal type to store vfio region info from the kernel.
/// Each region corresponds to a single BAR register in the config space (6 in total).
///
/// The `size` parameter represents the size of the `logical` BAR, meaning if BAR0 is 64-bit,
/// then `VfioBarInfo[0]` will have the full 64-bit size, and `VfioBarInfo[1]` will have size 0.
///
/// To determine if the BAR is 32- or 64-bit, use `bar_value` which is a raw value obtained from the
/// config space.
#[derive(Debug, Clone)]
struct VfioBarInfo {
    bar_value: u32,
    flags: u32,
    size: u64,
    offset: u64,
    caps: Vec<VfioRegionInfoCap>,
}

/// Internal type to store areas needed to be mmaped for the device
#[derive(Debug, Clone, Copy)]
struct VfioBarMappableArea {
    gpa: u64,
    /// Offset to use when mmapping the vfio device fd in order to get the needed part of the
    /// region/BAR
    vfio_fd_offset: u64,
    size: u64,
    prot: i32,
}

/// Check if ranges overlap each other (touching does not count)
fn vfio_ranges_overlap(start_a: u64, size_a: u64, start_b: u64, size_b: u64) -> bool {
    start_a.max(start_b) < (start_a + size_a).min(start_b + size_b)
}

/// Calculate different areas of BARs of a device:
/// - every BAR gets its own emulated area, so all guest accesses which are not handled by mmapped
///   areas go through our dispatch code and we do read/write operations on the guest's behalf
/// - mmappable areas of BARs will be `mmap`ed on top of the emulated areas and passed through
///   directly to the guest without any emulation on our side. Since KVM memory slots take
///   precedence, accesses to them are not trapped.
///
/// As an example, the BAR holding the MSIx table is split into this arrangement:
///
/// [ mmapped area ][ emulated MSIx table page ][ mmapped area ]
///
/// where each `area` is host page aligned and only the MSIx table page emulated.
///
/// BARs which the kernel does not allow us to mmap (or the page with the MSIx table in them) or
/// which are smaller than the host page size have no mmappable areas.
fn vfio_calculate_bar_areas(
    bars: &Bars,
    bar_infos: &[VfioBarInfo; NUM_BAR_REGS as usize],
    msix_cap: &MsixCap,
) -> Result<(Vec<VfioBarMappableArea>, VfioBarEmulatedAreas), VfioError> {
    // There are 6 BARs with maximum of 1 MSIx table gap, so the maximum number of mappable areas
    // is 7. The only reason to use `Vec` instead of `ArrayVec` here is that this vector can be
    // populated from the `sparse_mmap_cap` which can contain a different number of areas. But
    // in any case the size here is limited by the `nr_areas` field in the
    // `vfio_region_info_cap_sparse_mmap` struct. This field has the `u32` type.
    let mut mmappable_areas = Vec::with_capacity(7);
    let mut emulated_areas = VfioBarEmulatedAreas::new();
    let mut bar_idx: u8 = 0;

    let host_page_size = usize_to_u64(host_page_size());
    while bar_idx < NUM_BAR_REGS {
        if bars.bars[bar_idx as usize].used() {
            let bar_gpa = bars.get_bar_addr(bar_idx);
            let bar_size = bars.get_bar_size(bar_idx);
            let bar_info = &bar_infos[bar_idx as usize];

            let can_mmap = bar_info.flags & VFIO_REGION_INFO_FLAG_MMAP != 0;
            let mut has_msix_mappable = false;
            let mut sparse_mmap_cap = None;
            for cap in bar_info.caps.iter() {
                match cap {
                    VfioRegionInfoCap::SparseMmap(cap) => sparse_mmap_cap = Some(cap),
                    VfioRegionInfoCap::MsixMappable => has_msix_mappable = true,
                    _ => {}
                }
            }

            let mut msix_table_offset = 0;
            let mut msix_table_size = 0;
            let mut msix_table_gpa = 0;
            let contains_msix_table = bar_idx == msix_cap.table_bir();

            if contains_msix_table {
                let (offset, size) = msix_cap.table_bar_offset_and_size();
                // Since original `offset` and `size` are `u32` and `u16`, their addition
                // cannot overflow when widened to `u64`;
                let (offset, size) = (offset as u64, size as u64);

                if bar_size < offset + size {
                    return Err(VfioError::MsixTableOutOfRange(
                        bar_idx, offset, size, bar_size,
                    ));
                }

                let offset_in_area = offset_from_lower_host_page(offset);
                msix_table_offset = align_down_host_page(offset);
                msix_table_size = align_up_host_page(offset_in_area + size);
                msix_table_gpa = bar_gpa + msix_table_offset;
            }

            let mut prot = 0;
            if bar_info.flags & VFIO_REGION_INFO_FLAG_READ != 0 {
                prot |= libc::PROT_READ;
            }
            if bar_info.flags & VFIO_REGION_INFO_FLAG_WRITE != 0 {
                prot |= libc::PROT_WRITE;
            }

            debug!(
                "BAR{bar_idx} emulated area: [{bar_gpa:#x}..{:#x}]",
                bar_gpa + bar_size
            );
            emulated_areas.push(VfioBarEmulatedArea {
                bar_idx,
                gpa: bar_gpa,
                size: bar_size,
            });

            let bar_areas_start = mmappable_areas.len();
            if host_page_size <= bar_info.size && can_mmap {
                if let Some(cap) = sparse_mmap_cap {
                    for area in cap.areas.iter() {
                        // Even though these are kernel provided values, do additional
                        // sanity checks.
                        if area
                            .offset
                            .checked_add(area.size)
                            .is_none_or(|end| bar_size < end)
                            || area.size == 0
                            || !is_host_page_aligned(area.offset)
                            || !is_host_page_aligned(area.size)
                        {
                            return Err(VfioError::SparseMmapAreaOutOfRange(
                                bar_idx,
                                area.offset,
                                area.size,
                                bar_size,
                            ));
                        }
                        // The kernel is expected to exclude the MSI-X table from the sparse
                        // mmap areas. If it did not, `mmap`ing the area would pass the table
                        // through to the guest while we also emulate it, which would let the
                        // guest program interrupts directly.
                        let gpa = bar_gpa + area.offset;
                        if contains_msix_table
                            && vfio_ranges_overlap(gpa, area.size, msix_table_gpa, msix_table_size)
                        {
                            return Err(VfioError::SparseMmapAreaOverlapsMsixTable(
                                bar_idx,
                                gpa,
                                area.size,
                                msix_table_gpa,
                                msix_table_size,
                            ));
                        }
                        mmappable_areas.push(VfioBarMappableArea {
                            gpa,
                            vfio_fd_offset: bar_info.offset + area.offset,
                            size: area.size,
                            prot,
                        });
                    }
                } else if has_msix_mappable || !contains_msix_table {
                    if contains_msix_table {
                        // If the table is within the region, then the page aligned MSIx table
                        // area must be within the BAR.
                        assert!(msix_table_offset + msix_table_size <= bar_size);
                    }
                    // There can only be one gap in the BAR,
                    // so the maximum number of mmappable areas is 2.
                    //
                    // The most advanced case will look like this:
                    //
                    // region start           region end
                    //      [ area ][ gap ][ last area ]
                    //     low                      high
                    //
                    if msix_table_offset != 0 {
                        mmappable_areas.push(VfioBarMappableArea {
                            gpa: bar_gpa,
                            vfio_fd_offset: bar_info.offset,
                            size: msix_table_offset,
                            prot,
                        });
                    }
                    let offset = msix_table_offset + msix_table_size;
                    let last_area_size = bar_size - offset;
                    if last_area_size != 0 {
                        mmappable_areas.push(VfioBarMappableArea {
                            gpa: bar_gpa + offset,
                            vfio_fd_offset: bar_info.offset + offset,
                            size: last_area_size,
                            prot,
                        });
                    }
                }
            }
            for area in mmappable_areas[bar_areas_start..].iter() {
                debug!(
                    "BAR{bar_idx} mmappable area: [{:#x}..{:#x}]",
                    area.gpa,
                    area.gpa + area.size
                );
            }
        }
        if bars.bars[bar_idx as usize].is_64bit() {
            bar_idx += 1;
        }
        bar_idx += 1;
    }
    Ok((mmappable_areas, emulated_areas))
}

/// Move emulated areas and mappings located in the BAR at `from` to the BAR at `to`. Parts of the
/// BAR are found by their current address, so calling this with swapped `from` and `to` after a
/// failure moves back only the parts which were already moved.
fn vfio_move_bar(
    emulated_areas: &mut [VfioBarEmulatedArea],
    bar_mappings: &mut [VfioBarMapping],
    from: u64,
    to: u64,
    size: u64,
    vm: &KvmVm,
) -> Result<(), VfioError> {
    for mapping in bar_mappings.iter_mut() {
        if from <= mapping.gpa && mapping.gpa < from + size {
            let new_gpa = mapping.gpa - from + to;
            vm.set_user_memory_region(kvm_userspace_memory_region {
                slot: mapping.kvm_slot,
                flags: mapping.kvm_flags,
                guest_phys_addr: new_gpa,
                memory_size: mapping.size,
                userspace_addr: mapping.hva,
            })
            .map_err(VfioError::SetUserMemoryRegion)?;
            mapping.gpa = new_gpa;
        }
    }
    for area in emulated_areas.iter_mut() {
        if from <= area.gpa && area.gpa < from + size {
            let new_gpa = area.gpa - from + to;
            vm.common
                .mmio_bus
                .move_range(area.gpa, new_gpa, area.size)
                .map_err(VfioError::MoveBusRange)?;
            area.gpa = new_gpa;
        }
    }
    Ok(())
}

/// Relocate the BAR if a new address was written to its registers
fn vfio_maybe_relocate_bar(
    bars: &mut VfioBars,
    bar_idx: u8,
    emulated_areas: &mut [VfioBarEmulatedArea],
    bar_mappings: &mut [VfioBarMapping],
    vm: &KvmVm,
) {
    let old_base = bars.vmm_bars.get_bar_addr(bar_idx);
    let new_base = bars.guest_bars.get_bar_addr(bar_idx);
    if new_base == old_base {
        return;
    }

    let size = bars.vmm_bars.get_bar_size(bar_idx);
    let is_64bit = bars.vmm_bars.bars[bar_idx as usize].is_64bit();
    let mut resource_allocator = vm.resource_allocator();

    let new_base_allocator = vfio_bar_allocator(&mut resource_allocator, new_base);
    let new_range = match new_base_allocator.allocate(size, size, AllocPolicy::ExactMatch(new_base))
    {
        Ok(range) => range,
        Err(err) => {
            error!("Cannot reserve relocated BAR{bar_idx} range at {new_base:#x}: {err:?}");
            return;
        }
    };

    if let Err(err) = vfio_move_bar(emulated_areas, bar_mappings, old_base, new_base, size, vm) {
        error!("Failed to relocate BAR{bar_idx} {old_base:#x} -> {new_base:#x}: {err}");
        if let Err(err) = vfio_move_bar(emulated_areas, bar_mappings, new_base, old_base, size, vm)
        {
            // Do not return the possibly "poisoned" address range to the allocator.
            error!("Failed to move BAR{bar_idx} back to {old_base:#x}: {err}");
        } else {
            new_base_allocator.free(&new_range).unwrap();
        }
        return;
    }

    // SAFETY: the old range was allocated for this BAR
    let old_range = RangeInclusive::new(old_base, old_base + size - 1).unwrap();
    let old_base_allocator = vfio_bar_allocator(&mut resource_allocator, old_base);
    old_base_allocator.free(&old_range).unwrap();

    let i = bar_idx as usize;
    bars.vmm_bars.bars[i].encoded_addr = bars.guest_bars.bars[i].encoded_addr;
    if is_64bit {
        bars.vmm_bars.bars[i + 1].encoded_addr = bars.guest_bars.bars[i + 1].encoded_addr;
    }
    debug!("Relocated BAR{bar_idx} {old_base:#x} -> {new_base:#x}");
}

/// Relocate all BARs which have a new address written to their registers
fn vfio_maybe_relocate_all_bars(device: &mut VfioDevice) {
    let mut bar_idx = 0;
    while bar_idx < NUM_BAR_REGS {
        let bar = device.bars.vmm_bars.bars[bar_idx as usize];
        if bar.used() {
            vfio_maybe_relocate_bar(
                &mut device.bars,
                bar_idx,
                &mut device.emulated_areas,
                &mut device.bar_mappings,
                &device.vm,
            );
        }
        if bar.is_64bit() {
            bar_idx += 1;
        }
        bar_idx += 1;
    }
}

/// Mmaps the area of the device BAR and creates a sets the KVM memory region for it, giving guest
/// direct access to that memory.
fn vfio_map_bar_mapping(
    device: &impl AsRawFd,
    vm: &KvmVm,
    area: &VfioBarMappableArea,
    slot: u32,
) -> Result<VfioBarMapping, VfioError> {
    // SAFETY: FFI call to mmap with valid fd and offset. The returned pointer is checked
    // against MAP_FAILED before use.
    let hva_ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            u64_to_usize(area.size),
            area.prot,
            libc::MAP_SHARED,
            device.as_raw_fd(),
            #[allow(clippy::cast_possible_wrap)]
            {
                area.vfio_fd_offset as libc::off_t
            },
        )
    };

    if hva_ptr == libc::MAP_FAILED {
        return Err(VfioError::Mmap(std::io::Error::last_os_error()));
    }

    let gpa = area.gpa;
    let size = area.size;
    let hva = hva_ptr as u64;

    let kvm_flags = if (area.prot & libc::PROT_WRITE) == 0 {
        KVM_MEM_READONLY
    } else {
        0
    };
    let kvm_memory_region = kvm_userspace_memory_region {
        slot,
        flags: kvm_flags,
        guest_phys_addr: gpa,
        memory_size: size,
        userspace_addr: hva,
    };
    if let Err(e) = vm.set_user_memory_region(kvm_memory_region) {
        // SAFETY: hva_ptr was returned by a successful mmap call above with the given size.
        let r = unsafe { libc::munmap(hva_ptr.cast(), u64_to_usize(size)) };
        if r < 0 {
            error!(
                "Error on unmapping host memory on VFIO device creation failure: {:?}. Continuing \
                 with other regions removal.",
                std::io::Error::last_os_error()
            );
        }
        return Err(VfioError::SetUserMemoryRegion(e));
    }

    // We don't establish DMA mappings for BARs yet since we don't support PTP yet. Device can
    // access their own memory without DMA.

    Ok(VfioBarMapping {
        kvm_slot: slot,
        kvm_flags,
        gpa,
        size,
        hva,
    })
}

/// Create new [`VfioBarMapping`]s from [`VfioBarMappableArea`]s
fn vfio_create_bar_mappings_from_areas(
    vm: &KvmVm,
    areas: &[VfioBarMappableArea],
    device: &impl AsRawFd,
    first_area_slot: u32,
) -> Result<Vec<VfioBarMapping>, VfioError> {
    let mut mappings = Vec::with_capacity(areas.len());
    for (i, area) in areas.iter().enumerate() {
        // `areas` length is bound by `u32`. See `vfio_calculate_bar_areas` comment.
        #[allow(clippy::cast_possible_truncation)]
        let i = i as u32;
        match vfio_map_bar_mapping(device, vm, area, first_area_slot + i) {
            Ok(mapping) => {
                debug!(
                    "BAR area{} kvm gpa: [{:#x} ..{:#x}]",
                    i,
                    mapping.gpa,
                    mapping.gpa + mapping.size
                );
                mappings.push(mapping);
            }
            Err(e) => {
                for mapping in mappings.iter() {
                    vfio_unmap_bar_mapping(vm, mapping);
                }
                return Err(e);
            }
        }
    }
    Ok(mappings)
}

/// Removes the KVM memory region and unmaps the corresponding virtual address space
fn vfio_unmap_bar_mapping(vm: &KvmVm, mapping: &VfioBarMapping) {
    let kvm_memory_region = kvm_userspace_memory_region {
        slot: mapping.kvm_slot,
        flags: 0,
        guest_phys_addr: mapping.gpa,
        memory_size: 0,
        userspace_addr: mapping.hva,
    };
    if let Err(ee) = vm.set_user_memory_region(kvm_memory_region) {
        error!(
            "Error on removing KVM region for BAR in a VFIO device: {ee:?}. Continuing with other \
             regions removal."
        );
    }

    // SAFETY: host_addr was obtained from a successful mmap call with the given size.
    let r = unsafe { libc::munmap(mapping.hva as *mut libc::c_void, u64_to_usize(mapping.size)) };
    if r < 0 {
        error!(
            "Error on unmapping host memory for BAR in a VFIO device: {:?}. Continuing with other \
             regions removal.",
            std::io::Error::last_os_error()
        );
    }
}

/// This will open a VFIO device, attach its group both to the KVM VFIO device and to the VFIO
/// container. It will setup MSIx irqs and BAR DMAs.
fn vfio_init_device(
    container: &Arc<VfioContainer>,
    vm: &Arc<KvmVm>,
    config: DevicePassthroughConfig,
    sbdf: PciSBDF,
    kept: Option<Arc<InternalVfioDevice>>,
) -> Result<VfioDevice, VfioError> {
    let sysfs_path = format!(
        "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.{:x}",
        config.sbdf.segment(),
        config.sbdf.bus(),
        config.sbdf.device(),
        config.sbdf.function()
    );
    let device = match kept {
        Some(device) => {
            debug!("Reusing the open device at path: {}", sysfs_path);
            device
        }
        None => {
            debug!("Opening device at path: {}", sysfs_path);
            Arc::new(InternalVfioDevice::new(
                Path::new(&sysfs_path),
                container.clone() as Arc<dyn vfio_ioctls::VfioOps>,
                false,
            )?)
        }
    };
    vfio_device_reset_command_reg(&device);
    device.reset();

    let Some(msix_irq_info) = device.get_irq_info(VFIO_PCI_MSIX_IRQ_INDEX) else {
        return Err(VfioError::NoMsixIrq);
    };
    if msix_irq_info.count == 0 {
        return Err(VfioError::NoMsixIrq);
    }

    let mut config_space = [0_u32; PCI_CONFIG_SPACE_REGS as usize];
    device.region_read(VFIO_PCI_CONFIG_REGION_INDEX, config_space.as_mut_bytes(), 0);
    let (msix_cap_and_register, masks) = vfio_get_pci_capabilities(&config_space);

    // Only devices with MSI-X cap and irqs are supported
    let Some((msix_cap, msix_register)) = msix_cap_and_register else {
        return Err(VfioError::NoMsixIrq);
    };

    // SAFETY: maximum msix table size is 1 << 11 = 2048 (it has 10 bits in the control register
    // and encoded as N - 1). This fits into u16 without issues.
    #[allow(clippy::cast_possible_truncation)]
    let msix_num = msix_irq_info.count as u16;
    let msix_vectors =
        KvmVm::create_msix_group(vm.clone(), msix_num).map_err(VfioError::MsixConfig)?;
    let msix_config = MsixConfig::new(Arc::new(msix_vectors), sbdf);

    // We set VFIO irqs here on device setup. There is no reason to add additional tracking
    // for driver MSIx configuration since those are handled by the MsixState.
    // If anything after this call fails, we don't need to do anything since the kernel will
    // clean up these irqs when `device` file will be closed.
    let fds: Vec<&EventFd> = msix_config
        .vectors
        .vectors
        .iter()
        .map(|v| &v.event_fd)
        .collect();
    device.enable_msix(fds)?;

    // There is no direct access to `regions` in `VfioDevice`, so need to work around this
    let bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] = std::array::from_fn(|i| {
        let bar_offset = PCI_CONFIG_BAR_OFFSET as usize / std::mem::size_of::<u32>() + i;
        let bar_value = config_space[bar_offset];
        #[allow(clippy::cast_possible_truncation)]
        VfioBarInfo {
            bar_value,
            flags: device.get_region_flags(i as u32),
            size: device.get_region_size(i as u32),
            offset: device.get_region_offset(i as u32),
            caps: device.get_region_caps(i as u32),
        }
    });

    let bars = VfioBars::new(vm.clone(), &bar_infos)?;

    let (areas, emulated_areas) = vfio_calculate_bar_areas(&bars.vmm_bars, &bar_infos, &msix_cap)?;
    if !emulated_areas
        .iter()
        .any(|area| area.bar_idx == msix_cap.table_bir())
    {
        return Err(VfioError::NoMsixIrq);
    }

    let Some(first_area_slot) = vm.next_kvm_slot(
        // SAFETY: areas.len() is bound to fit in u32
        #[allow(clippy::cast_possible_truncation)]
        {
            areas.len() as u32
        },
    ) else {
        return Err(VfioError::KvmSlot);
    };

    let bar_mappings =
        vfio_create_bar_mappings_from_areas(vm.as_ref(), &areas, &device, first_area_slot)?;

    let msix_state = VfioMsixState {
        register: msix_register,
        cap: msix_cap,
        config: msix_config,
    };

    let vfio_device = VfioDevice {
        config,
        sbdf,
        device,
        bars,
        bar_mappings,
        emulated_areas,
        msix_state,
        masks,
        vm: vm.clone(),
    };

    Ok(vfio_device)
}

/// Performs device teardown.
fn vfio_deinit_device(device: &VfioDevice) {
    // A VFIO device kept open after a detach is not disabled by the kernel, which closing it
    // would do (vfio_pci_core_disable clears bus mastering). The reset does not cover that:
    // vfio-ioctls skips it for a device without a reset method and ignores its failure. So
    // stop the device's DMA and its decoding here, whatever the reset does.
    vfio_device_reset_command_reg(&device.device);
    // The MSI-X vectors go with this device; a VFIO device kept open must not signal them.
    if let Err(err) = device.device.disable_msix() {
        error!("Error on disabling MSI-X of a VFIO device: {err:?}");
    }
    device.device.reset();

    for mapping in device.bar_mappings.iter() {
        vfio_unmap_bar_mapping(device.vm.as_ref(), mapping);
    }
}

/// Establish DMA mapping of the DRAM regions of the guest memory with the VFIO container.
/// Must be called when the first VFIO group is attached to the container. The kernel drops the
/// mappings when the last group is detached, including on errors.
pub fn vfio_dma_map_guest_memory(
    container: &VfioContainer,
    guest_memory: &GuestMemoryMmap,
) -> Result<(), VfioError> {
    for region in guest_memory.iter() {
        if region.region_type == GuestRegionType::Dram {
            let region = &region.inner;
            let hva = region.as_ptr();
            let iova = region.start_addr().0;
            let size = region.size();
            debug!(
                "DMA map guest memory: [{:#x}..{:#x}]",
                iova,
                iova + size as u64
            );
            let started = std::time::Instant::now();
            let threads = populate_threads(size);
            populate_for_dma(hva, size, threads)
                .map_err(|error| VfioError::PopulateGuestMemory(iova, iova + size as u64, error))?;
            let populated = started.elapsed();
            // SAFETY: all arguments are from the existing guest memory region
            // After this operation, virtual memory will have pinned physical pages backing it
            unsafe { container.vfio_dma_map(iova, size, hva) }?;
            info!(
                "DMA mapped guest memory [{:#x}..{:#x}]: populate_ms={:.1} threads={} \
                 pin_ms={:.1}",
                iova,
                iova + size as u64,
                populated.as_secs_f64() * 1000.0,
                threads,
                (started.elapsed() - populated).as_secs_f64() * 1000.0
            );
        }
    }
    Ok(())
}

/// Fault every page of a guest memory region in, for writing, before the DMA map pins it.
///
/// `VFIO_IOMMU_MAP_DMA` pins the region with a long-term `pin_user_pages_remote`, whose page
/// walk faults without `FAULT_FLAG_ALLOW_RETRY`. A page of memory registered with a
/// userfaultfd whose handler has not filled it yet then cannot wait for the handler: the fault
/// returns `VM_FAULT_SIGBUS` and the map fails with `EFAULT` ("Bad address"), which is how
/// every passthrough restore over the `Uffd` memory backend failed. `MADV_POPULATE_WRITE`
/// faults each page as a write from user space does, which waits for the handler, so the pin
/// then finds every page present and writable. For a `File` backend's private mapping it does
/// the copy-on-write the pin would do, and for anonymous memory the allocation, so it moves
/// that work earlier without adding any.
///
/// A kernel older than 5.14 has no `MADV_POPULATE_WRITE` and answers `EINVAL`; the pin then
/// faults the pages itself, as before, which works for every backend but `Uffd`.
fn populate_for_dma(hva: *mut u8, size: usize, threads: usize) -> Result<(), std::io::Error> {
    let chunks = populate_chunks(size, threads);
    if chunks.len() <= 1 {
        return populate_range(hva as usize, size);
    }
    let base = hva as usize;
    std::thread::scope(|scope| {
        let workers: Vec<_> = chunks
            .iter()
            .map(|&(offset, len)| {
                std::thread::Builder::new()
                    .name("fc_dma_populate".into())
                    .spawn_scoped(scope, move || populate_range(base + offset, len))
            })
            .collect();
        let mut result = Ok(());
        for worker in workers {
            let outcome = match worker {
                // A thread that cannot start leaves its chunk to the pin, which faults it.
                Err(error) => Err(error),
                Ok(handle) => handle
                    .join()
                    .unwrap_or_else(|_| Err(std::io::Error::other("a populate thread panicked"))),
            };
            if result.is_ok() {
                result = outcome;
            }
        }
        result
    })
}

/// Populate threads for a region of `size` bytes: one per 256 MiB, at most
/// [`MAX_POPULATE_THREADS`] and the host's parallelism. Faulting 4 KiB pages costs about
/// 0.65 s per GiB on one thread, and a hugetlbfs region served by a userfaultfd handler waits
/// one round trip per 2 MiB page, so splitting the region keeps several faults in flight.
fn populate_threads(size: usize) -> usize {
    let host = std::thread::available_parallelism().map_or(1, |n| n.get());
    let wanted = size.div_ceil(256 << 20);
    wanted.clamp(1, MAX_POPULATE_THREADS.min(host))
}

/// At most this many threads fault one region in.
const MAX_POPULATE_THREADS: usize = 8;

/// `(offset, len)` pieces of a `size`-byte region for `threads` threads, each a multiple of
/// 2 MiB (the largest page a guest region is mapped with) except the last.
fn populate_chunks(size: usize, threads: usize) -> Vec<(usize, usize)> {
    const ALIGN: usize = 2 << 20;
    let threads = threads.max(1);
    let per = size.div_ceil(threads).div_ceil(ALIGN) * ALIGN;
    let mut chunks = Vec::new();
    let mut offset = 0;
    while offset < size {
        let len = per.min(size - offset);
        chunks.push((offset, len));
        offset += len;
    }
    chunks
}

fn populate_range(addr: usize, size: usize) -> Result<(), std::io::Error> {
    // SAFETY: `addr..addr + size` is part of one guest memory region mapped by this process;
    // populating it changes no mapping, only which of its pages are resident.
    let ret = unsafe { libc::madvise(addr as *mut libc::c_void, size, libc::MADV_POPULATE_WRITE) };
    if ret == 0 {
        return Ok(());
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(libc::EINVAL) {
        warn!("MADV_POPULATE_WRITE is not supported; the DMA map faults guest memory itself");
        return Ok(());
    }
    Err(error)
}

/// Create a VfioContainer wrapper around both KVM VFIO device and VFIO container
pub fn vfio_create_kvm_vfio_device_and_vfio_container(
    vm: &KvmVm,
) -> Result<Arc<VfioContainer>, VfioError> {
    let mut vfio_dev = kvm_create_device {
        type_: kvm_device_type_KVM_DEV_TYPE_VFIO,
        fd: 0,
        flags: 0,
    };
    let kvm_device_fd = vm
        .fd()
        .create_device(&mut vfio_dev)
        .map_err(VfioError::KvmCreateVfioDevice)?;

    let device_fd = VfioDeviceFd::new_from_kvm(kvm_device_fd);
    let container = VfioContainer::new(Some(Arc::new(device_fd)))?;
    Ok(Arc::new(container))
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::sync::Mutex;

    use super::*;
    use crate::pci::configuration::BarPrefetchable;
    use crate::vstate::vm::tests::setup_vm;

    /// The populate's pieces cover the region exactly, in order, each a multiple of 2 MiB but
    /// the last, and never number more than the threads asked for.
    #[test]
    fn populate_chunks_cover_the_region() {
        const MIB: usize = 1 << 20;
        for (size, threads) in [
            (6144 * MIB, 8),
            (6 * MIB, 8),
            (MIB, 8),
            (8193 * MIB, 3),
            (4096, 1),
        ] {
            let chunks = populate_chunks(size, threads);
            assert!(chunks.len() <= threads, "{size} {threads}: {chunks:?}");
            let mut next = 0;
            for (i, &(offset, len)) in chunks.iter().enumerate() {
                assert_eq!(offset, next);
                assert!(len > 0);
                if i + 1 < chunks.len() {
                    assert_eq!(len % (2 * MIB), 0, "{size} {threads}: {chunks:?}");
                }
                next += len;
            }
            assert_eq!(next, size);
        }
        assert_eq!(populate_chunks(6144 * MIB, 8).len(), 8);
        assert_eq!(
            populate_threads(6144 * MIB).min(8),
            populate_threads(6144 * MIB)
        );
        assert_eq!(populate_threads(64 * MIB), 1);
    }

    /// Several populate threads over one userfaultfd region: every page is still served once
    /// and holds what the handler put there.
    #[test]
    fn a_parallel_populate_waits_for_a_userfaultfd_handler() {
        let page = host_page_size();
        // Four 2 MiB pieces.
        let size = 8 << 20;
        let pages = size / page;
        // SAFETY: a fresh private anonymous mapping, unmapped at the end of the test.
        let hva = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(hva, libc::MAP_FAILED);
        let uffd = userfaultfd::UffdBuilder::new()
            .close_on_exec(true)
            .non_blocking(false)
            .user_mode_only(false)
            .create()
            .expect("creating a userfaultfd (needs vm.unprivileged_userfaultfd=1)");
        uffd.register(hva, size).unwrap();
        let base = hva as usize;
        let handler = std::thread::spawn(move || {
            let mut served = 0;
            let mut source = vec![0u8; page];
            while served < pages {
                match uffd.read_event().unwrap() {
                    Some(userfaultfd::Event::Pagefault { addr, .. }) => {
                        let at = (addr as usize) & !(page - 1);
                        source.fill(u8::try_from((at - base) / page % 251 + 1).unwrap());
                        // SAFETY: `at` is a page of the registered region, `source` a page.
                        match unsafe { uffd.copy(source.as_ptr().cast(), at as *mut _, page, true) }
                        {
                            Ok(_) => served += 1,
                            // Another thread's fault on the same page was already served.
                            Err(userfaultfd::Error::CopyFailed(errno))
                                if errno as i32 == libc::EEXIST => {}
                            Err(error) => panic!("{error}"),
                        }
                    }
                    other => panic!("unexpected userfaultfd event {other:?}"),
                }
            }
            served
        });
        populate_for_dma(hva.cast(), size, 4).expect("populating userfaultfd memory");
        assert_eq!(handler.join().unwrap(), pages);
        // SAFETY: the region is mapped and every page is now resident.
        let bytes = unsafe { std::slice::from_raw_parts(hva.cast::<u8>(), size) };
        for (index, chunk) in bytes.chunks(page).enumerate() {
            let expected = u8::try_from(index % 251 + 1).unwrap();
            assert!(chunk.iter().all(|&b| b == expected), "page {index}");
        }
        // SAFETY: unmapping the mapping made above.
        unsafe { libc::munmap(hva, size) };
    }

    /// The DMA map's pin cannot wait for a userfaultfd handler, so memory a handler fills
    /// must be resident before it. `populate_for_dma` faults the region in the way user space
    /// does: every page is served by the handler and holds what the handler put there.
    #[test]
    fn populate_for_dma_waits_for_a_userfaultfd_handler() {
        const PAGES: usize = 64;
        let page = host_page_size();
        let size = PAGES * page;
        // SAFETY: a fresh private anonymous mapping, unmapped at the end of the test.
        let hva = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(hva, libc::MAP_FAILED);
        // Kernel-mode faults (the populate's) reach the handler only without
        // UFFD_USER_MODE_ONLY, as Firecracker creates its userfaultfd.
        let uffd = userfaultfd::UffdBuilder::new()
            .close_on_exec(true)
            .non_blocking(false)
            .user_mode_only(false)
            .create()
            .expect("creating a userfaultfd (needs vm.unprivileged_userfaultfd=1)");
        uffd.register(hva, size).unwrap();
        let base = hva as usize;
        let handler = std::thread::spawn(move || {
            let mut served = 0;
            let mut source = vec![0u8; page];
            while served < PAGES {
                match uffd.read_event().unwrap() {
                    Some(userfaultfd::Event::Pagefault { addr, .. }) => {
                        let at = (addr as usize) & !(page - 1);
                        source.fill(u8::try_from((at - base) / page + 1).unwrap());
                        // SAFETY: `at` is a page of the registered region, `source` a page.
                        unsafe {
                            uffd.copy(source.as_ptr().cast(), at as *mut _, page, true)
                                .unwrap();
                        }
                        served += 1;
                    }
                    other => panic!("unexpected userfaultfd event {other:?}"),
                }
            }
            served
        });
        populate_for_dma(hva.cast(), size, 1).expect("populating userfaultfd memory");
        assert_eq!(handler.join().unwrap(), PAGES);
        // SAFETY: the region is mapped and every page is now resident.
        let bytes = unsafe { std::slice::from_raw_parts(hva.cast::<u8>(), size) };
        for (index, chunk) in bytes.chunks(page).enumerate() {
            let expected = u8::try_from(index + 1).unwrap();
            assert!(chunk.iter().all(|&b| b == expected), "page {index}");
        }
        // SAFETY: unmapping the mapping made above.
        unsafe { libc::munmap(hva, size) };
    }

    /// The pin runs only after the region it pins has been populated.
    #[test]
    fn the_dma_map_populates_guest_memory_before_it_pins_it() {
        let code = include_str!("vfio.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap();
        let body = &code[code.find("pub fn vfio_dma_map_guest_memory(").unwrap()..];
        let body = &body[..body.find("\n}\n").unwrap()];
        let populate = body
            .find("populate_for_dma(")
            .expect("no populate before the map");
        let map = body.find("container.vfio_dma_map(").unwrap();
        assert!(populate < map);
    }

    fn dummy_raw_bar_info(bar_value: u32, size: u64) -> VfioBarInfo {
        VfioBarInfo {
            bar_value,
            flags: 0,
            size,
            offset: 0,
            caps: Vec::new(),
        }
    }

    fn dummy_mmappable_bar_info(value: u32, size: u64) -> VfioBarInfo {
        VfioBarInfo {
            flags: VFIO_REGION_INFO_FLAG_MMAP,
            ..dummy_raw_bar_info(value, size)
        }
    }

    fn dummy_non_mmappable_bar_info(size: u64) -> VfioBarInfo {
        VfioBarInfo {
            flags: VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE,
            ..dummy_raw_bar_info(0, size)
        }
    }

    fn dummy_bar_info(size: u64, caps: Vec<VfioRegionInfoCap>) -> VfioBarInfo {
        let flags = if size != 0 {
            VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE | VFIO_REGION_INFO_FLAG_MMAP
        } else {
            0
        };
        VfioBarInfo {
            flags,
            caps,
            ..dummy_raw_bar_info(0, size)
        }
    }

    fn dummy_bar_infos<const N: usize>(
        entries: [VfioBarInfo; N],
    ) -> [VfioBarInfo; NUM_BAR_REGS as usize] {
        let mut infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
            std::array::from_fn(|_| dummy_raw_bar_info(0, 0));
        for (i, info) in entries.into_iter().enumerate() {
            infos[i] = info;
        }
        infos
    }

    fn config_space_write_u8(config_space: &mut [u32; 1024], offset: u32, val: u8) {
        let reg = &mut config_space[(offset / 4) as usize];
        let shift = (offset % 4) * 8;
        *reg &= !(0xFF << shift);
        *reg |= (val as u32) << shift;
    }

    fn config_space_add_legacy_cap(
        config_space: &mut [u32; 1024],
        offset: u8,
        cap_id: u8,
        next: u8,
    ) {
        config_space_write_u8(config_space, offset as u32, cap_id);
        config_space_write_u8(config_space, offset as u32 + 1, next);
    }

    fn config_space_add_ext_cap(
        config_space: &mut [u32; 1024],
        offset: u16,
        cap_id: u16,
        next_offset: u16,
    ) -> u16 {
        let header = ((next_offset as u32) << 20) | (1 << 16) | (cap_id as u32);
        config_space[(offset / 4) as usize] = header;
        offset / 4
    }

    #[test]
    fn test_vfio_distribute_emulated_access_routes_by_bar_idx() {
        let msix_area = VfioBarEmulatedArea {
            bar_idx: 0,
            gpa: 0x1000,
            size: 0x1000,
        };
        let plain_area = VfioBarEmulatedArea {
            bar_idx: 2,
            gpa: 0x5000,
            size: 0x2000,
        };
        let areas = [msix_area, plain_area];
        let cap = MsixCap::new(0, 4, 0, 0, 0x800);

        // The BAR holding the table goes through the table/device split
        let result = vfio_distribute_emulated_access(&areas, &cap, 0x1000, 0x10, 4);
        assert!(matches!(result, HandleBarAccessResult::MsixTable(0x10)));

        // Any other emulated BAR is forwarded to the device as is
        let result = vfio_distribute_emulated_access(&areas, &cap, 0x5000, 0x40, 4);
        assert!(matches!(
            result,
            HandleBarAccessResult::Device {
                bar_idx: 2,
                offset: 0x40
            }
        ));
    }

    #[test]
    fn test_vfio_read_legacy_caps_none() {
        let config_space = [0u32; 1024];
        let (msix, has_pci_express_cap) = vfio_read_legacy_caps(&config_space);
        assert!(msix.is_none());
        assert!(!has_pci_express_cap);
    }

    #[test]
    fn test_vfio_read_legacy_caps_pci_express() {
        let mut config_space = [0u32; 1024];

        config_space_write_u8(&mut config_space, PCI_CONFIG_CAPABILITY_OFFSET, 0x40);
        config_space_add_legacy_cap(
            &mut config_space,
            0x40,
            PciCapabilityId::PciExpress as u8,
            0x00,
        );

        let (msix, has_pci_express_cap) = vfio_read_legacy_caps(&config_space);
        assert!(msix.is_none());
        assert!(has_pci_express_cap);
    }

    #[test]
    fn test_vfio_read_legacy_caps_msix() {
        let mut config_space = [0u32; 1024];

        config_space_write_u8(&mut config_space, PCI_CONFIG_CAPABILITY_OFFSET, 0x40);

        let msg_ctl: u16 = 0x6969;
        config_space[0x40 / 4] = (msg_ctl as u32) << 16;
        let table: u32 = 0x1111;
        config_space[0x40 / 4 + 1] = table;
        let pba: u32 = 0x2222;
        config_space[0x40 / 4 + 2] = pba;
        config_space_add_legacy_cap(&mut config_space, 0x40, PciCapabilityId::MsiX as u8, 0x00);

        let (msix, has_pci_express_cap) = vfio_read_legacy_caps(&config_space);
        assert!(!has_pci_express_cap);

        let (cap, register) = msix.unwrap();
        assert_eq!(register, 0x40 / 4);
        let MsixCap {
            msg_ctl: got_msg_ctl,
            table: got_table,
            pba: got_pba,
        } = cap;
        assert_eq!(got_msg_ctl, msg_ctl);
        assert_eq!(got_table, table);
        assert_eq!(got_pba, pba);
    }

    #[test]
    fn test_vfio_read_legacy_caps_iteration_limit() {
        let mut config_space = [0u32; 1024];

        config_space_write_u8(&mut config_space, PCI_CONFIG_CAPABILITY_OFFSET, 0x40);

        // the loop
        config_space_add_legacy_cap(&mut config_space, 0x40, 0x0, 0x40);

        let (msix, has_pci_express_cap) = vfio_read_legacy_caps(&config_space);
        assert!(msix.is_none());
        assert!(!has_pci_express_cap);
    }

    #[test]
    fn test_vfio_read_extended_caps_ari_masking() {
        let mut config_space = [0u32; 1024];

        let ari_id = PciExpressCapabilityId::AlternativeRoutingIdentificationInterpretation as u16;
        let reg = config_space_add_ext_cap(&mut config_space, 0x100, ari_id, 0);

        let masks = vfio_read_extended_caps(&config_space);
        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].register, reg);
        assert_eq!(masks[0].mask, 0xffff_0000);
        assert_eq!(masks[0].value, 0);
    }

    #[test]
    fn test_vfio_read_extended_caps_resizeable_bar_masking() {
        let mut config_space = [0u32; 1024];

        let rebar_id = PciExpressCapabilityId::ResizeableBar as u16;
        let reg = config_space_add_ext_cap(&mut config_space, 0x100, rebar_id, 0);

        // Control Register (0) is at the cap_offset + 8 = 0x108
        // bits 7:5 encode number of BARs; set to 3
        config_space[0x108 / 4] = 3 << 5;

        let masks = vfio_read_extended_caps(&config_space);

        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].register, reg);
        assert_eq!(masks[0].mask, 0xffff_0000);
        assert_eq!(masks[0].value, 0);
    }

    #[test]
    fn test_vfio_read_extended_caps_sriov_masking() {
        let mut config_space = [0u32; 1024];

        let sriov_id = PciExpressCapabilityId::SingleRootIoVirtualization as u16;
        let reg = config_space_add_ext_cap(&mut config_space, 0x100, sriov_id, 0);

        let masks = vfio_read_extended_caps(&config_space);

        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].register, reg);
        assert_eq!(masks[0].mask, 0xffff_0000);
        assert_eq!(masks[0].value, 0);
    }

    #[test]
    fn test_vfio_read_extended_caps_chained() {
        let mut config_space = [0u32; 1024];

        let ari_id = PciExpressCapabilityId::AlternativeRoutingIdentificationInterpretation as u16;
        let rebar_id = PciExpressCapabilityId::ResizeableBar as u16;
        let sriov_id = PciExpressCapabilityId::SingleRootIoVirtualization as u16;
        config_space_add_ext_cap(&mut config_space, 0x100, ari_id, 0x140);
        config_space_add_ext_cap(&mut config_space, 0x140, rebar_id, 0x240);
        config_space_add_ext_cap(&mut config_space, 0x240, sriov_id, 0);

        let masks = vfio_read_extended_caps(&config_space);

        assert_eq!(masks.len(), 3);
        assert_eq!(masks[0].register, 0x100 / 4);
        assert_eq!(masks[1].register, 0x140 / 4);
        assert_eq!(masks[2].register, 0x240 / 4);
    }

    #[test]
    fn test_vfio_read_extended_caps_iteration_limit() {
        let mut config_space = [0u32; 1024];

        // The loop setup
        config_space_add_ext_cap(&mut config_space, 0x100, 0x0, 0x100);

        let masks = vfio_read_extended_caps(&config_space);
        assert!(masks.is_empty());
    }

    #[test]
    fn test_vfio_get_pci_capabilities_requires_pci_express_cap() {
        let mut config_space = [0u32; 1024];

        // An extended capability is present, but there is no legacy PCI Express capability.
        let sriov_id = PciExpressCapabilityId::SingleRootIoVirtualization as u16;
        config_space_add_ext_cap(&mut config_space, 0x100, sriov_id, 0);

        // Extended capabilities must not be scanned without a PCI Express capability.
        let (msix, masks) = vfio_get_pci_capabilities(&config_space);
        assert!(msix.is_none());
        assert!(masks.is_empty());
    }

    #[test]
    fn test_vfio_get_pci_capabilities_msix_and_masks() {
        let mut config_space = [0u32; 1024];

        config_space_write_u8(&mut config_space, PCI_CONFIG_CAPABILITY_OFFSET, 0x40);
        config_space_add_legacy_cap(&mut config_space, 0x40, PciCapabilityId::MsiX as u8, 0x60);
        config_space_add_legacy_cap(
            &mut config_space,
            0x60,
            PciCapabilityId::PciExpress as u8,
            0x00,
        );

        let sriov_id = PciExpressCapabilityId::SingleRootIoVirtualization as u16;
        config_space_add_ext_cap(&mut config_space, 0x100, sriov_id, 0);

        let (msix, masks) = vfio_get_pci_capabilities(&config_space);
        assert!(msix.is_some());
        assert_eq!(masks.len(), 1);
    }

    #[test]
    fn test_vfio_allocate_memory_ranges_for_bars_valid_64bit_bars() {
        let mut bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
            std::array::from_fn(|_| dummy_raw_bar_info(0, 0));

        for i in (0..NUM_BAR_REGS).step_by(2) {
            bar_infos[i as usize] = dummy_raw_bar_info(
                PCI_CONFIG_MEMORY_BAR_64BIT | PCI_CONFIG_BAR_PREFETCHABLE,
                8 << 30,
            );
        }

        let mut resource_allocator = ResourceAllocator::new();
        let bars =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        for i in (0..NUM_BAR_REGS).step_by(2) {
            assert!(bars.bars[i as usize].used());
            assert!(bars.bars[i as usize].is_64bit());
            assert!(bars.bars[i as usize].is_prefetchable());
            assert_eq!(bars.get_bar_size_64(i), 8 << 30);
        }
    }

    #[test]
    fn test_vfio_allocate_memory_ranges_for_bars_64bit_non_prefetchable_bar() {
        // Guests only place non-prefetchable BARs into the 32bit MMIO window, so such 64bit BAR
        // becomes a 32bit one
        let bar_infos = dummy_bar_infos([dummy_raw_bar_info(PCI_CONFIG_MEMORY_BAR_64BIT, 0x10000)]);

        let mut resource_allocator = ResourceAllocator::new();
        let bars =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        assert!(!bars.bars[0].is_64bit());
        assert!(!bars.bars[0].is_prefetchable());
        assert!(!bars.bars[1].used());
        assert!(bars.get_bar_addr_32(0) < crate::arch::MEM_64BIT_DEVICES_START);
        assert_eq!(bars.get_bar_size_32(0), 0x10000);
        assert_eq!(
            resource_allocator.mmio64_memory,
            ResourceAllocator::new().mmio64_memory
        );
    }

    #[test]
    fn test_vfio_allocate_memory_ranges_for_bars_valid_32bit_bars() {
        let bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
            std::array::from_fn(|_| dummy_raw_bar_info(PCI_CONFIG_BAR_PREFETCHABLE, 64 << 20));

        let mut resource_allocator = ResourceAllocator::new();
        let bars =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        for i in 0..NUM_BAR_REGS {
            assert_eq!(bars.get_bar_size_32(i), 64 << 20);
            assert!(bars.bars[i as usize].used());
            assert!(!bars.bars[i as usize].is_64bit());
            assert!(bars.bars[i as usize].is_prefetchable());
        }

        // We just allocated 6 * 64MB = 384MB of 32bit mmio space. On both x86 and aarch64 the 32
        // bit space is ~750MB, so additional allocation must fail
        vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap_err();
    }

    #[test]
    fn test_vfio_allocate_memory_ranges_for_bars_invalid_32bit_bars() {
        // zero size
        {
            let bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
                std::array::from_fn(|_| dummy_raw_bar_info(0, 0));

            let mut resource_allocator = ResourceAllocator::new();
            let bars =
                vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
            for i in 0..NUM_BAR_REGS {
                assert!(!bars.bars[i as usize].used());
            }
        }

        // non power of 2 size
        {
            let bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
                std::array::from_fn(|_| dummy_raw_bar_info(0, 0x69));

            let mut resource_allocator = ResourceAllocator::new();
            let bars =
                vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
            for i in 0..NUM_BAR_REGS {
                assert!(!bars.bars[i as usize].used());
            }
        }
    }

    #[test]
    fn test_vfio_allocate_memory_ranges_for_bars_allocation_failure_on_32bit_bars() {
        // Try to allocate 6 * 256MB BARs which exceeds the 32bit MMIO region on both x86_64 and
        // aarch64. This causes the clean up code to give all the memory back to the allocator
        let bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
            std::array::from_fn(|_| dummy_raw_bar_info(0, 256 << 20));

        let mut resource_allocator = ResourceAllocator::new();
        vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap_err();
        assert_eq!(
            resource_allocator.mmio32_memory,
            ResourceAllocator::new().mmio32_memory
        );
    }

    #[test]
    fn test_vfio_allocate_memory_ranges_for_bars_allocation_failure_on_64bit_bars() {
        // Try to allocate 3 * 128GB 64bit BARs which exceeds the 64bit MMIO region (256GB) on
        // both x86_64 and aarch64. This causes the clean up code to give all the memory back to
        // the allocator.
        let mut bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
            std::array::from_fn(|_| dummy_raw_bar_info(0, 0));

        for i in (0..NUM_BAR_REGS).step_by(2) {
            bar_infos[i as usize] = dummy_raw_bar_info(
                PCI_CONFIG_MEMORY_BAR_64BIT | PCI_CONFIG_BAR_PREFETCHABLE,
                128 << 30,
            );
        }

        let mut resource_allocator = ResourceAllocator::new();
        vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap_err();
        assert_eq!(
            resource_allocator.mmio64_memory,
            ResourceAllocator::new().mmio64_memory
        );
    }

    #[test]
    fn test_vfio_allocate_memory_ranges_for_bars_sub_page_bars_not_expanded() {
        let host_page_size = usize_to_u64(host_page_size());
        let sub_page_size = host_page_size / 16;
        // BARs smaller than the host page are fully emulated, so even mmappable ones keep their
        // real size
        let bar_infos = dummy_bar_infos([
            dummy_mmappable_bar_info(0, sub_page_size),
            dummy_raw_bar_info(0, sub_page_size),
        ]);

        let mut resource_allocator = ResourceAllocator::new();
        let bars =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        for i in 0..2 {
            assert_eq!(bars.get_bar_size_32(i), sub_page_size);
        }

        vfio_deallocate_memory_ranges_for_bars(&mut resource_allocator, &bars);
        assert_eq!(
            resource_allocator.mmio32_memory,
            ResourceAllocator::new().mmio32_memory
        );
    }

    #[test]
    fn test_vfio_allocate_memory_ranges_for_bars_io_bar_skipped() {
        let bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
            std::array::from_fn(|_| dummy_raw_bar_info(PCI_CONFIG_IO_BAR, 1 << 29));

        let mut resource_allocator = ResourceAllocator::new();
        let bars =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        for i in 0..NUM_BAR_REGS {
            assert!(!bars.bars[i as usize].used());
        }
    }

    #[test]
    fn test_vfio_allocate_memory_ranges_for_bars_last_bar_64bit_skipped() {
        let mut bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
            std::array::from_fn(|_| dummy_raw_bar_info(0, 0));

        bar_infos[5] = dummy_raw_bar_info(PCI_CONFIG_MEMORY_BAR_64BIT, 8 << 30);

        let mut resource_allocator = ResourceAllocator::new();
        let bars =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        assert!(!bars.bars[5].used());
    }

    #[test]
    fn test_vfio_deallocate_memory_ranges_for_bars_32bit() {
        let bar_infos: [VfioBarInfo; NUM_BAR_REGS as usize] =
            std::array::from_fn(|_| dummy_raw_bar_info(0, 64 << 20));

        let mut resource_allocator = ResourceAllocator::new();
        let bars =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        let first_bar_addr = bars.get_bar_addr_32(0);

        vfio_deallocate_memory_ranges_for_bars(&mut resource_allocator, &bars);

        let bars2 =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        let first_bar_addr2 = bars2.get_bar_addr_32(0);
        assert_eq!(first_bar_addr, first_bar_addr2);
        for i in 0..NUM_BAR_REGS {
            assert!(bars2.bars[i as usize].used());
        }
    }

    #[test]
    fn test_vfio_deallocate_memory_ranges_for_bars_64bit() {
        let bar_infos = dummy_bar_infos([dummy_raw_bar_info(
            PCI_CONFIG_MEMORY_BAR_64BIT | PCI_CONFIG_BAR_PREFETCHABLE,
            0x10000,
        )]);

        let mut resource_allocator = ResourceAllocator::new();
        let bars =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        let first_bar_addr = bars.get_bar_addr_64(0);

        vfio_deallocate_memory_ranges_for_bars(&mut resource_allocator, &bars);

        let bars2 =
            vfio_allocate_memory_ranges_for_bars(&mut resource_allocator, &bar_infos).unwrap();
        let first_bar_addr2 = bars2.get_bar_addr_64(0);
        assert_eq!(first_bar_addr, first_bar_addr2);
        assert!(bars2.bars[0].used());
    }

    #[test]
    fn test_vfio_calculate_bar_areas_no_bars_or_bar_infos() {
        let bars = Bars::default();
        let bar_infos = dummy_bar_infos([]);
        let msix_cap = MsixCap::new(0, 0, 0, 0, 0);

        let (areas, emulated_areas) =
            vfio_calculate_bar_areas(&bars, &bar_infos, &msix_cap).unwrap();
        assert!(areas.is_empty());
        assert!(emulated_areas.is_empty());
    }

    #[test]
    fn test_vfio_calculate_bar_areas_fully_mmapped() {
        let page = usize_to_u64(host_page_size());
        let mut bars = Bars::default();
        bars.set_bar_64(0, page, page, BarPrefetchable::No);
        bars.set_bar_64(2, 2 * page, page, BarPrefetchable::No);
        let bar_infos = dummy_bar_infos([
            // BAR 0
            dummy_bar_info(page, vec![]),
            dummy_bar_info(0x0, vec![]),
            // BAR 2
            dummy_bar_info(page, vec![VfioRegionInfoCap::MsixMappable]),
        ]);
        // Set BIR to an unused BAR
        let msix_cap = MsixCap::new(3, 0, 0, 3, 0);

        let (areas, emulated_areas) =
            vfio_calculate_bar_areas(&bars, &bar_infos, &msix_cap).unwrap();

        assert_eq!(areas.len(), 2);
        assert_eq!(areas[0].gpa, page);
        assert_eq!(areas[0].size, page);
        assert_eq!(areas[0].vfio_fd_offset, 0);
        assert_eq!(areas[1].gpa, 2 * page);
        assert_eq!(areas[1].size, page);
        assert_eq!(areas[1].vfio_fd_offset, 0);

        // BARs are still fully emulated, but all accesses go to mmapped areas
        assert_eq!(emulated_areas.len(), 2);
        assert_eq!(emulated_areas[0].bar_idx, 0);
        assert_eq!(emulated_areas[0].gpa, page);
        assert_eq!(emulated_areas[0].size, page);
        assert_eq!(emulated_areas[1].bar_idx, 2);
        assert_eq!(emulated_areas[1].gpa, 2 * page);
        assert_eq!(emulated_areas[1].size, page);
    }

    #[test]
    fn test_vfio_calculate_bar_areas_sub_page_bar_fully_emulated() {
        let host_page_size = usize_to_u64(host_page_size());
        let mut vmm_bars = Bars::default();
        vmm_bars.set_bar_64(0, host_page_size, host_page_size / 16, BarPrefetchable::No);
        let bar_infos = dummy_bar_infos([dummy_bar_info(host_page_size / 16, vec![])]);
        // Set BIR to an unused BAR
        let msix_cap = MsixCap::new(3, 0, 0, 3, 0);

        let (areas, emulated_areas) =
            vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

        // The kernel can mmap the BAR, but it is smaller than the host page, so it is not mapped
        assert!(areas.is_empty());
        assert_eq!(emulated_areas.len(), 1);
        assert_eq!(emulated_areas[0].gpa, host_page_size);
        assert_eq!(emulated_areas[0].size, host_page_size / 16);
    }

    #[test]
    fn test_vfio_calculate_bar_areas_sub_page_msix_bar_fully_emulated() {
        let host_page_size = usize_to_u64(host_page_size());
        let mut vmm_bars = Bars::default();
        vmm_bars.set_bar_64(0, host_page_size, host_page_size / 2, BarPrefetchable::No);
        let bar_infos = dummy_bar_infos([dummy_bar_info(host_page_size / 2, vec![])]);
        // MSIx table lives in this very BAR
        let msix_cap = MsixCap::new(0, 4, 0, 0, 0x400);

        let (areas, emulated_areas) =
            vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

        // The page aligned table area is bigger than the BAR, so only the BAR itself is emulated
        assert!(areas.is_empty());
        assert_eq!(emulated_areas.len(), 1);
        assert_eq!(emulated_areas[0].gpa, host_page_size);
        assert_eq!(emulated_areas[0].size, host_page_size / 2);
    }

    #[test]
    fn test_vfio_calculate_bar_areas_non_mmappable_bar_fully_emulated() {
        let mut vmm_bars = Bars::default();
        vmm_bars.set_bar_32(0, 0x1000, 0x2000, BarPrefetchable::No);
        let bar_infos = dummy_bar_infos([dummy_non_mmappable_bar_info(0x2000)]);
        // Set BIR to an unused BAR
        let msix_cap = MsixCap::new(3, 0, 0, 3, 0);

        let (areas, emulated_areas) =
            vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

        // Nothing is mapped, the whole BAR is emulated
        assert!(areas.is_empty());
        assert_eq!(emulated_areas.len(), 1);
        assert_eq!(emulated_areas[0].bar_idx, 0);
        assert_eq!(emulated_areas[0].gpa, 0x1000);
        assert_eq!(emulated_areas[0].size, 0x2000);
    }

    #[test]
    fn test_vfio_calculate_bar_areas_non_mmappable_msix_bar_is_single_area() {
        let mut vmm_bars = Bars::default();
        vmm_bars.set_bar_32(0, 0x1000, 0x2000, BarPrefetchable::No);
        let bar_infos = dummy_bar_infos([dummy_non_mmappable_bar_info(0x2000)]);
        // MSIx table lives in this very BAR
        let msix_cap = MsixCap::new(0, 4, 0x100, 0, 0x800);

        let (areas, emulated_areas) =
            vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

        // Exactly one area covering the whole BAR. Two overlapping areas (the page aligned table
        // plus the whole BAR) would be rejected by the mmio bus.
        assert!(areas.is_empty());
        assert_eq!(emulated_areas.len(), 1);
        assert_eq!(emulated_areas[0].gpa, 0x1000);
        assert_eq!(emulated_areas[0].size, 0x2000);
    }

    #[test]
    fn test_vfio_calculate_bar_areas_msix_bar_not_msix_mappable_fully_emulated() {
        let mut vmm_bars = Bars::default();
        vmm_bars.set_bar_64(0, 0x1000, 0x4000, BarPrefetchable::No);
        // Mmappable, but without MSIX_MAPPABLE and sparse mmap caps
        let bar_infos = dummy_bar_infos([dummy_bar_info(0x4000, vec![])]);
        let msix_cap = MsixCap::new(0, 4, 0x1000, 0, 0x2000);

        let (areas, emulated_areas) =
            vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

        // Table page cannot be mmapped, so nothing is mapped and the whole BAR is emulated
        assert!(areas.is_empty());
        assert_eq!(emulated_areas.len(), 1);
        assert_eq!(emulated_areas[0].gpa, 0x1000);
        assert_eq!(emulated_areas[0].size, 0x4000);
    }

    #[test]
    fn test_vfio_calculate_bar_areas_msix_table_and_multiple_bars() {
        let page = usize_to_u64(host_page_size());
        // BARs are just one page long, so the MSIx table page takes the whole table BAR
        {
            let mut vmm_bars = Bars::default();
            vmm_bars.set_bar_64(0, page, page, BarPrefetchable::No);
            vmm_bars.set_bar_64(2, 2 * page, page, BarPrefetchable::No);

            let bar_infos = dummy_bar_infos([
                // BAR 0
                dummy_bar_info(page, vec![VfioRegionInfoCap::MsixMappable]),
                dummy_bar_info(0, vec![]),
                // BAR 2
                dummy_bar_info(page, vec![VfioRegionInfoCap::MsixMappable]),
            ]);

            let msix_cap = MsixCap::new(0, 32, 0, 2, 0);

            let (areas, emulated_areas) =
                vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

            assert_eq!(areas.len(), 1);
            assert_eq!(areas[0].gpa, 2 * page);
            assert_eq!(areas[0].size, page);
            assert_eq!(areas[0].vfio_fd_offset, 0);

            assert_eq!(emulated_areas.len(), 2);
            assert_eq!(emulated_areas[0].bar_idx, 0);
            assert_eq!(emulated_areas[0].gpa, page);
            assert_eq!(emulated_areas[0].size, page);
            assert_eq!(emulated_areas[1].bar_idx, 2);
            assert_eq!(emulated_areas[1].gpa, 2 * page);
            assert_eq!(emulated_areas[1].size, page);
        }

        // BARs are multiple pages, so the MSIx table page leaves some space
        {
            let mut vmm_bars = Bars::default();
            vmm_bars.set_bar_64(0, page, 2 * page, BarPrefetchable::No);
            vmm_bars.set_bar_64(2, 3 * page, 2 * page, BarPrefetchable::No);

            let bar_infos = dummy_bar_infos([
                // BAR 0
                dummy_bar_info(2 * page, vec![VfioRegionInfoCap::MsixMappable]),
                dummy_bar_info(0, vec![]),
                // BAR 2
                dummy_bar_info(2 * page, vec![VfioRegionInfoCap::MsixMappable]),
            ]);

            let msix_cap = MsixCap::new(0, 32, 0, 2, 0);

            let (areas, emulated_areas) =
                vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

            assert_eq!(areas.len(), 2);
            assert_eq!(areas[0].gpa, 2 * page);
            assert_eq!(areas[0].size, page);
            assert_eq!(areas[0].vfio_fd_offset, page);
            assert_eq!(areas[1].gpa, 3 * page);
            assert_eq!(areas[1].size, 2 * page);
            assert_eq!(areas[1].vfio_fd_offset, 0);

            assert_eq!(emulated_areas.len(), 2);
            assert_eq!(emulated_areas[0].bar_idx, 0);
            assert_eq!(emulated_areas[0].gpa, page);
            assert_eq!(emulated_areas[0].size, 2 * page);
            assert_eq!(emulated_areas[1].bar_idx, 2);
            assert_eq!(emulated_areas[1].gpa, 3 * page);
            assert_eq!(emulated_areas[1].size, 2 * page);
        }
    }

    #[test]
    fn test_vfio_calculate_bar_areas_sparse_mmap() {
        let page = usize_to_u64(host_page_size());
        // All good sparse areas
        {
            let mut vmm_bars = Bars::default();
            vmm_bars.set_bar_64(0, page, 4 * page, BarPrefetchable::No);

            let sparse_areas = vec![
                VfioRegionSparseMmapArea {
                    offset: 0,
                    size: page,
                },
                VfioRegionSparseMmapArea {
                    offset: 2 * page,
                    size: page,
                },
            ];
            let bar_infos = dummy_bar_infos([dummy_bar_info(
                4 * page,
                vec![VfioRegionInfoCap::SparseMmap(VfioRegionInfoCapSparseMmap {
                    areas: sparse_areas,
                })],
            )]);
            // Set BIR to an unused BAR
            let msix_cap = MsixCap::new(3, 0, 0, 3, 0);

            let (areas, emulated_areas) =
                vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

            assert_eq!(areas.len(), 2);
            assert_eq!(areas[0].gpa, page);
            assert_eq!(areas[0].vfio_fd_offset, 0);
            assert_eq!(areas[0].size, page);
            assert_eq!(areas[1].gpa, 3 * page);
            assert_eq!(areas[1].vfio_fd_offset, 2 * page);
            assert_eq!(areas[1].size, page);

            // The whole BAR is emulated to cover gaps between sparse areas
            assert_eq!(emulated_areas.len(), 1);
            assert_eq!(emulated_areas[0].bar_idx, 0);
            assert_eq!(emulated_areas[0].gpa, page);
            assert_eq!(emulated_areas[0].size, 4 * page);
        }

        // Overflow
        {
            let mut vmm_bars = Bars::default();
            vmm_bars.set_bar_64(0, page, 4 * page, BarPrefetchable::No);

            let sparse_areas = vec![
                VfioRegionSparseMmapArea {
                    offset: 0,
                    size: page,
                },
                VfioRegionSparseMmapArea {
                    offset: 2 * page,
                    // This one is outside the region
                    size: 3 * page,
                },
            ];
            let bar_infos = dummy_bar_infos([dummy_bar_info(
                4 * page,
                vec![VfioRegionInfoCap::SparseMmap(VfioRegionInfoCapSparseMmap {
                    areas: sparse_areas,
                })],
            )]);
            // Set BIR to an unused BAR
            let msix_cap = MsixCap::new(3, 0, 0, 3, 0);

            vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap_err();
        }

        // Unaligned
        {
            let mut vmm_bars = Bars::default();
            vmm_bars.set_bar_64(0, page, 4 * page, BarPrefetchable::No);

            let sparse_areas = vec![
                VfioRegionSparseMmapArea {
                    offset: 0,
                    size: page,
                },
                VfioRegionSparseMmapArea {
                    offset: 2 * page,
                    // Unaligned
                    size: page + 1,
                },
            ];
            let bar_infos = dummy_bar_infos([dummy_bar_info(
                4 * page,
                vec![VfioRegionInfoCap::SparseMmap(VfioRegionInfoCapSparseMmap {
                    areas: sparse_areas,
                })],
            )]);
            // Set BIR to an unused BAR
            let msix_cap = MsixCap::new(3, 0, 0, 3, 0);

            vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap_err();
        }
    }

    #[test]
    fn test_vfio_ranges_overlap() {
        // Same range
        assert!(vfio_ranges_overlap(0x1000, 0x1000, 0x1000, 0x1000));
        // Partial overlap in both directions
        assert!(vfio_ranges_overlap(0x1000, 0x2000, 0x2000, 0x2000));
        assert!(vfio_ranges_overlap(0x2000, 0x2000, 0x1000, 0x2000));
        // Fully contained in both directions
        assert!(vfio_ranges_overlap(0x1000, 0x4000, 0x2000, 0x1000));
        assert!(vfio_ranges_overlap(0x2000, 0x1000, 0x1000, 0x4000));
        // Adjacent ranges do not overlap
        assert!(!vfio_ranges_overlap(0x1000, 0x1000, 0x2000, 0x1000));
        assert!(!vfio_ranges_overlap(0x2000, 0x1000, 0x1000, 0x1000));
        // Disjoint ranges do not overlap
        assert!(!vfio_ranges_overlap(0x1000, 0x1000, 0x3000, 0x1000));
        // Empty ranges do not overlap anything, even when inside the other range
        assert!(!vfio_ranges_overlap(0x1000, 0x1000, 0x1800, 0));
        assert!(!vfio_ranges_overlap(0x1800, 0, 0x1000, 0x1000));
    }

    #[test]
    fn test_vfio_calculate_bar_areas_sparse_mmap_overlaps_msix() {
        let page = usize_to_u64(host_page_size());
        // Sparse area exactly covers the MSI-X table page
        {
            let mut vmm_bars = Bars::default();
            vmm_bars.set_bar_64(0, page, 4 * page, BarPrefetchable::No);

            // Table in BAR0 at offset 0 -> table page [0, page) -> gpa [page, 2 * page)
            // PBA is in BAR1, which is never visited.
            let msix_cap = MsixCap::new(0, 32, 0, 1, 0);

            let sparse_areas = vec![VfioRegionSparseMmapArea {
                offset: 0,
                size: page,
            }];
            let bar_infos = dummy_bar_infos([dummy_bar_info(
                4 * page,
                vec![VfioRegionInfoCap::SparseMmap(VfioRegionInfoCapSparseMmap {
                    areas: sparse_areas,
                })],
            )]);

            let err = vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap_err();
            assert!(
                matches!(
                    err,
                    VfioError::SparseMmapAreaOverlapsMsixTable(0, a, b, c, d)
                        if [a, b, c, d] == [page; 4]
                ),
                "{err:?}"
            );
        }

        // Sparse areas correctly exclude the MSI-X table page
        {
            let mut vmm_bars = Bars::default();
            vmm_bars.set_bar_64(0, page, 4 * page, BarPrefetchable::No);

            // Table at offset page -> table page [page, 2 * page) -> gpa [2 * page, 3 * page)
            let msix_cap = MsixCap::new(
                0,
                32,
                u32::try_from(page).unwrap(),
                0,
                u32::try_from(2 * page).unwrap(),
            );

            let sparse_areas = vec![
                VfioRegionSparseMmapArea {
                    offset: 0,
                    size: page,
                },
                VfioRegionSparseMmapArea {
                    offset: 3 * page,
                    size: page,
                },
            ];
            let bar_infos = dummy_bar_infos([dummy_bar_info(
                4 * page,
                vec![VfioRegionInfoCap::SparseMmap(VfioRegionInfoCapSparseMmap {
                    areas: sparse_areas,
                })],
            )]);

            let (areas, emulated_areas) =
                vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

            assert_eq!(areas.len(), 2);
            assert_eq!(areas[0].gpa, page);
            assert_eq!(areas[0].vfio_fd_offset, 0);
            assert_eq!(areas[0].size, page);
            assert_eq!(areas[1].gpa, 4 * page);
            assert_eq!(areas[1].vfio_fd_offset, 3 * page);
            assert_eq!(areas[1].size, page);

            // The whole BAR is emulated, including the MSI-X table
            assert_eq!(emulated_areas.len(), 1);
            assert_eq!(emulated_areas[0].bar_idx, 0);
            assert_eq!(emulated_areas[0].gpa, page);
            assert_eq!(emulated_areas[0].size, 4 * page);
        }
    }

    #[test]
    fn test_vfio_calculate_bar_areas_sparse_mmap_msix_access_routing() {
        let page = usize_to_u64(host_page_size());
        let mut vmm_bars = Bars::default();
        vmm_bars.set_bar_64(0, page, 4 * page, BarPrefetchable::No);
        // Table in the first page, one page gap after it
        let msix_cap = MsixCap::new(0, 4, 0x100, 0, 0x800);
        let sparse_areas = vec![VfioRegionSparseMmapArea {
            offset: 2 * page,
            size: 2 * page,
        }];
        let bar_infos = dummy_bar_infos([dummy_bar_info(
            4 * page,
            vec![VfioRegionInfoCap::SparseMmap(VfioRegionInfoCapSparseMmap {
                areas: sparse_areas,
            })],
        )]);

        let (_, emulated_areas) =
            vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap();

        // Table access goes to the emulated MSI-X table
        let result = vfio_distribute_emulated_access(&emulated_areas, &msix_cap, page, 0x110, 4);
        assert!(matches!(result, HandleBarAccessResult::MsixTable(0x10)));
        // Access to the table page outside of the table goes to the device
        let result = vfio_distribute_emulated_access(&emulated_areas, &msix_cap, page, 0x800, 4);
        assert!(matches!(
            result,
            HandleBarAccessResult::Device {
                bar_idx: 0,
                offset: 0x800
            }
        ));
        // Access to the gap between table page and sparse area goes to the device
        let result =
            vfio_distribute_emulated_access(&emulated_areas, &msix_cap, page, page + 0x40, 4);
        assert!(matches!(
            result,
            HandleBarAccessResult::Device {
                bar_idx: 0,
                offset
            } if offset == page + 0x40
        ));
    }

    #[test]
    fn test_vfio_calculate_bar_areas_msix_table_past_region_end() {
        let mut vmm_bars = Bars::default();
        vmm_bars.set_bar_64(0, 0x1000, 0x1000, BarPrefetchable::No);

        let bar_infos = dummy_bar_infos([dummy_bar_info(
            0x1000,
            vec![VfioRegionInfoCap::MsixMappable],
        )]);

        // end of the table at offset 0xff8 with size of 16 will land outside 0x1000 region
        let msix_cap = MsixCap::new(0, 1, 0xff8, 0, 0);

        let err = vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap_err();
        assert!(matches!(
            err,
            VfioError::MsixTableOutOfRange(0, 0xff8, 16, 0x1000)
        ));

        // Same for the fully emulated BAR
        let bar_infos = dummy_bar_infos([dummy_non_mmappable_bar_info(0x1000)]);
        let err = vfio_calculate_bar_areas(&vmm_bars, &bar_infos, &msix_cap).unwrap_err();
        assert!(matches!(
            err,
            VfioError::MsixTableOutOfRange(0, 0xff8, 16, 0x1000)
        ));
    }

    const BAR_GPA: u64 = 0x1000;

    fn emulated_area_table_bar() -> VfioBarEmulatedArea {
        VfioBarEmulatedArea {
            bar_idx: 0,
            gpa: BAR_GPA,
            size: 0x1000,
        }
    }

    #[test]
    fn test_distribute_msix_access_table_inside_table_range() {
        let area = emulated_area_table_bar();
        let cap = MsixCap::new(0, 4, 0, 0, 0x800);
        let result = vfio_distribute_msix_access(&area, &cap, BAR_GPA, 0x10, 4);
        assert!(matches!(result, HandleBarAccessResult::MsixTable(0x10)));
    }

    #[test]
    fn test_distribute_msix_access_table_outside_table_range_forwards_to_device() {
        let area = emulated_area_table_bar();
        let cap = MsixCap::new(0, 4, 0, 0, 0x800);
        let result = vfio_distribute_msix_access(&area, &cap, BAR_GPA, 0x100, 4);
        assert!(matches!(
            result,
            HandleBarAccessResult::Device {
                bar_idx: 0,
                offset: 0x100
            }
        ));
    }

    #[test]
    fn test_distribute_msix_access_partial_overlap_table_start() {
        let area = emulated_area_table_bar();
        let cap = MsixCap::new(0, 4, 0x100, 0, 0x800);
        let result = vfio_distribute_msix_access(&area, &cap, BAR_GPA, 0xfe, 4);
        assert!(matches!(result, HandleBarAccessResult::PartialOverlap));
    }

    #[test]
    fn test_distribute_msix_access_partial_overlap_table_end() {
        let area = emulated_area_table_bar();
        let cap = MsixCap::new(0, 4, 0, 0, 0x800);
        let result = vfio_distribute_msix_access(&area, &cap, BAR_GPA, 0x3e, 4);
        assert!(matches!(result, HandleBarAccessResult::PartialOverlap));
    }

    #[test]
    #[should_panic]
    fn test_distribute_msix_access_unrelated_base_panics() {
        let area = emulated_area_table_bar();
        let cap = MsixCap::new(0, 4, 0, 0, 0x800);
        let _ = vfio_distribute_msix_access(&area, &cap, BAR_GPA + 0x1000, 0, 4);
    }

    struct DummyBusDevice;
    impl BusDevice for DummyBusDevice {}

    struct RelocationSetup {
        vm: Arc<KvmVm>,
        bars: VfioBars,
        emulated_areas: VfioBarEmulatedAreas,
        bar_mappings: Vec<VfioBarMapping>,
        _bus_device: Arc<Mutex<DummyBusDevice>>,
    }

    /// Set up BARs the same way `vfio_init_device` does, but with mappings backed by `/dev/zero`:
    /// - BAR0: 64bit BAR of 4 pages with the MSIx table in the second page: [ mapping ][ emulated
    ///   area ][       mapping        ]
    /// - BAR2: 32bit BAR which is fully emulated
    /// - BAR3: 32bit mmappable BAR smaller than host page which is fully emulated
    fn relocation_setup() -> RelocationSetup {
        let page = usize_to_u64(host_page_size());
        let vm = Arc::new(setup_vm());
        let bar_infos = dummy_bar_infos([
            VfioBarInfo {
                bar_value: PCI_CONFIG_MEMORY_BAR_64BIT | PCI_CONFIG_BAR_PREFETCHABLE,
                ..dummy_bar_info(4 * page, vec![VfioRegionInfoCap::MsixMappable])
            },
            dummy_raw_bar_info(0, 0),
            dummy_non_mmappable_bar_info(page),
            dummy_bar_info(page / 16, vec![]),
        ]);
        let msix_cap = MsixCap::new(0, 1, u32::try_from(page).unwrap(), 0, 0);
        let bars = VfioBars::new(vm.clone(), &bar_infos).unwrap();
        let (areas, emulated_areas) =
            vfio_calculate_bar_areas(&bars.vmm_bars, &bar_infos, &msix_cap).unwrap();
        let zero = OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/zero")
            .unwrap();
        let slot = vm
            .next_kvm_slot(u32::try_from(areas.len()).unwrap())
            .unwrap();
        let bar_mappings = vfio_create_bar_mappings_from_areas(&vm, &areas, &zero, slot).unwrap();
        let bus_device = Arc::new(Mutex::new(DummyBusDevice));
        for area in emulated_areas.iter() {
            vm.common
                .mmio_bus
                .insert(bus_device.clone(), area.gpa, area.size)
                .unwrap();
        }
        RelocationSetup {
            vm,
            bars,
            emulated_areas,
            bar_mappings,
            _bus_device: bus_device,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn relocate(s: &mut RelocationSetup, bar_idx: u8, base: u64) {
        s.bars
            .guest_bars
            .write(bar_idx, 0, &(base as u32).to_le_bytes());
        if s.bars.guest_bars.bars[bar_idx as usize].is_64bit() {
            s.bars
                .guest_bars
                .write(bar_idx + 1, 0, &((base >> 32) as u32).to_le_bytes());
        }
        vfio_maybe_relocate_bar(
            &mut s.bars,
            bar_idx,
            &mut s.emulated_areas,
            &mut s.bar_mappings,
            &s.vm,
        );
    }

    fn bus_mapped(s: &RelocationSetup, gpa: u64) -> bool {
        s.vm.common.mmio_bus.read(gpa, &mut [0u8; 4]).is_ok()
    }

    /// KVM refuses to add a memory slot overlapping an existing one, which makes the mappings
    /// observable.
    fn kvm_mapped(s: &RelocationSetup, gpa: u64) -> bool {
        let region = kvm_userspace_memory_region {
            slot: s.vm.next_kvm_slot(1).unwrap(),
            flags: 0,
            guest_phys_addr: gpa,
            memory_size: usize_to_u64(host_page_size()),
            userspace_addr: s.bar_mappings[0].hva,
        };
        let result = s.vm.set_user_memory_region(region);
        if result.is_ok() {
            s.vm.set_user_memory_region(kvm_userspace_memory_region {
                memory_size: 0,
                ..region
            })
            .unwrap();
        }
        matches!(result, Err(VmError::SetUserMemoryRegion(err)) if err.errno() == libc::EEXIST)
    }

    /// Assert that the BAR and its `mappings` number of mappings are at `base` in both records and
    /// KVM/mmio bus, and that nothing is left at `other`.
    fn assert_bar_at(s: &RelocationSetup, bar_idx: u8, base: u64, other: u64, mappings: usize) {
        assert_eq!(s.bars.vmm_bars.get_bar_addr(bar_idx), base);
        let size = s.bars.vmm_bars.get_bar_size(bar_idx);
        for area in s.emulated_areas.iter().filter(|a| a.bar_idx == bar_idx) {
            assert!(base <= area.gpa && area.gpa < base + size);
            assert!(bus_mapped(s, area.gpa));
            assert!(!bus_mapped(s, area.gpa - base + other));
        }
        let bar_mappings: Vec<_> = s
            .bar_mappings
            .iter()
            .filter(|m| base <= m.gpa && m.gpa < base + size)
            .collect();
        assert_eq!(bar_mappings.len(), mappings);
        for mapping in bar_mappings {
            assert!(kvm_mapped(s, mapping.gpa));
            assert!(!kvm_mapped(s, mapping.gpa - base + other));
        }
    }

    /// Dropping BARs must give back exactly the ranges they hold, leaving the allocator empty.
    fn assert_bars_dropped_cleanly(s: RelocationSetup) {
        drop(s.bars);
        let resource_allocator = s.vm.resource_allocator();
        let empty = ResourceAllocator::new();
        assert_eq!(resource_allocator.mmio32_memory, empty.mmio32_memory);
        assert_eq!(resource_allocator.mmio64_memory, empty.mmio64_memory);
    }

    #[test]
    fn test_vfio_maybe_relocate_bar() {
        let page = usize_to_u64(host_page_size());
        let mut s = relocation_setup();
        for (bar_idx, mappings) in [(0, 2), (2, 0), (3, 0)] {
            let old_base = s.bars.vmm_bars.get_bar_addr(bar_idx);
            // Unchanged BAR is not relocated
            relocate(&mut s, bar_idx, old_base);
            assert_bar_at(&s, bar_idx, old_base, old_base + 16 * page, mappings);

            relocate(&mut s, bar_idx, old_base + 16 * page);
            assert_bar_at(&s, bar_idx, old_base + 16 * page, old_base, mappings);
        }

        // BAR smaller than the host page can be placed at address which is not host page aligned
        let old_base = s.bars.vmm_bars.get_bar_addr(3);
        relocate(&mut s, 3, old_base + page / 16);
        assert_bar_at(&s, 3, old_base + page / 16, old_base, 0);

        // 64bit BAR can be placed in the 32bit MMIO window
        let old_base = s.bars.vmm_bars.get_bar_addr(0);
        let new_base =
            crate::arch::MEM_32BIT_DEVICES_START + crate::arch::MEM_32BIT_DEVICES_SIZE - 4 * page;
        relocate(&mut s, 0, new_base);
        assert_bar_at(&s, 0, new_base, old_base, 2);

        assert_bars_dropped_cleanly(s);
    }

    #[test]
    fn test_vfio_maybe_relocate_bar_refused() {
        let page = usize_to_u64(host_page_size());
        let mut s = relocation_setup();

        // Range taken by someone else and range outside of the 64bit MMIO window
        let old_base = s.bars.vmm_bars.get_bar_addr(0);
        let taken =
            s.vm.resource_allocator()
                .mmio64_memory
                .allocate(
                    4 * page,
                    4 * page,
                    AllocPolicy::ExactMatch(old_base + 16 * page),
                )
                .unwrap();
        for base in [taken.start(), 0] {
            relocate(&mut s, 0, base);
            assert_bar_at(&s, 0, old_base, base, 2);
        }
        s.vm.resource_allocator()
            .mmio64_memory
            .free(&taken)
            .unwrap();

        assert_bars_dropped_cleanly(s);
    }

    #[test]
    fn test_vfio_maybe_relocate_bar_rollback() {
        let page = usize_to_u64(host_page_size());
        let mut s = relocation_setup();
        let old_base = s.bars.vmm_bars.get_bar_addr(0);
        let new_base = old_base + 16 * page;

        // Moving the second mapping fails after the first one was moved
        s.vm.fail_next_set_user_memory_region(2);
        relocate(&mut s, 0, new_base);
        assert_bar_at(&s, 0, old_base, new_base, 2);

        // Moving the emulated area fails after all mappings were moved, because the new range is
        // taken on the mmio bus by a device unknown to the allocator
        let bus_device = Arc::new(Mutex::new(DummyBusDevice));
        s.vm.common
            .mmio_bus
            .insert(bus_device, new_base + page, page)
            .unwrap();
        relocate(&mut s, 0, new_base);
        s.vm.common.mmio_bus.remove(new_base + page, page).unwrap();
        assert_bar_at(&s, 0, old_base, new_base, 2);

        assert_bars_dropped_cleanly(s);
    }
}
