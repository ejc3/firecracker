// Copyright 2025 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;
use std::sync::{Arc, Mutex};

use kvm_bindings::{
    KVM_CAP_PMU_CAPABILITY, KVM_CLOCK_REALTIME, KVM_IRQCHIP_IOAPIC, KVM_IRQCHIP_PIC_MASTER,
    KVM_IRQCHIP_PIC_SLAVE, KVM_MP_STATE_RUNNABLE, KVM_PIT_SPEAKER_DUMMY, KVM_PMU_CAP_DISABLE,
    MsrList, kvm_clock_data, kvm_enable_cap, kvm_irqchip, kvm_lapic_state, kvm_msi, kvm_pit_config,
    kvm_pit_state2,
};
use kvm_ioctls::{Cap, MsrFilterDefaultAction, MsrFilterRange, MsrFilterRangeFlags, VmFd};
use serde::{Deserialize, Serialize};
use utils::time::{ClockType, get_time_ns};

use crate::VmmError;
use crate::arch::x86_64::generated::msr_index::{
    MSR_AMD64_PERF_CNTR_GLOBAL_STATUS, MSR_F15H_PERF_CTL0, MSR_K7_EVNTSEL0,
};
use crate::arch::x86_64::msr::MsrError;
use crate::arch::x86_64::vcpu::{KvmVcpu, KvmVcpuError, TscRestore, TscState};
use crate::cpu_config::x86_64::cpuid::VENDOR_ID_AMD;
use crate::cpu_config::x86_64::cpuid::common::get_vendor_id_from_host;
use crate::logger::{info, warn};
use crate::snapshot::Persist;
use crate::utils::u64_to_usize;
use crate::vstate::bus::Bus;
use crate::vstate::kvm::Kvm;
use crate::vstate::memory::{GuestMemoryExtension, GuestMemoryState};
use crate::vstate::resources::{ResourceAllocator, ResourceAllocatorState};
use crate::vstate::vcpu::VcpuState;
use crate::vstate::vm::{VmCommon, VmError};

/// Error type for [`KvmVm::restore_state`]
#[allow(missing_docs)]
#[cfg(target_arch = "x86_64")]
#[derive(Debug, PartialEq, Eq, thiserror::Error, displaydoc::Display)]
pub enum KvmVmError {
    /// Failed to check KVM capability (0): {1}
    CheckCapability(Cap, kvm_ioctls::Error),
    /// Failed to disable the guest PMU: {0}
    DisablePmu(kvm_ioctls::Error),
    /// Failed to set the AMD PMU MSR filter: {0}
    FilterAmdPmuMsrs(kvm_ioctls::Error),
    /// Set PIT2 error: {0}
    SetPit2(kvm_ioctls::Error),
    /// Set clock error: {0}
    SetClock(kvm_ioctls::Error),
    /// clock_realtime requested but not present in the snapshot state
    ClockRealtimeNotInState,
    /// Set IrqChipPicMaster error: {0}
    SetIrqChipPicMaster(kvm_ioctls::Error),
    /// Set IrqChipPicSlave error: {0}
    SetIrqChipPicSlave(kvm_ioctls::Error),
    /// Set IrqChipIoAPIC error: {0}
    SetIrqChipIoAPIC(kvm_ioctls::Error),
    /// Failed to get KVM vm pit state: {0}
    VmGetPit2(kvm_ioctls::Error),
    /// Failed to get KVM vm clock: {0}
    VmGetClock(kvm_ioctls::Error),
    /// Failed to get KVM vm irqchip: {0}
    VmGetIrqChip(kvm_ioctls::Error),
    /// Failed to set KVM vm irqchip: {0}
    VmSetIrqChip(kvm_ioctls::Error),
    /// Failed to get MSR index list to save into snapshots: {0}
    GetMsrsToSave(MsrError),
    /// Failed during KVM_SET_TSS_ADDRESS: {0}
    SetTssAddress(kvm_ioctls::Error),
    /// Failed to restore resource allocator: {0}
    ResourceAllocator(#[from] vm_allocator::Error),
    /// Failed to deliver a paravirtual kick to the restored vCPU with APIC id {0}: {1}
    KickRestoredVcpu(u8, kvm_ioctls::Error),
}

/// Error type for [`KvmVm::restore_kvm_state`]
#[derive(Debug, PartialEq, Eq, thiserror::Error, displaydoc::Display)]
pub enum RestoreKvmStateError {
    /// Failed to restore a vCPU: {0}
    Vcpu(#[from] KvmVcpuError),
    /// Failed to restore the VM: {0}
    Vm(#[from] KvmVmError),
}

/// Address of an MSI for a local APIC, without the destination (Intel SDM volume 3,
/// "Message Address Register Format"). Bit 2, the destination mode, is clear: physical.
const MSI_ADDRESS_BASE: u32 = 0xfee0_0000;
/// Position of the destination APIC id in an MSI address.
const MSI_ADDRESS_DEST_ID_SHIFT: u32 = 12;
/// MSI data whose delivery mode (bits 10:8) is 0b011, "remote read". The mode is reserved
/// on hardware. KVM gives it one meaning, `APIC_DM_REMRD` in `__apic_accept_irq()`: record
/// a paravirtual kick for the destination vCPU (`vcpu->arch.pv.pv_unhalted`), which is how
/// it delivers a guest's `KVM_HC_KICK_CPU`. The vector is not used.
const MSI_DATA_DELIVERY_REMOTE_READ: u32 = 0b011 << 8;
/// Offset of the id register in the local APIC's register page.
const APIC_ID_REGISTER: usize = 0x20;
/// The id that addresses every local APIC, not one.
const XAPIC_BROADCAST_ID: u8 = 0xff;
/// CPUID leaf of KVM's paravirtual features (`KVM_CPUID_FEATURES`).
const KVM_CPUID_FEATURES_LEAF: u32 = 0x4000_0001;
/// The bit of that leaf's EAX that offers the guest the kick (`KVM_FEATURE_PV_UNHALT`).
const KVM_FEATURE_PV_UNHALT_BIT: u32 = 7;

/// The id of a saved local APIC. `KVM_GET_LAPIC` returns it in the xAPIC layout, bits 31:24
/// of the id register, in x2APIC mode too, because this VMM does not enable
/// `KVM_X2APIC_API_USE_32BIT_IDS`.
fn saved_apic_id(lapic: &kvm_lapic_state) -> u8 {
    // The register is little endian, so bits 31:24 are its last byte.
    lapic.regs[APIC_ID_REGISTER + 3].to_ne_bytes()[0]
}

/// The APIC id to send a paravirtual kick to for the vCPU a snapshot holds `state` of, or
/// `None` when that vCPU gets none.
///
/// Only a runnable vCPU of a guest that was offered the kick gets one. A Linux guest that was
/// not offered `KVM_FEATURE_PV_UNHALT` has no paravirtual spinlocks and so no kick to lose. A
/// halted vCPU with a kick pending is saved as runnable (`KVM_GET_MP_STATE` folds the kick
/// in), so a vCPU saved as halted has none to lose either. A vCPU that waits for INIT or
/// SIPI must get none: with a kick recorded KVM takes it for runnable, and its `KVM_RUN`
/// returns at once (uninitialized) or spins in the kernel (INIT received) where it would
/// block.
fn pv_kick_target(state: &VcpuState) -> Option<u8> {
    if state.mp_state.mp_state != KVM_MP_STATE_RUNNABLE {
        return None;
    }
    let offered = state.cpuid.as_slice().iter().any(|entry| {
        entry.function == KVM_CPUID_FEATURES_LEAF
            && entry.eax & (1 << KVM_FEATURE_PV_UNHALT_BIT) != 0
    });
    if !offered {
        return None;
    }
    let apic_id = saved_apic_id(&state.lapic);
    if apic_id == XAPIC_BROADCAST_ID {
        // Guests here have at most 32 vCPUs with ids from 0, so only a guest that rewrote
        // its xAPIC id holds this one, and the MSI would reach every vCPU of the VM.
        warn!("A restored vCPU has the broadcast APIC id; it gets no paravirtual kick");
        return None;
    }
    Some(apic_id)
}

/// The MSI that records a paravirtual kick for the vCPU whose local APIC has `apic_id`.
fn pv_kick_msi(apic_id: u8) -> kvm_msi {
    kvm_msi {
        address_lo: MSI_ADDRESS_BASE | (u32::from(apic_id) << MSI_ADDRESS_DEST_ID_SHIFT),
        address_hi: 0,
        data: MSI_DATA_DELIVERY_REMOTE_READ,
        ..Default::default()
    }
}

/// Guest clocks of a restored snapshot, kept to restore them again when the vCPUs are resumed.
#[derive(Debug)]
struct DeferredClocks {
    /// Guest kvmclock at snapshot time, in nanoseconds.
    kvmclock_ns: u64,
    /// The TSC state of each vCPU in the snapshot.
    tsc: Vec<Option<TscState>>,
}

/// Structure representing the current architecture's understand of what a "virtual machine" is.
#[derive(Debug)]
pub struct KvmVm {
    /// Architecture independent parts of a vm
    pub common: VmCommon,
    msrs_to_save: MsrList,
    /// Size in bytes requiring to hold the dynamically-sized `kvm_xsave` struct.
    ///
    /// `None` if `KVM_CAP_XSAVE2` not supported.
    xsave2_size: Option<usize>,
    /// Port IO bus
    pub pio_bus: Arc<Bus>,
    /// Guest clocks to restore again on the next resume, see `KvmVm::defer_clock_restore`.
    deferred_clocks: Mutex<Option<DeferredClocks>>,
}

impl KvmVm {
    /// Create a new `KvmVm` struct.
    pub fn new(kvm: Kvm) -> Result<KvmVm, VmError> {
        let common = Self::create_common(kvm)?;
        Self::disable_pmu(&common.fd)?;
        Self::filter_amd_pmu_msrs(&common.fd)?;

        let msrs_to_save = common
            .kvm
            .msrs_to_save()
            .map_err(KvmVmError::GetMsrsToSave)?;

        // `KVM_CAP_XSAVE2` was introduced to support dynamically-sized XSTATE buffer in kernel
        // v5.17. `KVM_GET_EXTENSION(KVM_CAP_XSAVE2)` returns the required size in byte if
        // supported; otherwise returns 0.
        // https://github.com/torvalds/linux/commit/be50b2065dfa3d88428fdfdc340d154d96bf6848
        //
        // Cache the value in order not to call it at each vCPU creation.
        let xsave2_size = match common.fd.check_extension_int(Cap::Xsave2) {
            // Catch all negative values just in case although the possible negative return value
            // of ioctl() is only -1.
            ..=-1 => {
                return Err(VmError::Arch(KvmVmError::CheckCapability(
                    Cap::Xsave2,
                    vmm_sys_util::errno::Error::last(),
                )));
            }
            0 => None,
            // SAFETY: Safe because negative values are handled above.
            ret => Some(usize::try_from(ret).unwrap()),
        };

        common
            .fd
            .set_tss_address(u64_to_usize(crate::arch::x86_64::layout::KVM_TSS_ADDRESS))
            .map_err(KvmVmError::SetTssAddress)?;

        let pio_bus = Arc::new(Bus::new());

        Ok(KvmVm {
            common,
            msrs_to_save,
            xsave2_size,
            pio_bus,
            deferred_clocks: Mutex::new(None),
        })
    }

    /// Disables the guest PMU.
    fn disable_pmu(fd: &VmFd) -> Result<(), KvmVmError> {
        // KVM cannot do this before Linux 5.18, and has no PMU to disable with `enable_pmu=N`.
        let adjustable = fd.check_extension_raw(u64::from(KVM_CAP_PMU_CAPABILITY));
        if !u32::try_from(adjustable).is_ok_and(|caps| caps & KVM_PMU_CAP_DISABLE != 0) {
            return Ok(());
        }

        let cap = kvm_enable_cap {
            cap: KVM_CAP_PMU_CAPABILITY,
            args: [u64::from(KVM_PMU_CAP_DISABLE), 0, 0, 0],
            ..Default::default()
        };
        fd.enable_cap(&cap).map_err(KvmVmError::DisablePmu)
    }

    /// On AMD hosts, denies the guest access to the PMU MSRs.
    fn filter_amd_pmu_msrs(fd: &VmFd) -> Result<(), KvmVmError> {
        if !get_vendor_id_from_host().is_ok_and(|vendor| &vendor == VENDOR_ID_AMD) {
            return Ok(());
        }

        // A cleared bit denies the MSR. KVM reads each bitmap in units of `long`.
        const DENY: [u8; 8] = [0; 8];
        let deny = |base, msr_count| MsrFilterRange {
            flags: MsrFilterRangeFlags::READ | MsrFilterRangeFlags::WRITE,
            base,
            msr_count,
            bitmap: &DENY,
        };
        fd.set_msr_filter(
            MsrFilterDefaultAction::ALLOW,
            &[
                // Legacy event selects and counters (0xC0010000..=0xC0010007)
                deny(MSR_K7_EVNTSEL0, 8),
                // PerfCtrExtCore event selects and counters (0xC0010200..=0xC001020B)
                deny(MSR_F15H_PERF_CTL0, 12),
                // PerfMonV2 global control and status (0xC0000300..=0xC0000303)
                deny(MSR_AMD64_PERF_CNTR_GLOBAL_STATUS, 4),
            ],
        )
        .map_err(KvmVmError::FilterAmdPmuMsrs)
    }

    /// Pre-vCPU creation setup.
    pub fn arch_pre_create_vcpus(&self, _: u8) -> Result<(), KvmVmError> {
        // For x86_64 we need to create the interrupt controller before calling `KVM_CREATE_VCPUS`
        self.setup_irqchip()
    }

    /// Post-vCPU creation setup.
    pub fn arch_post_create_vcpus(&self, _: u8) -> Result<(), KvmVmError> {
        Ok(())
    }

    /// Restores the KVM VM state.
    ///
    /// # Errors
    ///
    /// When:
    /// - [`kvm_ioctls::VmFd::set_pit`] errors.
    /// - [`kvm_ioctls::VmFd::set_clock`] errors.
    /// - [`kvm_ioctls::VmFd::set_irqchip`] errors.
    /// - [`kvm_ioctls::VmFd::set_irqchip`] errors.
    /// - [`kvm_ioctls::VmFd::set_irqchip`] errors.
    pub fn restore_state(&self, state: &VmState, clock_realtime: bool) -> Result<(), KvmVmError> {
        self.fd()
            .set_pit2(&state.pitstate)
            .map_err(KvmVmError::SetPit2)?;
        let mut clock = state.clock;
        clock.flags = if clock_realtime {
            // clock_realtime needs to be present in the snapshot
            if clock.flags & KVM_CLOCK_REALTIME == 0 {
                return Err(KvmVmError::ClockRealtimeNotInState);
            }
            KVM_CLOCK_REALTIME
        } else {
            0
        };
        self.fd().set_clock(&clock).map_err(KvmVmError::SetClock)?;
        self.fd()
            .set_irqchip(&state.pic_master)
            .map_err(KvmVmError::SetIrqChipPicMaster)?;
        self.fd()
            .set_irqchip(&state.pic_slave)
            .map_err(KvmVmError::SetIrqChipPicSlave)?;
        self.fd()
            .set_irqchip(&state.ioapic)
            .map_err(KvmVmError::SetIrqChipIoAPIC)?;
        *self.resource_allocator() = ResourceAllocator::restore((), &state.resource_allocator)?;
        Ok(())
    }

    /// Keeps the guest clocks of a restored snapshot, to restore them again when the vCPUs are
    /// next resumed.
    ///
    /// KVM runs the kvmclock and the TSC of the guest from the moment they are restored, also
    /// while the vCPUs are paused. Without restoring them again, a guest resumed some time after
    /// its snapshot was loaded sees all that time pass at once.
    pub(crate) fn defer_clock_restore(&self, state: &VmState, vcpu_states: &[VcpuState]) {
        *self.deferred_clocks.lock().expect("Poisoned lock") = Some(DeferredClocks {
            kvmclock_ns: state.clock.clock,
            tsc: vcpu_states.iter().map(VcpuState::tsc_state).collect(),
        });
    }

    /// Restores the guest clocks kept by [`KvmVm::defer_clock_restore`], if any.
    ///
    /// The vCPUs must be paused. The first vCPU moves its TSC back to the value in the snapshot
    /// and the other vCPUs follow it, so that they all keep running on one TSC.
    ///
    /// The kvmclock follows that TSC, so that the two guest clocks stay in step: it is set as far
    /// past its value in the snapshot as the TSC is by then, which is the time the other vCPUs
    /// took to follow it.
    pub(crate) fn write_deferred_clocks_to_kvm(&self) -> Result<(), VmmError> {
        let mut deferred = self.deferred_clocks.lock().expect("Poisoned lock");
        let Some(clocks) = deferred.as_ref() else {
            return Ok(());
        };
        let mut handles = self.vcpus_handles();
        let mut states = handles
            .iter_mut()
            .zip(&clocks.tsc)
            .filter_map(|(handle, state)| Some((handle, (*state)?)));
        let offset = match states.next() {
            Some((handle, state)) => handle.restore_clock(TscRestore::Rewind(state))?,
            None => None,
        };
        // The TSC runs on while the other vCPUs follow it, so count that time in. Setting the
        // kvmclock before they have would make KVM stop deriving it from the TSC for a while.
        let first_at_ns = get_time_ns(ClockType::Monotonic);
        for (handle, state) in states {
            handle.restore_clock(TscRestore::Follow { offset, state })?;
        }
        let ahead_ns = get_time_ns(ClockType::Monotonic) - first_at_ns;
        self.fd()
            .set_clock(&kvm_clock_data {
                // The kvmclock counts nanoseconds of guest uptime: one that overflows here, 584
                // years of it, can only come from a malformed snapshot.
                clock: clocks.kvmclock_ns.strict_add(ahead_ns),
                ..Default::default()
            })
            .map_err(|err| VmError::Arch(KvmVmError::SetClock(err)))?;
        *deferred = None;
        Ok(())
    }

    /// Copies the guest clocks kept by [`KvmVm::defer_clock_restore`], if any, into `state` and
    /// `vcpu_states`.
    ///
    /// A snapshot of a restored microVM that was never resumed then carries the guest clocks of
    /// the snapshot it was restored from.
    pub(crate) fn copy_deferred_clocks_to_snapshot(
        &self,
        state: &mut VmState,
        vcpu_states: &mut [VcpuState],
    ) {
        let deferred = self.deferred_clocks.lock().expect("Poisoned lock");
        let Some(clocks) = deferred.as_ref() else {
            return;
        };
        // The guest is still at the saved kvmclock. Keep this host's timestamp and flags so a
        // realtime restore advances from this snapshot, not its parent.
        state.clock.clock = clocks.kvmclock_ns;
        for (vcpu_state, tsc) in vcpu_states.iter_mut().zip(&clocks.tsc) {
            if let Some(tsc) = *tsc {
                vcpu_state.set_tsc_state(tsc);
            }
        }
    }

    /// Restores the KVM state of every vCPU, aligns the vCPUs' TSC offsets, restores their TSC
    /// deadlines unless `defer_clocks`, and restores the KVM state of the VM, as a snapshot load does, and then gives every runnable vCPU a
    /// paravirtual kick ([`Self::kick_runnable_vcpus`]).
    ///
    /// The kick comes last because `KVM_SET_MP_STATE` to runnable clears one.
    pub fn restore_kvm_state(
        &self,
        vcpus: &mut [&mut KvmVcpu],
        vcpu_states: &[VcpuState],
        state: &VmState,
        clock_realtime: bool,
        defer_clocks: bool,
    ) -> Result<(), RestoreKvmStateError> {
        for (vcpu, vcpu_state) in vcpus.iter_mut().zip(vcpu_states) {
            vcpu.restore_state(vcpu_state)?;
        }
        crate::builder::restore_tscs(
            &vcpus.iter().map(|vcpu| &**vcpu).collect::<Vec<_>>(),
            vcpu_states,
            defer_clocks,
        )?;
        self.restore_state(state, clock_realtime)?;
        self.kick_runnable_vcpus(vcpu_states)?;
        Ok(())
    }

    /// Records a paravirtual kick in KVM for every vCPU that `states` holds as runnable, in a
    /// guest that was offered the kick, and returns how many it kicked.
    ///
    /// A guest with paravirtual spinlocks waits for a lock by checking the lock word and
    /// then executing HLT (`kvm_wait()`), with interrupts off when it took the lock in
    /// interrupt context. A kick from the lock holder (`KVM_HC_KICK_CPU`) that lands between
    /// the check and the HLT is held in `vcpu->arch.pv.pv_unhalted`, and makes that HLT
    /// return at once. No ioctl reads the flag of a runnable vCPU, so a snapshot does not
    /// hold it, and a vCPU restored from one would execute its HLT with the kick gone and,
    /// with interrupts off, wait for a wakeup that has already been sent.
    ///
    /// The kick given here stands in for the one that may have been pending. A vCPU that was
    /// not waiting for one sees its next HLT return early once, which Linux allows for: the
    /// spinlock wait and the idle loop check again and halt again.
    ///
    /// The kick is delivered as KVM delivers a guest's: an interrupt with the "remote read"
    /// delivery mode, sent here with `KVM_SIGNAL_MSI`, which needs the in-kernel irqchip.
    /// Nothing this VMM does between a load and the guest's next instruction clears it, so a
    /// VM that is loaded paused and resumed later needs no second one.
    ///
    /// On Linux 6.15 and later this needs the host kernel to keep a kick across an async
    /// page-ready completion (the fcvm host kernel patch
    /// `kvm-x86-keep-a-pending-pv-kick-across-async-page-ready`, ejc3/fcvm#2130; not upstream
    /// as of 7.3.3). Restoring `MSR_KVM_ASYNC_PF_EN` queues a completion that wakes every
    /// waiter in the guest, the vCPU handles it on its first entry before it runs an
    /// instruction, and an unpatched `kvm_arch_async_page_present()` clears the kick there
    /// (ejc3/fcvm#2132). No order of the restore's ioctls avoids that: the completion runs
    /// inside `KVM_RUN`, after the last of them.
    pub fn kick_runnable_vcpus(&self, states: &[VcpuState]) -> Result<usize, KvmVmError> {
        let mut kicked = 0;
        for apic_id in states.iter().filter_map(pv_kick_target) {
            let delivered = match self.fd().signal_msi(pv_kick_msi(apic_id)) {
                Ok(delivered) => delivered > 0,
                // KVM's answer when it looks the destination up without its map of the local
                // APICs and finds none.
                Err(err) if err.errno() == libc::EPERM => false,
                // Any other error fails the load: a failed restore says so, where a vCPU left
                // without its kick hangs its guest rarely and with no message. KVM answers
                // EINVAL without an in-kernel irqchip and for flags this message does not
                // set, and a VM this VMM built gives it neither.
                Err(err) => return Err(KvmVmError::KickRestoredVcpu(apic_id, err)),
            };
            if delivered {
                kicked += 1;
            } else {
                // No enabled local APIC has the id. Its guest cannot kick such a vCPU
                // either, so it had no kick to lose.
                warn!("No local APIC with id {apic_id} took a paravirtual kick");
            }
        }
        info!(
            "Gave {kicked} of {} restored vCPUs a paravirtual kick",
            states.len()
        );
        Ok(kicked)
    }

    /// Creates the irq chip and an in-kernel device model for the PIT.
    pub fn setup_irqchip(&self) -> Result<(), KvmVmError> {
        self.fd()
            .create_irq_chip()
            .map_err(KvmVmError::VmSetIrqChip)?;
        // We need to enable the emulation of a dummy speaker port stub so that writing to port 0x61
        // (i.e. KVM_SPEAKER_BASE_ADDRESS) does not trigger an exit to user space.
        let pit_config = kvm_pit_config {
            flags: KVM_PIT_SPEAKER_DUMMY,
            ..Default::default()
        };
        self.fd()
            .create_pit2(pit_config)
            .map_err(KvmVmError::VmSetIrqChip)
    }

    /// Saves and returns the KVM VM state.
    pub fn save_state(&self) -> Result<VmState, KvmVmError> {
        let pitstate = self.fd().get_pit2().map_err(KvmVmError::VmGetPit2)?;

        let clock = self.fd().get_clock().map_err(KvmVmError::VmGetClock)?;

        let mut pic_master = kvm_irqchip {
            chip_id: KVM_IRQCHIP_PIC_MASTER,
            ..Default::default()
        };
        self.fd()
            .get_irqchip(&mut pic_master)
            .map_err(KvmVmError::VmGetIrqChip)?;

        let mut pic_slave = kvm_irqchip {
            chip_id: KVM_IRQCHIP_PIC_SLAVE,
            ..Default::default()
        };
        self.fd()
            .get_irqchip(&mut pic_slave)
            .map_err(KvmVmError::VmGetIrqChip)?;

        let mut ioapic = kvm_irqchip {
            chip_id: KVM_IRQCHIP_IOAPIC,
            ..Default::default()
        };
        self.fd()
            .get_irqchip(&mut ioapic)
            .map_err(KvmVmError::VmGetIrqChip)?;

        Ok(VmState {
            memory: self.common.guest_memory.describe(),
            resource_allocator: self.resource_allocator().save(),
            pitstate,
            clock,
            pic_master,
            pic_slave,
            ioapic,
        })
    }

    /// Gets the list of MSRs to save when creating snapshots
    pub fn msrs_to_save(&self) -> &[u32] {
        self.msrs_to_save.as_slice()
    }

    /// Gets the size (in bytes) of the `kvm_xsave` struct.
    pub fn xsave2_size(&self) -> Option<usize> {
        self.xsave2_size
    }
}

#[derive(Default, Deserialize, Serialize)]
/// Structure holding VM kvm state.
pub struct VmState {
    /// guest memory state
    pub memory: GuestMemoryState,
    /// resource allocator
    pub resource_allocator: ResourceAllocatorState,
    pitstate: kvm_pit_state2,
    clock: kvm_clock_data,
    // TODO: rename this field to adopt inclusive language once Linux updates it, too.
    pic_master: kvm_irqchip,
    // TODO: rename this field to adopt inclusive language once Linux updates it, too.
    pic_slave: kvm_irqchip,
    ioapic: kvm_irqchip,
}

impl fmt::Debug for VmState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VmState")
            .field("pitstate", &self.pitstate)
            .field("clock", &self.clock)
            .field("pic_master", &"?")
            .field("pic_slave", &"?")
            .field("ioapic", &"?")
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::{Duration, Instant, SystemTime};

    use kvm_bindings::{
        CpuId, KVM_CLOCK_REALTIME, KVM_IRQCHIP_IOAPIC, KVM_IRQCHIP_PIC_MASTER,
        KVM_IRQCHIP_PIC_SLAVE, KVM_MP_STATE_HALTED, KVM_MP_STATE_INIT_RECEIVED,
        KVM_MP_STATE_RUNNABLE, KVM_MP_STATE_SIPI_RECEIVED, KVM_MP_STATE_UNINITIALIZED,
        KVM_PIT_SPEAKER_DUMMY, Msrs, kvm_cpuid_entry2, kvm_mp_state, kvm_msr_entry,
    };
    use kvm_ioctls::{Cap, VcpuExit};
    use vm_memory::GuestAddress;

    use super::{
        KVM_CPUID_FEATURES_LEAF, KVM_FEATURE_PV_UNHALT_BIT, KvmVm, pv_kick_msi, pv_kick_target,
    };
    use crate::arch::x86_64::generated::msr_index::MSR_IA32_TSC;
    use crate::arch::x86_64::vcpu::KvmVcpu;
    use crate::arch::x86_64::vcpu::tests::msrs_from_entries;
    use crate::arch::{BootProtocol, EntryPoint, KvmVmError};
    use crate::cpu_config::x86_64::cpuid::Cpuid;
    use crate::utils::signal::{Killable, register_signal_handler, sigrtmin};
    use crate::vstate::memory::Bytes;
    use crate::vstate::vcpu::VcpuState;
    use crate::vstate::vm::VmState;
    use crate::vstate::vm::tests::{setup_vm, setup_vm_with_memory};

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_disable_pmu() {
        use kvm_bindings::{KVM_CAP_PMU_CAPABILITY, KVM_PMU_CAP_DISABLE, Msrs, kvm_msr_entry};

        use crate::arch::x86_64::generated::msr_index::MSR_K7_PERFCTR0;

        // `KvmVm::new()` disables the PMU where KVM can.
        let vm = setup_vm();
        let adjustable = vm
            .fd()
            .check_extension_raw(u64::from(KVM_CAP_PMU_CAPABILITY));
        if !u32::try_from(adjustable).is_ok_and(|caps| caps & KVM_PMU_CAP_DISABLE != 0) {
            return;
        }

        vm.setup_irqchip().unwrap();
        let vcpu = KvmVcpu::new(0, &vm).unwrap();
        vcpu.fd.set_cpuid2(&vm.kvm().supported_cpuid).unwrap();

        // Without a PMU, KVM drops a write to a counter and reads it as 0. Only AMD has this
        // counter, so on Intel the check always passes.
        let mut msrs = Msrs::from_entries(&[kvm_msr_entry {
            index: MSR_K7_PERFCTR0,
            data: 1,
            ..Default::default()
        }])
        .unwrap();
        vcpu.fd.set_msrs(&msrs).unwrap();
        vcpu.fd.get_msrs(&mut msrs).unwrap();
        assert_eq!(msrs.as_slice()[0].data, 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_vm_save_restore_state() {
        let vm = setup_vm();
        // Irqchips, clock and pitstate are not configured so trying to save state should fail.
        vm.save_state().unwrap_err();

        let vm = setup_vm_with_memory(0x1000);
        vm.setup_irqchip().unwrap();

        let vm_state = vm.save_state().unwrap();
        assert_eq!(
            vm_state.pitstate.flags | KVM_PIT_SPEAKER_DUMMY,
            KVM_PIT_SPEAKER_DUMMY
        );
        assert_eq!(vm_state.pic_master.chip_id, KVM_IRQCHIP_PIC_MASTER);
        assert_eq!(vm_state.pic_slave.chip_id, KVM_IRQCHIP_PIC_SLAVE);
        assert_eq!(vm_state.ioapic.chip_id, KVM_IRQCHIP_IOAPIC);

        let vm = setup_vm_with_memory(0x1000);
        vm.setup_irqchip().unwrap();

        vm.restore_state(&vm_state, false).unwrap();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_vm_save_restore_state_kvm_clock_realtime() {
        let vm = setup_vm_with_memory(0x1000);
        vm.setup_irqchip().unwrap();

        let clock_realtime_supported = vm
            .kvm()
            .fd
            .check_extension_int(Cap::AdjustClock)
            .cast_unsigned()
            & KVM_CLOCK_REALTIME
            != 0;

        // mock a state without realtime information
        let mut vm_state = vm.save_state().unwrap();
        vm_state.clock.flags &= !KVM_CLOCK_REALTIME;

        let vm = setup_vm_with_memory(0x1000);
        vm.setup_irqchip().unwrap();

        let res = vm.restore_state(&vm_state, true);
        assert!(res == Err(KvmVmError::ClockRealtimeNotInState));

        // mock a state with realtime information
        vm_state.clock.flags |= KVM_CLOCK_REALTIME;
        vm_state.clock.realtime = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
            .try_into()
            .unwrap();

        let vm = setup_vm_with_memory(0x1000);
        vm.setup_irqchip().unwrap();

        let res = vm.restore_state(&vm_state, true);
        if clock_realtime_supported {
            res.unwrap()
        } else {
            assert!(matches!(res, Err(KvmVmError::SetClock(err)) if err.errno() == libc::EINVAL))
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_vm_save_restore_state_bad_irqchip() {
        use kvm_bindings::KVM_NR_IRQCHIPS;

        let vm = setup_vm_with_memory(0x1000);
        vm.setup_irqchip().unwrap();
        let mut vm_state = vm.save_state().unwrap();

        let vm = setup_vm_with_memory(0x1000);
        vm.setup_irqchip().unwrap();

        // Try to restore an invalid PIC Master chip ID
        let orig_master_chip_id = vm_state.pic_master.chip_id;
        vm_state.pic_master.chip_id = KVM_NR_IRQCHIPS;
        vm.restore_state(&vm_state, false).unwrap_err();
        vm_state.pic_master.chip_id = orig_master_chip_id;

        // Try to restore an invalid PIC Slave chip ID
        let orig_slave_chip_id = vm_state.pic_slave.chip_id;
        vm_state.pic_slave.chip_id = KVM_NR_IRQCHIPS;
        vm.restore_state(&vm_state, false).unwrap_err();
        vm_state.pic_slave.chip_id = orig_slave_chip_id;

        // Try to restore an invalid IOPIC chip ID
        vm_state.ioapic.chip_id = KVM_NR_IRQCHIPS;
        vm.restore_state(&vm_state, false).unwrap_err();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_vmstate_serde() {
        let vm = setup_vm_with_memory(0x1000);
        vm.setup_irqchip().unwrap();
        let state = vm.save_state().unwrap();

        // Test direct bitcode serialization
        let serialized_data = bitcode::serialize(&state).unwrap();
        let restored_state: VmState = bitcode::deserialize(&serialized_data).unwrap();

        vm.restore_state(&restored_state, false).unwrap();
    }

    #[test]
    fn test_write_deferred_clocks_to_kvm() {
        let vm = setup_vm();
        // A snapshot whose kvmclock is far from the one of a VM created a moment ago.
        let mut snapshot = VmState::default();
        snapshot.clock.clock = 1 << 50;
        vm.defer_clock_restore(&snapshot, &[]);

        // This VM has no vCPU threads, so only the kvmclock is restored: it runs on from the
        // deferred value.
        vm.write_deferred_clocks_to_kvm().unwrap();
        let elapsed = vm.fd().get_clock().unwrap().clock - snapshot.clock.clock;
        assert!(
            elapsed < 60_000_000_000,
            "kvmclock is {elapsed} ns past the restored value"
        );
    }

    #[test]
    fn test_copy_deferred_clocks_to_snapshot() {
        let vm = setup_vm();
        let state_with_tsc = |tsc| VcpuState {
            saved_msrs: vec![msrs_from_entries(&[(MSR_IA32_TSC, tsc)])],
            ..Default::default()
        };
        let mut vcpu_states = vec![state_with_tsc(1000), state_with_tsc(1001)];
        // A new snapshot, with its own guest kvmclock, host timestamp and flags.
        let mut state = VmState::default();
        state.clock.clock = 2000;
        state.clock.realtime = 3000;
        state.clock.flags = KVM_CLOCK_REALTIME;

        // Nothing is deferred yet, so the snapshot keeps its own clocks.
        vm.copy_deferred_clocks_to_snapshot(&mut state, &mut vcpu_states);
        assert_eq!(vcpu_states[0].tsc_state().unwrap().tsc, 1000);
        assert_eq!(state.clock.clock, 2000);

        // While the restore is deferred, the snapshot takes the guest clocks to restore, but
        // keeps its own host timestamp and flags.
        let mut restored = VmState::default();
        restored.clock.clock = 42;
        vm.defer_clock_restore(&restored, &[state_with_tsc(5), VcpuState::default()]);
        vm.copy_deferred_clocks_to_snapshot(&mut state, &mut vcpu_states);
        assert_eq!(vcpu_states[0].tsc_state().unwrap().tsc, 5);
        assert_eq!(vcpu_states[1].tsc_state().unwrap().tsc, 1001);
        assert_eq!(state.clock.clock, 42);
        assert_eq!(state.clock.realtime, 3000);
        assert_eq!(state.clock.flags, KVM_CLOCK_REALTIME);

        // Once the clocks are written to KVM, a snapshot keeps its own clocks again.
        vm.write_deferred_clocks_to_kvm().unwrap();
        vcpu_states[0] = state_with_tsc(1000);
        vm.copy_deferred_clocks_to_snapshot(&mut state, &mut vcpu_states);
        assert_eq!(vcpu_states[0].tsc_state().unwrap().tsc, 1000);
    }

    // The guest of the paravirtual kick tests: 64-bit code that stops with interrupts off,
    // says so on a port, executes HLT, and says on the port that it ran past the HLT.
    const GUEST_PORT: u8 = 0xe9;
    const BEFORE_HLT: u8 = 1;
    const PAST_HLT: u8 = 2;
    #[rustfmt::skip]
    const GUEST_CODE: [u8; 13] = [
        0xfa,                   // cli
        0xb0, BEFORE_HLT,       // mov al, BEFORE_HLT
        0xe6, GUEST_PORT,       // out GUEST_PORT, al
        0xf4,                   // hlt
        0xb0, PAST_HLT,         // mov al, PAST_HLT
        0xe6, GUEST_PORT,       // out GUEST_PORT, al
        0xf4,                   // hlt
        0xeb, 0xfd,             // jmp to the hlt before it
    ];
    // Offset of the first HLT in GUEST_CODE.
    const GUEST_HLT_OFFSET: u64 = 5;
    const GUEST_CODE_ADDR: u64 = 0x10000;
    const GUEST_MEM_SIZE: usize = 0x20000;
    const RFLAGS_IF: u64 = 1 << 9;
    // The x2APIC enable bit of IA32_APIC_BASE.
    const APIC_BASE_X2APIC: u64 = 1 << 10;

    // How long a vCPU that should run past its HLT gets to do it. The whole of it is spent
    // only when the test fails.
    const RUN_WAIT: Duration = Duration::from_secs(10);
    // How long a vCPU that should stay blocked has to be seen blocked, without a break.
    const BLOCK_WAIT: Duration = Duration::from_millis(500);

    fn guest_vm() -> KvmVm {
        let vm = setup_vm_with_memory(GUEST_MEM_SIZE);
        vm.setup_irqchip().unwrap();
        vm
    }

    // A VM with GUEST_CODE in memory and `vcpu_count` vCPUs configured as for a Linux boot
    // into it. With the in-kernel irqchip the first is runnable and the others are
    // uninitialized, as application processors are until the guest starts them.
    fn guest(vcpu_count: u8) -> (KvmVm, Vec<KvmVcpu>) {
        let vm = guest_vm();
        vm.guest_memory()
            .write_slice(&GUEST_CODE, GuestAddress(GUEST_CODE_ADDR))
            .unwrap();
        let cpuid = Cpuid::try_from(vm.kvm().supported_cpuid.clone()).unwrap();
        let vcpus = (0..vcpu_count)
            .map(|index| {
                let mut vcpu = KvmVcpu::new(index, &vm).unwrap();
                let configured = vcpu.configure_cpuid(&cpuid, vcpu_count, false).unwrap();
                vcpu.configure_msrs_for_boot(&BTreeMap::new(), &configured)
                    .unwrap();
                vcpu.configure_boot_state(
                    vm.guest_memory(),
                    EntryPoint {
                        entry_addr: GuestAddress(GUEST_CODE_ADDR),
                        protocol: BootProtocol::LinuxBoot,
                        setup_header: None,
                    },
                )
                .unwrap();
                vcpu
            })
            .collect();
        (vm, vcpus)
    }

    // What a Linux guest sets up for async page faults (`kvm_guest_cpu_init()`).
    const MSR_KVM_ASYNC_PF_EN: u32 = 0x4b56_4d02;
    const MSR_KVM_ASYNC_PF_INT: u32 = 0x4b56_4d06;
    const KVM_ASYNC_PF_ENABLED: u64 = 1 << 0;
    const KVM_ASYNC_PF_DELIVERY_AS_INT: u64 = 1 << 3;
    // Guest address of the 64 bytes KVM writes page-ready tokens to: 4 bytes of flags, then
    // the token.
    const ASYNC_PF_DATA_ADDR: u64 = 0x18000;
    // The token of the completion that wakes every waiter.
    const ASYNC_PF_WAKE_ALL: u32 = !0;
    const ASYNC_PF_VECTOR: u64 = 0xf3;

    // Sets a vCPU up for async page faults as Linux does: the local APIC enabled in software,
    // the page-ready vector, and MSR_KVM_ASYNC_PF_EN with its data area.
    fn enable_async_pf(vcpu: &KvmVcpu) {
        let mut lapic = vcpu.fd.get_lapic().unwrap();
        // Bit 8 of the spurious interrupt vector register, at 0xf0.
        lapic.regs[0xf1] |= 1;
        vcpu.fd.set_lapic(&lapic).unwrap();
        let msrs = Msrs::from_entries(&[
            kvm_msr_entry {
                index: MSR_KVM_ASYNC_PF_INT,
                data: ASYNC_PF_VECTOR,
                ..Default::default()
            },
            kvm_msr_entry {
                index: MSR_KVM_ASYNC_PF_EN,
                data: ASYNC_PF_DATA_ADDR | KVM_ASYNC_PF_ENABLED | KVM_ASYNC_PF_DELIVERY_AS_INT,
                ..Default::default()
            },
        ])
        .unwrap();
        assert_eq!(vcpu.fd.set_msrs(&msrs).unwrap(), 2);
    }

    // The token in the vCPU's page-ready slot.
    fn page_ready_token(vm: &KvmVm) -> u32 {
        let mut token = [0u8; 4];
        vm.guest_memory()
            .read_slice(&mut token, GuestAddress(ASYNC_PF_DATA_ADDR + 4))
            .unwrap();
        u32::from_le_bytes(token)
    }

    fn async_pf_is_enabled(state: &VcpuState) -> bool {
        state
            .saved_msrs
            .iter()
            .flat_map(|msrs| msrs.as_slice())
            .any(|msr| msr.index == MSR_KVM_ASYNC_PF_EN && msr.data & KVM_ASYNC_PF_ENABLED != 0)
    }

    // `guest`, with its first vCPU run up to its first HLT: runnable, interrupts off, the
    // HLT its next instruction. That is a vCPU in `kvm_wait()` between the check of the
    // lock word and the HLT. With `async_pf` the vCPU has async page faults on, as a Linux
    // guest's has.
    fn guest_stopped_before_hlt(vcpu_count: u8, async_pf: bool) -> (KvmVm, Vec<KvmVcpu>) {
        guest_with_vcpu_stopped_before_hlt(vcpu_count, 0, async_pf, false)
    }

    // The same with the vCPU `waiter` as the one that stops before its HLT. Every vCPU of
    // the guest is runnable, as the CPUs of a guest that has started them are, and with
    // `x2apic` every local APIC is in x2APIC mode.
    fn guest_with_vcpu_stopped_before_hlt(
        vcpu_count: u8,
        waiter: usize,
        async_pf: bool,
        x2apic: bool,
    ) -> (KvmVm, Vec<KvmVcpu>) {
        let (vm, mut vcpus) = guest(vcpu_count);
        for vcpu in &vcpus {
            vcpu.fd
                .set_mp_state(kvm_mp_state {
                    mp_state: KVM_MP_STATE_RUNNABLE,
                })
                .unwrap();
            if x2apic {
                let mut sregs = vcpu.fd.get_sregs().unwrap();
                sregs.apic_base |= APIC_BASE_X2APIC;
                vcpu.fd.set_sregs(&sregs).unwrap();
            }
        }
        let vcpu = &mut vcpus[waiter];
        if async_pf {
            enable_async_pf(vcpu);
        }
        match vcpu.fd.run() {
            Ok(VcpuExit::IoOut(port, data)) => {
                assert_eq!((port, data), (u16::from(GUEST_PORT), &[BEFORE_HLT][..]));
            }
            exit => panic!("the guest did not reach its first port write: {exit:?}"),
        }
        // KVM finishes the port write on the next KVM_RUN. With immediate_exit it does
        // that and runs no guest code.
        vcpu.fd.set_kvm_immediate_exit(1);
        assert_eq!(vcpu.fd.run().unwrap_err().errno(), libc::EINTR);
        vcpu.fd.set_kvm_immediate_exit(0);
        let regs = vcpu.fd.get_regs().unwrap();
        assert_eq!(regs.rip, GUEST_CODE_ADDR + GUEST_HLT_OFFSET);
        assert_eq!(regs.rflags & RFLAGS_IF, 0);
        if async_pf {
            // Enabling async page faults queued the completion that wakes every waiter, and
            // the run above delivered it. A guest's handler takes the token and clears the
            // slot. This guest has none.
            assert_eq!(page_ready_token(&vm), ASYNC_PF_WAKE_ALL);
            vm.guest_memory()
                .write_slice(&[0u8; 64], GuestAddress(ASYNC_PF_DATA_ADDR))
                .unwrap();
        }
        (vm, vcpus)
    }

    // A new VM with the memory of `source`, and as many vCPUs as `vcpu_states`, their state
    // not restored yet.
    fn guest_to_restore(source: &KvmVm, vcpu_states: &[VcpuState]) -> (KvmVm, Vec<KvmVcpu>) {
        let vm = guest_vm();
        let mut memory = vec![0u8; GUEST_MEM_SIZE];
        source
            .guest_memory()
            .read_slice(&mut memory, GuestAddress(0))
            .unwrap();
        vm.guest_memory()
            .write_slice(&memory, GuestAddress(0))
            .unwrap();
        let vcpus = (0..vcpu_states.len())
            .map(|index| KvmVcpu::new(u8::try_from(index).unwrap(), &vm).unwrap())
            .collect();
        (vm, vcpus)
    }

    // How a bounded run of a test vCPU ended.
    #[derive(Debug, PartialEq, Eq)]
    enum Ran {
        // The guest wrote PAST_HLT to its port.
        PastHlt,
        // KVM_RUN failed with this errno, which is not EINTR.
        Returned(i32),
        // KVM_RUN had not come back to userspace when the run was stopped. `blocked` is how
        // long the vCPU thread had been seen asleep in it without a break, and `cpu` the CPU
        // time the thread had used.
        StillInKvmRun { blocked: Duration, cpu: Duration },
    }

    extern "C" fn interrupt_kvm_run(_: libc::c_int, _: *mut libc::siginfo_t, _: *mut libc::c_void) {
    }

    fn thread_cpu_time() -> Duration {
        let mut time = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `time` is a valid timespec for the call to fill.
        let ret = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
        assert_eq!(ret, 0);
        Duration::new(
            u64::try_from(time.tv_sec).unwrap(),
            u32::try_from(time.tv_nsec).unwrap(),
        )
    }

    // Whether the thread `tid` of this process is asleep (state S in its stat file). A thread
    // that is runnable and has not been given a CPU is not.
    fn thread_sleeps(tid: libc::c_long) -> bool {
        // The state follows the thread's name, which is in parentheses.
        std::fs::read_to_string(format!("/proc/self/task/{tid}/stat")).is_ok_and(|stat| {
            stat.rsplit_once(") ")
                .is_some_and(|(_, rest)| rest.starts_with('S'))
        })
    }

    // Runs `vcpu` on a thread of its own until the guest writes PAST_HLT or KVM_RUN fails.
    // The run is stopped, by a signal that takes the thread out of KVM_RUN, once the thread
    // has been seen asleep for `watch` without a break, or after RUN_WAIT.
    //
    // The thread says when it is about to call KVM_RUN and does nothing else that sleeps, so
    // from then on it is asleep only while KVM_RUN blocks. A thread the host has not
    // scheduled yet, and one that spins in the kernel, are not asleep.
    fn run_bounded(mut vcpu: KvmVcpu, watch: Duration) -> (KvmVcpu, Ran) {
        // Not the signal the vCPU threads of other tests in this process use.
        let signal = sigrtmin() + 1;
        register_signal_handler(signal, interrupt_kvm_run).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let thread = std::thread::spawn({
            let stop = stop.clone();
            move || {
                // SAFETY: gettid takes no arguments and cannot fail.
                let tid = unsafe { libc::syscall(libc::SYS_gettid) };
                started_tx.send(tid).unwrap();
                let ran = loop {
                    if stop.load(Ordering::SeqCst) {
                        break Ran::StillInKvmRun {
                            blocked: Duration::ZERO,
                            cpu: thread_cpu_time(),
                        };
                    }
                    match vcpu.fd.run() {
                        Ok(VcpuExit::IoOut(port, data)) => {
                            assert_eq!(port, u16::from(GUEST_PORT));
                            if data == [PAST_HLT] {
                                break Ran::PastHlt;
                            }
                        }
                        Ok(exit) => panic!("unexpected exit of the test guest: {exit:?}"),
                        Err(err) if err.errno() == libc::EINTR => (),
                        Err(err) => break Ran::Returned(err.errno()),
                    }
                };
                // The receiver is gone only if the test thread panicked.
                let _ = done_tx.send(());
                (vcpu, ran)
            }
        });
        let tid = started_rx.recv().expect("the vCPU thread did not start");
        let deadline = Instant::now() + RUN_WAIT;
        let mut asleep_since = None;
        let mut blocked = Duration::ZERO;
        let mut stopping = false;
        loop {
            match done_rx.recv_timeout(Duration::from_millis(10)) {
                Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {
                    if !stopping {
                        if thread_sleeps(tid) {
                            blocked = asleep_since.get_or_insert_with(Instant::now).elapsed();
                        } else {
                            asleep_since = None;
                            blocked = Duration::ZERO;
                        }
                        stopping = blocked >= watch || Instant::now() >= deadline;
                    }
                    if stopping {
                        // The thread may be between its check of `stop` and KVM_RUN, where
                        // the signal does nothing, so it is sent until the thread answers.
                        // The thread may also have ended since the timeout.
                        stop.store(true, Ordering::SeqCst);
                        let _ = thread.kill(signal);
                    }
                }
            }
        }
        let (vcpu, mut ran) = thread.join().expect("the vCPU thread panicked");
        if let Ran::StillInKvmRun { blocked: seen, .. } = &mut ran {
            *seen = blocked;
        }
        (vcpu, ran)
    }

    // The run ended with the vCPU thread asleep in KVM_RUN for BLOCK_WAIT. A thread that
    // was never scheduled, and a vCPU that spins in the kernel, fail this after RUN_WAIT.
    fn assert_blocked(ran: Ran, what: &str) {
        match ran {
            Ran::StillInKvmRun { blocked, cpu } => assert!(
                blocked >= BLOCK_WAIT,
                "{what}: KVM_RUN was not seen blocked for {BLOCK_WAIT:?} within {RUN_WAIT:?}: its \
                 thread was last asleep for {blocked:?} and used {cpu:?} of CPU"
            ),
            ran => panic!("{what}: KVM_RUN did not block: {ran:?}"),
        }
    }

    // Saves the guest of `guest_with_vcpu_stopped_before_hlt` with a paravirtual kick
    // pending for every vCPU, restores it into a new VM with `restore_kvm_state`, and runs
    // the restored `waiter` and then the source's. Returns how each run ended.
    fn restore_a_vcpu_stopped_before_its_hlt(
        vcpu_count: u8,
        waiter: usize,
        async_pf: bool,
        x2apic: bool,
    ) -> (Ran, Ran) {
        let (vm, mut vcpus) =
            guest_with_vcpu_stopped_before_hlt(vcpu_count, waiter, async_pf, x2apic);
        let save = |vcpus: &[KvmVcpu]| -> Vec<VcpuState> {
            vcpus
                .iter()
                .map(|vcpu| vcpu.save_state().unwrap())
                .collect()
        };

        // The kick of a lock holder's KVM_HC_KICK_CPU, delivered the same way.
        let kicked = vm.kick_runnable_vcpus(&save(&vcpus));
        assert_eq!(kicked, Ok(usize::from(vcpu_count)));

        // KVM reports runnable vCPUs and nothing of the kick.
        let vcpu_states = save(&vcpus);
        for (index, state) in vcpu_states.iter().enumerate() {
            assert_eq!(state.mp_state.mp_state, KVM_MP_STATE_RUNNABLE);
            assert_eq!(state.sregs.apic_base & APIC_BASE_X2APIC != 0, x2apic);
            // The kick goes to the vCPU's own APIC id, which is its index.
            assert_eq!(pv_kick_target(state), Some(u8::try_from(index).unwrap()));
        }
        assert_eq!(async_pf_is_enabled(&vcpu_states[waiter]), async_pf);
        let vm_state = vm.save_state().unwrap();

        let (restored_vm, mut restored_vcpus) = guest_to_restore(&vm, &vcpu_states);
        restored_vm
            .restore_kvm_state(
                &mut restored_vcpus.iter_mut().collect::<Vec<_>>(),
                &vcpu_states,
                &vm_state,
                false,
                false,
            )
            .unwrap();
        let (_, restored) = run_bounded(restored_vcpus.remove(waiter), RUN_WAIT);
        if async_pf {
            // The restore of MSR_KVM_ASYNC_PF_EN queued the completion again, and the
            // restored vCPU's first entry delivered it.
            assert_eq!(page_ready_token(&restored_vm), ASYNC_PF_WAKE_ALL);
        }
        let (_, source) = run_bounded(vcpus.remove(waiter), RUN_WAIT);
        (restored, source)
    }

    // The saved state does not hold the kick, so without the one the restore gives, the
    // restored vCPU halts for ever (test_a_restored_vcpu_blocks_in_its_hlt_without_a_kick).
    // On Linux 6.15 and later this also holds the kick to its place after every vCPU's
    // KVM_SET_MP_STATE: given before, it is cleared and the vCPU halts.
    #[test]
    fn test_restore_kicks_a_vcpu_stopped_before_its_hlt() {
        let (restored, source) = restore_a_vcpu_stopped_before_its_hlt(1, 0, false, false);
        assert_eq!(
            restored,
            Ran::PastHlt,
            "the restored vCPU did not run past its HLT"
        );
        // Saving changed nothing in the source: it still had its kick.
        assert_eq!(
            source,
            Ran::PastHlt,
            "the source vCPU did not run past its HLT"
        );
    }

    // The vCPU that waits for a lock is any CPU of the guest. Here it is the second of two
    // runnable ones, so the kick that lets it past its HLT is the one sent to APIC id 1.
    #[test]
    fn test_restore_kicks_a_second_vcpu_stopped_before_its_hlt() {
        let (restored, source) = restore_a_vcpu_stopped_before_its_hlt(2, 1, false, false);
        assert_eq!(
            restored,
            Ran::PastHlt,
            "the restored second vCPU did not run past its HLT"
        );
        assert_eq!(
            source,
            Ran::PastHlt,
            "the source's second vCPU did not run past its HLT"
        );
    }

    // The same with the local APICs in x2APIC mode, as Linux runs them. KVM_GET_LAPIC gives
    // the id in the xAPIC layout in this mode too, and the kick is addressed with it.
    #[test]
    fn test_restore_kicks_a_vcpu_in_x2apic_mode() {
        let (restored, source) = restore_a_vcpu_stopped_before_its_hlt(2, 1, false, true);
        assert_eq!(
            restored,
            Ran::PastHlt,
            "the restored second vCPU did not run past its HLT in x2APIC mode"
        );
        assert_eq!(
            source,
            Ran::PastHlt,
            "the source's second vCPU did not run past its HLT in x2APIC mode"
        );
    }

    // The same restore of a vCPU with async page faults on, as a Linux guest
    // has. Restoring MSR_KVM_ASYNC_PF_EN queues a wake-up of every waiter in the guest, and
    // the vCPU's first KVM_RUN completes it through kvm_arch_async_page_present() before it
    // runs an instruction. From Linux 6.15 on that function clears a pending kick unless the
    // host carries the fix of ejc3/fcvm#2130. On a host without it this test fails, and so
    // does the restore of any such guest caught before its HLT.
    #[test]
    fn test_the_restore_kick_survives_the_page_ready_wakeup_of_the_restore() {
        let (restored, source) = restore_a_vcpu_stopped_before_its_hlt(1, 0, true, false);
        assert_eq!(
            restored,
            Ran::PastHlt,
            "the restored vCPU did not run past its HLT. If \
             test_restore_kicks_a_vcpu_stopped_before_its_hlt passes, the host kernel cleared the \
             kick when it completed the page-ready wake-up the restore queued (Linux 6.15 and \
             later without the fix of ejc3/fcvm#2130)"
        );
        assert_eq!(
            source,
            Ran::PastHlt,
            "the source vCPU did not run past its HLT"
        );
    }

    // The state the first restore test restores, restored without the kick: the vCPU blocks
    // in its HLT, and the kick is what it waits for. The run lasts until the vCPU thread has
    // been asleep in KVM_RUN for BLOCK_WAIT, so a host that schedules the thread late makes
    // the test longer and does not change its result.
    #[test]
    fn test_a_restored_vcpu_blocks_in_its_hlt_without_a_kick() {
        let (vm, vcpus) = guest_stopped_before_hlt(1, false);
        assert_eq!(
            vm.kick_runnable_vcpus(&[vcpus[0].save_state().unwrap()]),
            Ok(1)
        );
        let vcpu_states = [vcpus[0].save_state().unwrap()];
        let vm_state = vm.save_state().unwrap();

        let (restored_vm, mut restored_vcpus) = guest_to_restore(&vm, &vcpu_states);
        restored_vcpus[0].restore_state(&vcpu_states[0]).unwrap();
        restored_vm.restore_state(&vm_state, false).unwrap();
        let (vcpu, ran) = run_bounded(restored_vcpus.remove(0), BLOCK_WAIT);
        assert_blocked(ran, "a vCPU restored without a kick");

        // It is halted now, and KVM reports a halted vCPU as such while it has no kick.
        let halted = vcpu.save_state().unwrap();
        assert_eq!(halted.mp_state.mp_state, KVM_MP_STATE_HALTED);
        assert_eq!(restored_vm.kick_runnable_vcpus(&[halted]), Ok(0));

        // A kick wakes it.
        restored_vm
            .fd()
            .signal_msi(pv_kick_msi(pv_kick_target(&vcpu_states[0]).unwrap()))
            .unwrap();
        let (_, ran) = run_bounded(vcpu, RUN_WAIT);
        assert_eq!(ran, Ran::PastHlt);
    }

    // A vCPU that waits for INIT or SIPI gets no kick. With one recorded KVM takes it for
    // runnable: KVM_RUN of an uninitialized vCPU returns EAGAIN at once, and KVM_RUN of one
    // that received INIT spins in the kernel, where both would block.
    #[test]
    fn test_restore_gives_no_kick_to_a_vcpu_that_waits_for_init_or_sipi() {
        for waiting in [KVM_MP_STATE_UNINITIALIZED, KVM_MP_STATE_INIT_RECEIVED] {
            let (vm, vcpus) = guest_stopped_before_hlt(2, false);
            vcpus[1]
                .fd
                .set_mp_state(kvm_mp_state { mp_state: waiting })
                .unwrap();
            let vcpu_states = [
                vcpus[0].save_state().unwrap(),
                vcpus[1].save_state().unwrap(),
            ];
            assert_eq!(vcpu_states[1].mp_state.mp_state, waiting);
            let vm_state = vm.save_state().unwrap();

            let (restored_vm, mut restored_vcpus) = guest_to_restore(&vm, &vcpu_states);
            restored_vm
                .restore_kvm_state(
                    &mut restored_vcpus.iter_mut().collect::<Vec<_>>(),
                    &vcpu_states,
                    &vm_state,
                    false,
                    false,
                )
                .unwrap();
            let (_, ran) = run_bounded(restored_vcpus.remove(1), BLOCK_WAIT);
            assert_blocked(ran, &format!("a restored vCPU in mp_state {waiting}"));
            // The runnable vCPU of the same VM got its kick.
            let (_, ran) = run_bounded(restored_vcpus.remove(0), RUN_WAIT);
            assert_eq!(ran, Ran::PastHlt);
        }
    }

    // A runnable vCPU whose local APIC is off cannot be kicked, by its guest or by a
    // restore. KVM answers 0 and the restore goes on without the kick. The EPERM answer
    // needs a VM whose APIC map KVM failed to build, which a test cannot make.
    #[test]
    fn test_restore_of_a_vcpu_with_its_local_apic_off_gets_no_kick() {
        let (vm, vcpus) = guest_stopped_before_hlt(1, false);
        let mut sregs = vcpus[0].fd.get_sregs().unwrap();
        // The enable bit of IA32_APIC_BASE.
        sregs.apic_base &= !(1 << 11);
        vcpus[0].fd.set_sregs(&sregs).unwrap();
        let vcpu_states = [vcpus[0].save_state().unwrap()];
        assert_eq!(vcpu_states[0].mp_state.mp_state, KVM_MP_STATE_RUNNABLE);
        let vm_state = vm.save_state().unwrap();

        let (restored_vm, mut restored_vcpus) = guest_to_restore(&vm, &vcpu_states);
        restored_vm
            .restore_kvm_state(
                &mut restored_vcpus.iter_mut().collect::<Vec<_>>(),
                &vcpu_states,
                &vm_state,
                false,
                false,
            )
            .unwrap();
        assert_eq!(restored_vm.kick_runnable_vcpus(&vcpu_states), Ok(0));
    }

    #[test]
    fn test_pv_kick_target_is_a_runnable_vcpu_that_was_offered_the_kick() {
        let state_of = |mp_state, apic_id: u8, kvm_features: u32| {
            let mut state = VcpuState::default();
            state.mp_state.mp_state = mp_state;
            state.lapic.regs[0x23] = i8::from_ne_bytes([apic_id]);
            state.cpuid = CpuId::from_entries(&[kvm_cpuid_entry2 {
                function: KVM_CPUID_FEATURES_LEAF,
                eax: kvm_features,
                ..Default::default()
            }])
            .unwrap();
            state
        };
        let pv_unhalt = 1 << KVM_FEATURE_PV_UNHALT_BIT;

        assert_eq!(
            pv_kick_target(&state_of(KVM_MP_STATE_RUNNABLE, 5, pv_unhalt)),
            Some(5)
        );
        assert_eq!(
            pv_kick_target(&state_of(
                KVM_MP_STATE_RUNNABLE,
                254,
                pv_unhalt | 0x0000_000b
            )),
            Some(254)
        );

        for mp_state in [
            KVM_MP_STATE_UNINITIALIZED,
            KVM_MP_STATE_INIT_RECEIVED,
            KVM_MP_STATE_SIPI_RECEIVED,
            KVM_MP_STATE_HALTED,
        ] {
            assert_eq!(pv_kick_target(&state_of(mp_state, 5, pv_unhalt)), None);
        }
        // The guest was offered other features and not the kick.
        assert_eq!(
            pv_kick_target(&state_of(KVM_MP_STATE_RUNNABLE, 5, 0x0000_000b)),
            None
        );
        // 0xff addresses every local APIC.
        assert_eq!(
            pv_kick_target(&state_of(KVM_MP_STATE_RUNNABLE, 0xff, pv_unhalt)),
            None
        );
    }

    // Remote read delivery to one physical destination, the vector unused.
    #[test]
    fn test_pv_kick_msi_addresses_one_local_apic() {
        let msi = pv_kick_msi(5);
        assert_eq!(msi.address_lo, 0xfee0_5000);
        assert_eq!(msi.address_hi, 0);
        assert_eq!(msi.data, 0x300);
        assert_eq!(msi.flags, 0);
        assert_eq!(pv_kick_msi(254).address_lo, 0xfeef_e000);
    }
}
