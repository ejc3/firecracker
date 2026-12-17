// Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

mod dist_regs;
mod icc_regs;
pub mod its_regs;
mod level_info;
mod redist_regs;

use its_regs::{ItsRegisterState, its_save_tables};
use kvm_ioctls::DeviceFd;

use crate::arch::aarch64::gic::GicError;
use crate::arch::aarch64::gic::regs::{GicState, GicVcpuState};

/// Save the state of the GIC device.
pub fn save_state(
    gic_device: &DeviceFd,
    its_device: &DeviceFd,
    mpidrs: &[u64],
) -> Result<GicState, GicError> {
    // Flush redistributors pending tables to guest RAM.
    super::save_pending_tables(gic_device)?;
    // Flush ITS tables into guest memory.
    its_save_tables(its_device)?;

    let mut vcpu_states = Vec::with_capacity(mpidrs.len());
    for mpidr in mpidrs {
        vcpu_states.push(GicVcpuState {
            rdist: redist_regs::get_redist_regs(gic_device, *mpidr)?,
            icc: icc_regs::get_icc_regs(gic_device, *mpidr)?,
        })
    }

    let spi_line_levels = match mpidrs.first() {
        Some(mpidr) => level_info::get_spi_line_levels(gic_device, *mpidr)?,
        None => Vec::new(),
    };

    let its_state = ItsRegisterState::save(its_device)?;

    Ok(GicState {
        dist: dist_regs::get_dist_regs(gic_device)?,
        gic_vcpu_states: vcpu_states,
        its_state: Some(its_state),
        spi_line_levels,
    })
}

/// Restore the state of the GIC device.
pub fn restore_state(
    gic_device: &DeviceFd,
    its_device: &DeviceFd,
    mpidrs: &[u64],
    state: &GicState,
) -> Result<(), GicError> {
    dist_regs::set_dist_regs(gic_device, &state.dist)?;

    if mpidrs.len() != state.gic_vcpu_states.len() {
        return Err(GicError::InconsistentVcpuCount);
    }
    for (mpidr, vcpu_state) in mpidrs.iter().zip(&state.gic_vcpu_states) {
        redist_regs::set_redist_regs(gic_device, *mpidr, &vcpu_state.rdist)?;
        icc_regs::set_icc_regs(gic_device, *mpidr, &vcpu_state.icc)?;
    }

    state
        .its_state
        .as_ref()
        .ok_or(GicError::MissingItsState)?
        .restore(its_device)?;

    // Last, after the configuration (GICD_ICFGR) and the latches: a line written as asserted
    // queues its interrupt at once.
    if let Some(mpidr) = mpidrs.first() {
        level_info::set_spi_line_levels(gic_device, *mpidr, &state.spi_line_levels)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::undocumented_unsafe_blocks)]

    use kvm_ioctls::Kvm;

    use super::*;
    use crate::arch::aarch64::gic::{GICVersion, create_gic};

    #[test]
    fn test_vm_save_restore_state() {
        let kvm = Kvm::new().unwrap();
        let vm = kvm.create_vm().unwrap();
        let gic = create_gic(&vm, 1, Some(GICVersion::GICV3)).expect("Cannot create gic");
        let gic_fd = gic.device_fd();
        let its_fd = gic.its_fd().unwrap();

        let mpidr = vec![1];
        let res = save_state(gic_fd, its_fd, &mpidr);
        // We will receive an error if trying to call before creating vcpu.
        assert_eq!(
            format!("{:?}", res.unwrap_err()),
            "DeviceAttribute(Error(22), false, 5)"
        );

        let kvm = Kvm::new().unwrap();
        let vm = kvm.create_vm().unwrap();
        let _vcpu = vm.create_vcpu(0).unwrap();
        let gic = create_gic(&vm, 1, Some(GICVersion::GICV3)).expect("Cannot create gic");
        let gic_fd = gic.device_fd();
        let its_fd = gic.its_fd().unwrap();

        let vm_state = save_state(gic_fd, its_fd, &mpidr).unwrap();
        let val: u32 = 0;
        let gicd_statusr_off = 0x0010u64;
        let mut gic_dist_attr = kvm_bindings::kvm_device_attr {
            group: kvm_bindings::KVM_DEV_ARM_VGIC_GRP_DIST_REGS,
            attr: gicd_statusr_off,
            addr: &val as *const u32 as u64,
            flags: 0,
        };
        unsafe {
            gic_fd.get_device_attr(&mut gic_dist_attr).unwrap();
        }

        // The second value from the list of distributor registers is the value of the GICD_STATUSR
        // register. We assert that the one saved in the bitmap is the same with the one we
        // obtain with KVM_GET_DEVICE_ATTR.
        let gicd_statusr = &vm_state.dist[1];

        assert_eq!(gicd_statusr.chunks[0], val);
        assert_eq!(vm_state.dist.len(), 12);
        restore_state(gic_fd, its_fd, &mpidr, &vm_state).unwrap();
        restore_state(gic_fd, its_fd, &[1, 2], &vm_state).unwrap_err();
    }

    /// Reads the input line of SPI `intid` (KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO), which no
    /// register of the distributor shows to userspace: a user read of GICD_ISPENDR returns
    /// the latch alone.
    fn spi_line_level(gic_fd: &DeviceFd, intid: u32) -> bool {
        let base = intid - intid % 32;
        let mut val: u32 = 0;
        let mut attr = kvm_bindings::kvm_device_attr {
            group: kvm_bindings::KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO,
            attr: u64::from(
                (kvm_bindings::VGIC_LEVEL_INFO_LINE_LEVEL
                    << kvm_bindings::KVM_DEV_ARM_VGIC_LINE_LEVEL_INFO_SHIFT)
                    | base,
            ),
            addr: &mut val as *mut u32 as u64,
            flags: 0,
        };
        unsafe {
            gic_fd.get_device_attr(&mut attr).unwrap();
        }
        val & (1 << (intid - base)) != 0
    }

    #[test]
    fn test_a_level_interrupt_asserted_at_the_save_is_asserted_after_the_restore() {
        // KVM_IRQ_LINE's encoding of an SPI: the type in bits 24 to 27, the INTID below.
        const KVM_ARM_IRQ_TYPE_SPI: u32 = 1;
        const KVM_ARM_IRQ_TYPE_SHIFT: u32 = 24;
        // A level-triggered SPI, raised by a device and not yet acknowledged by the guest.
        let intid = crate::arch::SPI_START + 40;
        let mpidrs = [0u64];

        let kvm = Kvm::new().unwrap();
        let source = kvm.create_vm().unwrap();
        let _source_vcpu = source.create_vcpu(0).unwrap();
        let source_gic = create_gic(&source, 1, Some(GICVersion::GICV3)).unwrap();
        // KVM starts every SPI edge-triggered. A guest whose device tree says level writes
        // GICD_ICFGR; this makes the 16 SPIs of `intid`'s register level-triggered.
        let level: u32 = 0;
        source_gic
            .device_fd()
            .set_device_attr(&kvm_bindings::kvm_device_attr {
                group: kvm_bindings::KVM_DEV_ARM_VGIC_GRP_DIST_REGS,
                attr: 0x0C00 + u64::from(intid / 16) * 4,
                addr: &level as *const u32 as u64,
                flags: 0,
            })
            .unwrap();
        source
            .set_irq_line(
                (KVM_ARM_IRQ_TYPE_SPI << KVM_ARM_IRQ_TYPE_SHIFT) | intid,
                true,
            )
            .unwrap();
        assert!(spi_line_level(source_gic.device_fd(), intid));

        let state = save_state(
            source_gic.device_fd(),
            source_gic.its_fd().unwrap(),
            &mpidrs,
        )
        .unwrap();

        let clone = kvm.create_vm().unwrap();
        let _clone_vcpu = clone.create_vcpu(0).unwrap();
        let clone_gic = create_gic(&clone, 1, Some(GICVersion::GICV3)).unwrap();
        restore_state(
            clone_gic.device_fd(),
            clone_gic.its_fd().unwrap(),
            &mpidrs,
            &state,
        )
        .unwrap();

        // Without the line the interrupt is neither latched nor asserted in the clone, and
        // the guest never takes it.
        assert!(
            spi_line_level(clone_gic.device_fd(), intid),
            "SPI {intid} was asserted at the save and is not asserted after the restore"
        );
    }
}
