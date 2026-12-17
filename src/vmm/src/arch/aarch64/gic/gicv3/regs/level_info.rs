// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! The input line of each SPI, which KVM keeps apart from the distributor's registers
//! (KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO, Documentation/virt/kvm/devices/arm-vgic-v3.rst).

use kvm_bindings::{
    KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO, KVM_DEV_ARM_VGIC_LINE_LEVEL_INFO_SHIFT,
    KVM_DEV_ARM_VGIC_V3_MPIDR_MASK, VGIC_LEVEL_INFO_LINE_LEVEL, kvm_device_attr,
};
use kvm_ioctls::DeviceFd;

use crate::arch::aarch64::gic::GicError;
use crate::arch::{GSI_LEGACY_NUM, SPI_START};

/// The INTID of the first interrupt of each 32 the group reports, one per bitmap, over the
/// SPIs the GIC was created with.
fn spi_bases() -> impl Iterator<Item = u32> {
    (SPI_START..SPI_START + GSI_LEGACY_NUM).step_by(32)
}

fn attr(mpidr: u64, base: u32, val: &mut u32) -> kvm_device_attr {
    kvm_device_attr {
        group: KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO,
        // SPIs are reported the same whatever vCPU the MPIDR names, but it must name one.
        #[allow(clippy::cast_sign_loss)] // bit mask
        attr: (mpidr & KVM_DEV_ARM_VGIC_V3_MPIDR_MASK as u64)
            | u64::from(VGIC_LEVEL_INFO_LINE_LEVEL << KVM_DEV_ARM_VGIC_LINE_LEVEL_INFO_SHIFT)
            | u64::from(base),
        addr: val as *mut u32 as u64,
        flags: 0,
    }
}

/// Reads the line of every SPI, one bitmap of 32 interrupts per entry.
pub(crate) fn get_spi_line_levels(fd: &DeviceFd, mpidr: u64) -> Result<Vec<u32>, GicError> {
    spi_bases()
        .map(|base| {
            let mut val = 0;
            // SAFETY: `val` is a u32, the size of the attribute, and lives across the call.
            unsafe { fd.get_device_attr(&mut attr(mpidr, base, &mut val)) }.map_err(|err| {
                GicError::DeviceAttribute(err, false, KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO)
            })?;
            Ok(val)
        })
        .collect()
}

/// Writes the lines `get_spi_line_levels` read. A state with fewer bitmaps (none, from a
/// build that did not save them) leaves the remaining lines low, as a new VM has them.
pub(crate) fn set_spi_line_levels(
    fd: &DeviceFd,
    mpidr: u64,
    levels: &[u32],
) -> Result<(), GicError> {
    for (base, level) in spi_bases().zip(levels) {
        let mut val = *level;
        fd.set_device_attr(&attr(mpidr, base, &mut val))
            .map_err(|err| GicError::DeviceAttribute(err, true, KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO))?;
    }
    Ok(())
}
