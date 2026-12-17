// Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt::Debug;
use std::iter::StepBy;
use std::ops::Range;

use kvm_bindings::kvm_device_attr;
use kvm_ioctls::DeviceFd;
use serde::{Deserialize, Serialize};

use crate::arch::aarch64::gic::GicError;
use crate::arch::aarch64::gic::gicv3::regs::its_regs::ItsRegisterState;

#[derive(Debug, Serialize, Deserialize)]
pub struct GicRegState<T> {
    pub(crate) chunks: Vec<T>,
}

/// Structure for serializing the state of the Vgic ICC regs
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct VgicSysRegsState {
    pub main_icc_regs: Vec<GicRegState<u64>>,
    pub ap_icc_regs: Vec<Option<GicRegState<u64>>>,
    /// ICH_HCR_EL2, ICH_VMCR_EL2 and ICH_LR0_EL2 to ICH_LR15_EL2 of a vCPU with a virtual EL2
    /// (GICv3), in that order. Empty for any other vCPU.
    pub main_ich_regs: Vec<GicRegState<u64>>,
    /// ICH_AP0R0_EL2 to ICH_AP0R3_EL2 and then ICH_AP1R0_EL2 to ICH_AP1R3_EL2 of such a vCPU,
    /// `None` where the host's priority bits leave the register out. Empty for any other vCPU.
    pub ap_ich_regs: Vec<Option<GicRegState<u64>>>,
}

/// Structure used for serializing the state of the GIC registers.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct GicState {
    /// The state of the distributor registers.
    pub dist: Vec<GicRegState<u32>>,
    /// The state of the vcpu interfaces.
    pub gic_vcpu_states: Vec<GicVcpuState>,
    /// The state of the ITS device. Only present with GICv3.
    pub its_state: Option<ItsRegisterState>,
    /// The input line of every SPI (KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO), one bitmap of 32
    /// interrupts per entry from the first SPI. GICv3 only; empty with GICv2. A user read of
    /// GICD_ISPENDR returns the latch alone, so without these a level-triggered interrupt
    /// that is asserted and not yet acknowledged at the save is not pending after the
    /// restore.
    pub spi_line_levels: Vec<u32>,
}

impl GicState {
    /// Whether this state holds the ICH_*_EL2 registers of every vCPU that `has_el2` marks, in
    /// vCPU order: a vCPU with a virtual EL2 has them, and a vGIC that does not expose them
    /// saves none.
    pub fn holds_ich_regs_where(&self, has_el2: &[bool]) -> bool {
        has_el2
            .iter()
            .zip(&self.gic_vcpu_states)
            .all(|(has_el2, vcpu)| !has_el2 || !vcpu.icc.main_ich_regs.is_empty())
    }
}

/// Structure used for serializing the state of the GIC registers for a specific vCPU.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct GicVcpuState {
    pub rdist: Vec<GicRegState<u32>>,
    pub icc: VgicSysRegsState,
}

pub(crate) trait MmioReg {
    fn range(&self) -> Range<u64>;

    fn iter<T>(&self) -> StepBy<Range<u64>>
    where
        Self: Sized,
    {
        self.range().step_by(std::mem::size_of::<T>())
    }
}

pub(crate) trait VgicRegEngine {
    type Reg: MmioReg;
    type RegChunk: Clone + Default + std::ops::Not<Output = Self::RegChunk>;

    fn group() -> u32;

    /// Whether `reg` is one of the registers whose write clears the bits written as 1
    /// (GICD_ICENABLERn, GICD_ICACTIVERn and their redistributor forms). A read of one
    /// returns the state it clears, the same value its set-register reads.
    fn clears_on_write(_reg: &Self::Reg) -> bool {
        false
    }

    fn mpidr_mask() -> u64 {
        0
    }

    fn kvm_device_attr(offset: u64, val: &mut Self::RegChunk, mpidr: u64) -> kvm_device_attr {
        kvm_device_attr {
            group: Self::group(),
            attr: (mpidr & Self::mpidr_mask()) | offset,
            addr: val as *mut Self::RegChunk as u64,
            flags: 0,
        }
    }

    #[inline]
    fn get_reg_data(
        fd: &DeviceFd,
        reg: &Self::Reg,
        mpidr: u64,
    ) -> Result<GicRegState<Self::RegChunk>, GicError>
    where
        Self: Sized,
    {
        let mut data = Vec::with_capacity(reg.iter::<Self::RegChunk>().count());
        for offset in reg.iter::<Self::RegChunk>() {
            let mut val = Self::RegChunk::default();
            // SAFETY: `val` is a mutable memory location sized correctly for the attribute we're
            // requesting
            unsafe {
                fd.get_device_attr(&mut Self::kvm_device_attr(offset, &mut val, mpidr))
                    .map_err(|err| GicError::DeviceAttribute(err, false, Self::group()))?;
            }
            data.push(val);
        }

        Ok(GicRegState { chunks: data })
    }

    fn get_regs_data(
        fd: &DeviceFd,
        regs: Box<dyn Iterator<Item = &Self::Reg>>,
        mpidr: u64,
    ) -> Result<Vec<GicRegState<Self::RegChunk>>, GicError>
    where
        Self: Sized,
    {
        let mut data = Vec::new();
        for reg in regs {
            data.push(Self::get_reg_data(fd, reg, mpidr)?);
        }

        Ok(data)
    }

    #[inline]
    fn set_reg_data(
        fd: &DeviceFd,
        reg: &Self::Reg,
        data: &GicRegState<Self::RegChunk>,
        mpidr: u64,
    ) -> Result<(), GicError>
    where
        Self: Sized,
    {
        // The saved value of a clear-register is the state to end up with, so what has to be
        // written is its complement: that clears every bit the saved state does not have.
        // Writing the saved value itself clears the bits the set-register then sets again,
        // and leaves set every bit the new VM started with that the saved state has clear.
        let complement = Self::clears_on_write(reg);
        for (offset, val) in reg.iter::<Self::RegChunk>().zip(&data.chunks) {
            let mut val = if complement {
                !val.clone()
            } else {
                val.clone()
            };
            fd.set_device_attr(&Self::kvm_device_attr(offset, &mut val, mpidr))
                .map_err(|err| GicError::DeviceAttribute(err, true, Self::group()))?;
        }

        Ok(())
    }

    fn set_regs_data(
        fd: &DeviceFd,
        regs: Box<dyn Iterator<Item = &Self::Reg>>,
        data: &[GicRegState<Self::RegChunk>],
        mpidr: u64,
    ) -> Result<(), GicError>
    where
        Self: Sized,
    {
        for (reg, reg_data) in regs.zip(data) {
            Self::set_reg_data(fd, reg, reg_data, mpidr)?;
        }

        Ok(())
    }
}

/// Structure representing a simple register.
#[derive(PartialEq)]
pub(crate) struct SimpleReg {
    /// The offset from the component address. The register is memory mapped here.
    offset: u64,
    /// Size in bytes.
    size: u16,
}

impl SimpleReg {
    pub const fn new(offset: u64, size: u16) -> SimpleReg {
        SimpleReg { offset, size }
    }
}

impl MmioReg for SimpleReg {
    fn range(&self) -> Range<u64> {
        self.offset..self.offset + u64::from(self.size)
    }
}

#[cfg(test)]
mod ich_tests {
    use super::*;

    #[test]
    fn test_a_vcpu_with_a_virtual_el2_must_have_its_ich_regs_in_the_state() {
        // Two vCPUs' interface states, neither with an ICH_*_EL2 register.
        let mut gic = GicState {
            gic_vcpu_states: vec![GicVcpuState::default(), GicVcpuState::default()],
            ..Default::default()
        };
        assert!(gic.holds_ich_regs_where(&[false, false]));
        assert!(!gic.holds_ich_regs_where(&[false, true]));
        gic.gic_vcpu_states[1]
            .icc
            .main_ich_regs
            .push(GicRegState { chunks: vec![0] });
        assert!(gic.holds_ich_regs_where(&[false, true]));
        assert!(!gic.holds_ich_regs_where(&[true, true]));
    }
}
