// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! The CPU features a guest may see, whatever the host kernel offers.
//!
//! A guest keeps what it found in CPUID at boot, and so does a snapshot of it. A feature that a
//! newer KVM offers then keeps the snapshot from starting on an older one: with SHSTK in CPUID,
//! which KVM of Linux 7.1 offers, a guest kernel sets `IA32_XSS`, and KVM of Linux 6.16 refuses that
//! MSR's value. So a guest gets the features that KVM of [Linux 6.16][caps] offers and no later
//! one, and a snapshot starts on hosts with either kernel. The host CPU still has to have the
//! features.
//!
//! [caps]: https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/tree/arch/x86/kvm/cpuid.c?h=v6.16.1

use crate::cpu_config::x86_64::cpuid::{Cpuid, CpuidKey, CpuidTrait};

const ALL: u32 = u32::MAX;

/// Leaf, subleaf, and the bits of EAX, EBX, ECX and EDX that a guest may see. The leaves are those
/// in which KVM reports features. [`ALL`] is for a register that reports something else.
const BASELINE: [(u32, u32, [u32; 4]); 11] = [
    // Structured extended features. Without SHSTK (ECX[7]) and IBT (EDX[20]).
    (0x7, 0, [ALL, 0xffbf_6fff, 0x5b41_5f7e, 0xbfc1_451c]),
    // Without LKGS (EAX[18]), MOVRS (EAX[31]) and MSR_IMM (ECX[5]).
    (0x7, 1, [0x04a8_1cb7, 0, 0, 0x0008_4530]),
    (0x7, 2, [0, 0, 0, 0x3f]),
    // User state components (XCR0): x87 to AVX-512, PKRU and AMX.
    (0xd, 0, [0x0006_02ff, ALL, ALL, 0]),
    // Supervisor state components (`IA32_XSS`): none. EBX is a size.
    (0xd, 1, [0x1f, ALL, 0, 0]),
    // AMX features beyond those of leaf 0x7.
    (0x1e, 1, [0, 0, 0, 0]),
    // AVX10 features beyond those of its version.
    (0x24, 1, [0, 0, 0, 0]),
    // AMD's speculation controls. Without EFER_LMSLE_MBZ (EBX[20]). The other registers are sizes.
    (0x8000_0008, 0, [ALL, 0x570a_d205, ALL, ALL]),
    // SVM features. EAX and EBX are the revision and the number of ASIDs.
    (0x8000_000a, 0, [ALL, ALL, 0, 0x1201_947b]),
    // Without AVX512_BMM (EAX[23]) and ERAPS (EAX[24]), whose size is in EBX.
    (0x8000_0021, 0, [0x7810_0367, 0, 0x6, 0]),
    (0x8000_0022, 0, [0x1, ALL, 0, 0]),
];

/// Clears every feature that is not in the [`BASELINE`]. A leaf that `cpuid` lacks stays absent.
pub fn apply_baseline(cpuid: &mut Cpuid) {
    for (leaf, subleaf, [eax, ebx, ecx, edx]) in BASELINE {
        if let Some(entry) = cpuid.get_mut(&CpuidKey::subleaf(leaf, subleaf)) {
            entry.result.eax &= eax;
            entry.result.ebx &= ebx;
            entry.result.ecx &= ecx;
            entry.result.edx &= edx;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::cpu_config::x86_64::cpuid::{AmdCpuid, CpuidEntry, CpuidRegisters, KvmCpuidFlags};

    /// What a KVM newer than the baseline adds is gone, what the baseline has stays, and no leaf
    /// is made up.
    #[test]
    fn a_feature_of_a_newer_kvm_is_hidden() {
        let entry = |leaf, subleaf, [eax, ebx, ecx, edx]: [u32; 4]| {
            (
                CpuidKey::subleaf(leaf, subleaf),
                CpuidEntry {
                    flags: KvmCpuidFlags::SIGNIFICANT_INDEX,
                    result: CpuidRegisters { eax, ebx, ecx, edx },
                },
            )
        };
        let (ospke, shstk, vaes) = (1 << 4, 1 << 7, 1 << 9);
        let (fsrm, ibt) = (1 << 4, 1 << 20);
        let (cet_user, cet_kernel) = (1 << 11, 1 << 12);
        let (autoibrs, eraps) = (1 << 8, 1 << 24);
        let mut cpuid = Cpuid::Amd(AmdCpuid(BTreeMap::from([
            entry(0x7, 0, [1, 1, ospke | shstk | vaes, fsrm | ibt]),
            entry(0xd, 1, [0xf, 2440, cet_user | cet_kernel, 0]),
            entry(0x8000_0021, 0, [autoibrs | eraps, 0x40_0000, 0, 0]),
            entry(0x4000_0000, 0, [1, 2, 3, 4]),
        ])));

        apply_baseline(&mut cpuid);

        let expected = Cpuid::Amd(AmdCpuid(BTreeMap::from([
            entry(0x7, 0, [1, 1, ospke | vaes, fsrm]),
            entry(0xd, 1, [0xf, 2440, 0, 0]),
            entry(0x8000_0021, 0, [autoibrs, 0, 0, 0]),
            entry(0x4000_0000, 0, [1, 2, 3, 4]),
        ])));
        assert_eq!(cpuid, expected);
    }
}
