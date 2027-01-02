// Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

/// Module with the implementation of a Bus that can hold devices.
pub mod bus;
/// Copying guest memory to a snapshot's file while the VM runs.
pub mod copy_ahead;
/// VM interrupts implementation.
pub mod interrupts;
/// Module with Kvm implementation.
pub mod kvm;
/// The pages written since they were last looked at, for a caller that copies memory itself.
pub mod marks;
/// Module with GuestMemory implementation.
pub mod memory;
/// Resolved ranges of guest memory.
pub mod memory_slice;
/// Allocation and mapping of guest memory before the guest runs.
pub mod prefault;
pub mod prefault_list;
/// Resource manager for devices.
pub mod resources;
/// Module for saving the memory of a restored VM with the file it was restored from.
pub mod save_from_base;
/// Module with Vcpu implementation.
pub mod vcpu;
/// Module with Vm implementation.
pub mod vm;
