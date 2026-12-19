// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocate and map all guest memory before the guest runs.
//!
//! Without this, the first access to each page of guest memory leaves the guest: KVM takes a
//! stage-2 fault, the host allocates and clears a page, and the guest resumes. A guest that
//! touches all of its memory pays one such exit per 4 KiB page wherever the host has no free
//! 2 MiB blocks to answer with. Here the same work is done in the host, in batches, by one
//! thread per vCPU: `madvise(MADV_POPULATE_WRITE)` allocates the pages and, on x86_64,
//! `KVM_PRE_FAULT_MEMORY` enters them in the stage-2 page tables.
//!
//! The order matters. `KVM_PRE_FAULT_MEMORY` acts as a read fault, so on memory with no page
//! it would map the shared zero page read-only and leave every first write to exit.

use std::os::fd::RawFd;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;
use std::{io, thread};

use vm_memory::{Address, GuestMemoryBackend, GuestMemoryRegion};

use crate::logger::{info, warn};
use crate::vstate::memory::{GuestMemoryMmap, GuestRegionType};

/// How much memory a thread takes at a time.
const CHUNK: usize = 64 << 20;

/// What [`prefault`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prefaulted {
    /// Bytes of guest memory that have host pages.
    pub populated: usize,
    /// Bytes of guest memory that are also in the stage-2 page tables.
    pub mapped: usize,
}

/// One piece of guest memory: guest physical address, host address and length.
#[derive(Debug, Clone, Copy)]
pub(super) struct Chunk {
    pub(super) gpa: u64,
    pub(super) host: usize,
    pub(super) len: usize,
}

fn chunks(memory: &GuestMemoryMmap) -> Vec<Chunk> {
    memory
        .iter()
        .filter(|region| region.region_type == GuestRegionType::Dram)
        .flat_map(|region| {
            let gpa = region.start_addr().raw_value();
            let host = region.as_ptr() as usize;
            let len = region.size();
            (0..len).step_by(CHUNK).map(move |offset| Chunk {
                gpa: gpa + offset as u64,
                host: host + offset,
                len: CHUNK.min(len - offset),
            })
        })
        .collect()
}

fn retry_interrupted(mut call: impl FnMut() -> libc::c_int) -> io::Result<()> {
    loop {
        if call() == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Give every page of `len` bytes of guest memory at `host` a writable host page. Its contents do
/// not change.
pub(super) fn populate(host: usize, len: usize) -> io::Result<()> {
    retry_interrupted(|| {
        // SAFETY: the range is guest memory that this process maps for the whole call, and
        // MADV_POPULATE_WRITE changes no contents.
        unsafe { libc::madvise(host as *mut libc::c_void, len, libc::MADV_POPULATE_WRITE) }
    })
}

/// Enter the chunk in the stage-2 page tables.
#[cfg(target_arch = "x86_64")]
pub(super) fn map(vcpu: RawFd, chunk: Chunk) -> io::Result<()> {
    use kvm_bindings::{KVMIO, kvm_pre_fault_memory};
    vmm_sys_util::ioctl_iowr_nr!(KVM_PRE_FAULT_MEMORY, KVMIO, 0xd5, kvm_pre_fault_memory);

    let mut range = kvm_pre_fault_memory {
        gpa: chunk.gpa,
        size: chunk.len as u64,
        ..Default::default()
    };
    // KVM moves the start of the range past what it mapped and can return before the end.
    while range.size > 0 {
        let left = range.size;
        retry_interrupted(|| {
            // SAFETY: `vcpu` is an open vCPU descriptor and `range` is the structure this
            // ioctl reads and writes.
            unsafe { libc::ioctl(vcpu, KVM_PRE_FAULT_MEMORY() as _, &mut range) }
        })?;
        if range.size >= left {
            return Err(io::Error::other("KVM_PRE_FAULT_MEMORY made no progress"));
        }
    }
    Ok(())
}

/// KVM has no such call on this architecture: the first access to a page still exits, but
/// finds its host page.
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn map(_vcpu: RawFd, _chunk: Chunk) -> io::Result<()> {
    Err(io::Error::from_raw_os_error(libc::EOPNOTSUPP))
}

/// Allocate all DRAM of the guest and map it into the guest, with one thread per vCPU.
///
/// The vCPUs must be configured and must not run yet. A failure is logged and is not an error:
/// memory that is not prefaulted is faulted in by the guest, as without this call.
pub fn prefault(memory: &GuestMemoryMmap, vcpus: &[RawFd]) -> Prefaulted {
    let start = Instant::now();
    let chunks = chunks(memory);
    let next = AtomicUsize::new(0);
    let populated = AtomicUsize::new(0);
    let mapped = AtomicUsize::new(0);
    let populating = AtomicBool::new(true);
    let mapping = AtomicBool::new(true);

    let work = |vcpu: RawFd| {
        while populating.load(Ordering::Relaxed) {
            let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            if let Err(err) = populate(chunk.host, chunk.len) {
                if populating.swap(false, Ordering::Relaxed) {
                    warn!("guest memory is not prefaulted any further: MADV_POPULATE_WRITE: {err}");
                }
                break;
            }
            populated.fetch_add(chunk.len, Ordering::Relaxed);
            if !mapping.load(Ordering::Relaxed) {
                continue;
            }
            match map(vcpu, chunk) {
                Ok(()) => {
                    mapped.fetch_add(chunk.len, Ordering::Relaxed);
                }
                Err(err) => {
                    if mapping.swap(false, Ordering::Relaxed) {
                        warn!(
                            "guest memory is allocated but not mapped: KVM_PRE_FAULT_MEMORY: {err}"
                        );
                    }
                }
            }
        }
    };
    thread::scope(|scope| {
        for &vcpu in vcpus {
            let spawned = thread::Builder::new()
                .name("fc_prefault".into())
                .spawn_scoped(scope, move || work(vcpu));
            if let Err(err) = spawned {
                warn!("cannot start a prefault thread: {err}");
                break;
            }
        }
    });

    let done = Prefaulted {
        populated: populated.into_inner(),
        mapped: mapped.into_inner(),
    };
    info!(
        "prefaulted guest memory: {} MiB allocated, {} MiB mapped, {} threads, {} ms",
        done.populated >> 20,
        done.mapped >> 20,
        vcpus.len(),
        start.elapsed().as_millis()
    );
    done
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsRawFd;

    use super::*;
    use crate::utils::mib_to_bytes;
    use crate::vstate::memory::{Bytes, GuestAddress};
    use crate::vstate::vcpu::tests::setup_vcpu;

    fn resident_pages(memory: &GuestMemoryMmap) -> usize {
        memory
            .iter()
            .map(|region| {
                let mut pages = vec![0u8; region.size().div_ceil(4096)];
                // SAFETY: the range is mapped and `pages` has one byte for each of its pages.
                let ret = unsafe {
                    libc::mincore(region.as_ptr().cast(), region.size(), pages.as_mut_ptr())
                };
                assert_eq!(ret, 0);
                pages.iter().filter(|page| **page & 1 == 1).count()
            })
            .sum()
    }

    #[test]
    fn test_prefault_allocates_and_maps_all_memory_and_keeps_its_contents() {
        // Not a multiple of CHUNK, so that the last chunk is a short one.
        let size = mib_to_bytes(130);
        let (vm, vcpu) = setup_vcpu(size);
        let memory = vm.guest_memory();
        memory.write_slice(b"kernel", GuestAddress(0x5000)).unwrap();
        assert!(resident_pages(memory) < 16);

        let done = prefault(memory, &[vcpu.kvm_vcpu.fd.as_raw_fd()]);

        assert_eq!(done.populated, size);
        assert_eq!(resident_pages(memory), size / 4096);
        // KVM_CAP_PRE_FAULT_MEMORY
        let can_map = cfg!(target_arch = "x86_64") && vm.kvm().fd.check_extension_raw(236) > 0;
        assert_eq!(done.mapped, if can_map { size } else { 0 });
        let mut contents = [0u8; 6];
        memory
            .read_slice(&mut contents, GuestAddress(0x5000))
            .unwrap();
        assert_eq!(&contents, b"kernel");
    }

    #[test]
    fn test_prefault_allocates_where_kvm_cannot_map() {
        let size = mib_to_bytes(2);
        let (vm, _vcpu) = setup_vcpu(size);
        let not_a_vcpu = std::fs::File::open("/dev/null").unwrap();

        let done = prefault(vm.guest_memory(), &[not_a_vcpu.as_raw_fd()]);

        assert_eq!(
            done,
            Prefaulted {
                populated: size,
                mapped: 0
            }
        );
    }
}
