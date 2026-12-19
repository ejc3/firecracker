// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Give a restored guest its own copy of the pages it will soon write, before it runs.
//!
//! Where guest memory maps a file privately, the guest's first write to a page leaves the guest,
//! and the vCPU waits while the host copies the page. A list from an earlier restore of the same
//! snapshot names those pages, and here they are copied in batches, by one thread per vCPU.
//!
//! The guest's first access to any page leaves the guest too, because KVM has not mapped the page
//! for it yet. On x86_64 KVM can do that beforehand, for the pages that the guest only reads as
//! well. That is a step of its own, after the vCPUs are restored.
//!
//! The list is a hint. Whatever is wrong with it or refused by the kernel is logged, and the
//! guest takes the faults itself. It cannot change what the guest reads: only the kernel makes
//! the copies.
//!
//! # File format
//!
//! All numbers are little-endian.
//!
//! | bytes | what |
//! |---|---|
//! | 0 to 7 | [`MAGIC`], which names the version of the format too |
//! | 8 to 39 | what the caller knows the snapshot by; not read here |
//! | 40 to 47 | the number of entries |
//! | 48 on | the entries: offset in the memory file and length, 8 bytes each |
//!
//! Entries are whole pages, ascending, and do not overlap. The lowest bit of an entry's offset
//! says that the guest only reads those pages. They stay the file's.

use std::os::fd::RawFd;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;
use std::{io, thread};

use vm_memory::{Address, GuestMemoryBackend, GuestMemoryRegion, MemoryRegionAddress};

use crate::arch::host_page_size;
use crate::logger::{info, warn};
use crate::vstate::memory::{GuestMemoryMmap, GuestRegionMmap};
use crate::vstate::prefault::{Chunk, map, populate};

/// The first bytes of a list.
pub const MAGIC: [u8; 8] = *b"FCVMPFL1";
const HEADER: usize = 48;
const ENTRY: usize = 16;
/// Set in the offset of an entry whose pages the guest only reads.
const ONLY_READ: u64 = 1;

/// A list has the guest write to at most 1/MEMORY_FRACTION of its memory: each page that it
/// names so becomes private to this VM, and a foreign list must not copy all of guest memory.
const MEMORY_FRACTION: u64 = 4;
/// How much memory one madvise call copies at most.
const PIECE: usize = 2 << 20;
/// How many pieces a thread takes at a time. Most are a few pages long.
const BATCH: usize = 64;

/// Why a list is not used.
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum PrefaultListError {
    /// cannot read it: {0}
    Read(#[from] io::Error),
    /// it does not begin as a prefault list of this version
    Magic,
    /// {length} bytes do not hold the {entries} entries that it says it has
    Length {
        /// Length of the file.
        length: u64,
        /// Number of entries in its header.
        entries: u64,
    },
    /// entry {0} is not whole pages after the entry before it
    Entry(usize),
    /// it has the guest write to {written} of its {memory} bytes, more than a quarter
    TooMuch {
        /// Bytes that the list names as written.
        written: u64,
        /// Bytes of guest memory.
        memory: u64,
    },
}

/// A run of pages in the memory file, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    offset: u64,
    length: u64,
    /// The guest writes to the pages. Otherwise it only reads them.
    is_written: bool,
}

/// The pages that a restored guest will soon touch.
#[derive(Debug, PartialEq, Eq)]
pub struct PrefaultList(Vec<Run>);

/// What [`PrefaultList::copy_written`] or [`PrefaultList::map`] did, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Filled {
    /// Guest memory that was copied or mapped.
    pub done: usize,
    /// What the list names for it.
    pub listed: u64,
    /// The part of `listed` that is in no region of guest memory.
    pub outside: u64,
}

fn number(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("8 bytes"))
}

fn sum<'a>(runs: impl IntoIterator<Item = &'a Run>) -> u64 {
    runs.into_iter().map(|run| run.length).sum()
}

fn parse(bytes: &[u8]) -> Result<Vec<Run>, PrefaultListError> {
    if bytes.len() < HEADER || bytes[..MAGIC.len()] != MAGIC {
        return Err(PrefaultListError::Magic);
    }
    let (header, body) = bytes.split_at(HEADER);
    let entries = number(&header[40..]);
    if entries.checked_mul(ENTRY as u64) != Some(body.len() as u64) {
        return Err(PrefaultListError::Length {
            length: bytes.len() as u64,
            entries,
        });
    }
    let in_page = host_page_size() as u64 - 1;
    let mut runs = Vec::with_capacity(body.len() / ENTRY);
    let mut end = 0;
    for (index, entry) in body.chunks_exact(ENTRY).enumerate() {
        let (marked, length) = (number(&entry[..8]), number(&entry[8..]));
        let offset = marked & !ONLY_READ;
        let is_in_order = offset >= end && length > 0 && (offset | length) & in_page == 0;
        end = offset
            .checked_add(length)
            .filter(|_| is_in_order)
            .ok_or(PrefaultListError::Entry(index))?;
        runs.push(Run {
            offset,
            length,
            is_written: marked & ONLY_READ == 0,
        });
    }
    Ok(runs)
}

/// The parts of `runs` that `regions` map, cut into pieces.
fn pieces<'a, R: GuestMemoryRegion + 'a>(
    regions: impl Iterator<Item = &'a R>,
    runs: &[Run],
) -> Vec<Chunk> {
    let mut pieces = Vec::with_capacity(runs.len());
    for region in regions {
        let (Some(file_offset), Ok(host)) = (
            region.file_offset(),
            region.get_host_address(MemoryRegionAddress(0)),
        ) else {
            continue;
        };
        let start = file_offset.start();
        let end = start + region.len();
        for run in runs {
            let from = run.offset.max(start);
            let to = (run.offset + run.length).min(end);
            if from >= to {
                continue;
            }
            // Both are within the region, whose size is a usize.
            let within = usize::try_from(from - start).unwrap();
            let len = usize::try_from(to - from).unwrap();
            pieces.extend((0..len).step_by(PIECE).map(|at| Chunk {
                gpa: region.start_addr().raw_value() + (within + at) as u64,
                host: host as usize + within + at,
                len: PIECE.min(len - at),
            }));
        }
    }
    pieces
}

/// Has one thread for each of `workers` do `work` on `pieces`, and returns for how many bytes that
/// was done. The first error is logged as an end of `what`, and no thread goes on after it.
fn in_batches<W: Copy + Send>(
    pieces: &[Chunk],
    workers: impl IntoIterator<Item = W>,
    what: &str,
    work: impl Fn(W, Chunk) -> io::Result<()> + Sync,
) -> usize {
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let is_working = AtomicBool::new(true);
    let run = |worker: W| {
        while is_working.load(Ordering::Relaxed) {
            let from = next.fetch_add(BATCH, Ordering::Relaxed);
            let Some(batch) = pieces.get(from..pieces.len().min(from + BATCH)) else {
                break;
            };
            if batch.is_empty() {
                break;
            }
            for &piece in batch {
                if let Err(err) = work(worker, piece) {
                    if is_working.swap(false, Ordering::Relaxed) {
                        warn!("the prefault list is not {what} any further: {err}");
                    }
                    return;
                }
                done.fetch_add(piece.len, Ordering::Relaxed);
            }
        }
    };
    let run = &run;
    thread::scope(|scope| {
        for worker in workers {
            let spawned = thread::Builder::new()
                .name("fc_prefault".into())
                .spawn_scoped(scope, move || run(worker));
            if let Err(err) = spawned {
                warn!("cannot start a prefault thread: {err}");
                break;
            }
        }
    });
    done.into_inner()
}

impl PrefaultList {
    /// Reads the list at `path`, for a guest with `memory` bytes of memory.
    ///
    /// # Errors
    ///
    /// When no part of the list is to be used.
    pub fn read(path: &Path, memory: u64) -> Result<Self, PrefaultListError> {
        let runs = parse(&std::fs::read(path)?)?;
        // The entries do not overlap, so this cannot overflow.
        let written = sum(runs.iter().filter(|run| run.is_written));
        if written > memory / MEMORY_FRACTION {
            return Err(PrefaultListError::TooMuch { written, memory });
        }
        Ok(Self(runs))
    }

    /// Copies the pages that the list names as written into `regions`, with `threads` threads.
    /// `regions` have to map their file privately. In shared memory there is nothing to copy, and
    /// the pages would only be allocated.
    ///
    /// Where a userfaultfd handler still watches the memory, a thread waits until the handler has
    /// answered or has given the memory to the kernel, as the guest would. A copy that the kernel
    /// refuses is logged and ends the copying.
    pub fn copy_written(&self, regions: &[GuestRegionMmap], threads: usize) -> Filled {
        let written: Vec<Run> = self
            .0
            .iter()
            .filter(|run| run.is_written)
            .copied()
            .collect();
        let pieces = |runs: &[Run]| pieces(regions.iter().map(|region| &**region), runs);
        fill(
            "copied",
            &written,
            pieces,
            (0..threads).map(|_| ()),
            |(), piece| populate(piece.host, piece.len),
        )
    }

    /// Enters all pages of the list in the stage-2 page tables of the guest with `memory`, with
    /// one thread per vCPU. The host has a page for each already or takes it from the memory file,
    /// so no memory becomes private to this VM.
    ///
    /// The vCPUs must be configured and must not run yet, and the written pages must have been
    /// copied: a page of the file is entered read-only, and a write to it still leaves the guest.
    /// The first error is logged and ends the mapping. KVM has the call on x86_64 only.
    pub fn map(&self, memory: &GuestMemoryMmap, vcpus: &[RawFd]) -> Filled {
        let pieces = |runs: &[Run]| pieces(memory.iter(), runs);
        fill("mapped", &self.0, pieces, vcpus.iter().copied(), map)
    }
}

/// Does `work` on the `pieces` of `runs` and logs what came of it.
fn fill<W: Copy + Send>(
    what: &str,
    runs: &[Run],
    pieces: impl Fn(&[Run]) -> Vec<Chunk>,
    workers: impl ExactSizeIterator<Item = W>,
    work: impl Fn(W, Chunk) -> io::Result<()> + Sync,
) -> Filled {
    let started = Instant::now();
    let threads = workers.len();
    let pieces = pieces(runs);
    let listed = sum(runs);
    let filled = Filled {
        done: in_batches(&pieces, workers, what, work),
        listed,
        outside: listed - pieces.iter().map(|piece| piece.len as u64).sum::<u64>(),
    };
    info!(
        "prefault list: {what} {} of {} KiB in {} runs, {} threads, {} ms; {} KiB are outside \
         guest memory",
        filled.done >> 10,
        listed >> 10,
        runs.len(),
        threads,
        started.elapsed().as_millis(),
        filled.outside >> 10
    );
    filled
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;

    use vm_memory::GuestAddress;
    use vmm_sys_util::tempfile::TempFile;

    use super::*;
    use crate::vmm_config::machine_config::HugePageConfig;
    use crate::vstate::memory::snapshot_file;
    use crate::vstate::vm::tests::setup_vm;

    /// A list of `entries`: first page, number of pages, and whether the guest writes to them.
    fn list(entries: &[(u64, u64, bool)]) -> Vec<u8> {
        let page = host_page_size() as u64;
        let mut bytes = [&MAGIC[..], &[7; 32], &(entries.len() as u64).to_le_bytes()].concat();
        for &(first, pages, is_written) in entries {
            bytes.extend(((first * page) | u64::from(!is_written)).to_le_bytes());
            bytes.extend((pages * page).to_le_bytes());
        }
        bytes
    }

    /// `pages` pages of guest memory in two regions that map a file, whose byte in each page is
    /// the page's number.
    fn memory(pages: usize) -> (Vec<GuestRegionMmap>, File) {
        let page = host_page_size();
        let file = TempFile::new().unwrap().into_file();
        file.set_len((pages * page) as u64).unwrap();
        for index in 0..pages {
            let byte = [u8::try_from(index % 251).unwrap()];
            file.write_all_at(&byte, (index * page) as u64).unwrap();
        }
        let first = pages / 2 * page;
        let regions = [
            (GuestAddress(0), first),
            (GuestAddress(1 << 40), pages * page - first),
        ];
        let shared = file.try_clone().unwrap();
        (
            snapshot_file(file, &regions, false, HugePageConfig::None).unwrap(),
            shared,
        )
    }

    fn copy(
        regions: &[GuestRegionMmap],
        bytes: &[u8],
        threads: usize,
    ) -> Result<Filled, PrefaultListError> {
        let memory = regions.iter().map(|region| region.len()).sum();
        Ok(read(bytes, memory)?.copy_written(regions, threads))
    }

    fn read(bytes: &[u8], memory: u64) -> Result<PrefaultList, PrefaultListError> {
        let file = TempFile::new().unwrap();
        file.as_file().write_all_at(bytes, 0).unwrap();
        PrefaultList::read(file.as_path(), memory)
    }

    /// The numbers of the pages in `regions` that are private to this process.
    fn own_pages(regions: &[GuestRegionMmap]) -> Vec<u64> {
        own_pages_of(regions.iter().map(|region| &**region))
    }

    fn own_pages_of<'a, R: GuestMemoryRegion + 'a>(
        regions: impl Iterator<Item = &'a R>,
    ) -> Vec<u64> {
        let page = host_page_size() as u64;
        let pagemap = File::open("/proc/self/pagemap").unwrap();
        let mut own = Vec::new();
        for region in regions {
            for index in 0..region.len() / page {
                let mut entry = [0; 8];
                let host = region.get_host_address(MemoryRegionAddress(0)).unwrap();
                let at = (host as u64 / page + index) * 8;
                pagemap.read_exact_at(&mut entry, at).unwrap();
                let entry = u64::from_ne_bytes(entry);
                // Present, and not a page of a file.
                if entry >> 63 == 1 && entry >> 61 & 1 == 0 {
                    own.push(region.file_offset().unwrap().start() / page + index);
                }
            }
        }
        own
    }

    #[test]
    fn test_written_pages_are_copied_with_the_bytes_of_the_file_and_stay_private() {
        let page = host_page_size();
        let (regions, file) = memory(64);
        // The second run is in both regions.
        let bytes = list(&[(3, 2, true), (8, 4, false), (30, 4, true), (40, 1, false)]);

        let copied = copy(&regions, &bytes, 2).unwrap();

        assert_eq!(
            copied,
            Filled {
                done: 6 * page,
                listed: 6 * page as u64,
                outside: 0
            }
        );
        assert_eq!(own_pages(&regions), [3, 4, 30, 31, 32, 33]);
        for index in 0..64 {
            let region = &regions[index / 32];
            // SAFETY: the page is in the region.
            let host = unsafe { region.as_ptr().add(index % 32 * page) };
            // SAFETY: as above, and nothing else uses the memory.
            unsafe {
                assert_eq!(usize::from(*host), index);
                *host = 0xff;
            }
        }
        // What the guest writes stays its own.
        for index in 0..64 {
            let mut byte = [0];
            file.read_exact_at(&mut byte, (index * page) as u64)
                .unwrap();
            assert_eq!(usize::from(byte[0]), index);
        }
    }

    #[test]
    fn test_all_pieces_of_a_long_list_are_copied() {
        // Runs longer than a piece, and more runs than all threads take at once.
        let pages = 8 * (4 * PIECE / host_page_size());
        let (regions, _file) = memory(pages);
        let long = (PIECE / host_page_size()) as u64 * 5 / 2;
        let mut entries = vec![(0, long, true)];
        entries.extend((0..3 * BATCH as u64).map(|n| (long + 1 + 2 * n, 1, true)));

        let copied = copy(&regions, &list(&entries), 3).unwrap();

        let expected: Vec<u64> = entries
            .iter()
            .flat_map(|&(first, pages, _)| first..first + pages)
            .collect();
        assert_eq!(copied.done, expected.len() * host_page_size());
        assert_eq!(own_pages(&regions), expected);
    }

    #[test]
    fn test_pages_outside_guest_memory_are_skipped() {
        let page = host_page_size();
        let (regions, _file) = memory(16);

        let copied = copy(&regions, &list(&[(15, 3, true), (1 << 30, 1, true)]), 1).unwrap();

        assert_eq!(copied.done, page);
        assert_eq!(copied.outside, 3 * page as u64);
        assert_eq!(own_pages(&regions), [15]);
    }

    #[test]
    fn test_a_list_that_is_not_whole_is_refused_before_anything_is_copied() {
        use PrefaultListError::*;
        let (regions, _file) = memory(16);
        let good = list(&[(1, 1, true), (3, 1, true)]);
        copy(&memory(16).0, &good, 1).unwrap();
        let changed = |at: usize, byte: u8| {
            let mut bytes = good.clone();
            bytes[at] = byte;
            bytes
        };

        let refused = |bytes: &[u8]| copy(&regions, bytes, 1).unwrap_err();
        assert!(matches!(refused(&[]), Magic));
        assert!(matches!(refused(&good[..HEADER - 1]), Magic));
        assert!(matches!(refused(&changed(7, b'2')), Magic));
        assert!(matches!(
            refused(&good[..good.len() - 1]),
            Length { entries: 2, .. }
        ));
        assert!(matches!(
            refused(&changed(40, 3)),
            Length { entries: 3, .. }
        ));
        // A number of entries whose length in bytes wraps to the right one.
        assert!(matches!(refused(&changed(47, 0x10)), Length { .. }));
        // An offset and a length that are not whole pages.
        assert!(matches!(refused(&changed(HEADER, 2)), Entry(0)));
        assert!(matches!(refused(&changed(HEADER + 8, 8)), Entry(0)));
        assert!(matches!(refused(&list(&[(1, 0, true)])), Entry(0)));
        // Not in order, and one that begins in the one before it.
        let entries = [(3, 1, true), (1, 1, false)];
        assert!(matches!(refused(&list(&entries)), Entry(1)));
        let entries = [(1, 2, false), (2, 1, true)];
        assert!(matches!(refused(&list(&entries)), Entry(1)));
        let far = u64::MAX / host_page_size() as u64;
        assert!(matches!(refused(&list(&[(far, 1, true)])), Entry(0)));
        // More than a quarter of guest memory. Pages that are only read do not count.
        assert!(matches!(refused(&list(&[(0, 5, true)])), TooMuch { .. }));
        assert!(own_pages(&regions).is_empty());
        copy(&regions, &list(&[(0, 4, true), (4, 12, false)]), 1).unwrap();
        assert_eq!(own_pages(&regions), [0, 1, 2, 3]);
    }

    #[test]
    fn test_a_copy_that_the_kernel_refuses_ends_the_copying_and_is_no_error() {
        let page = host_page_size();
        let (regions, _file) = memory(16);
        // SAFETY: the page is in the region, and nothing uses it before the test ends.
        let ret = unsafe {
            libc::mprotect(
                regions[0].as_ptr().add(2 * page).cast(),
                page,
                libc::PROT_NONE,
            )
        };
        assert_eq!(ret, 0);

        let entries = [(1, 1, true), (2, 1, true), (3, 1, true)];
        let copied = copy(&regions, &list(&entries), 1).unwrap();

        assert_eq!(copied.done, page);
        assert_eq!(own_pages(&regions), [1]);
    }

    #[test]
    fn test_all_listed_pages_are_mapped_and_the_read_ones_stay_pages_of_the_file() {
        let page = host_page_size();
        let (regions, _file) = memory(64);
        let bytes = list(&[(3, 2, true), (8, 4, false), (30, 4, true), (40, 1, false)]);
        let list = read(&bytes, 64 * page as u64).unwrap();
        list.copy_written(&regions, 1);
        let mut vm = setup_vm();
        vm.register_dram_memory_regions(regions).unwrap();
        let vcpus = vm.create_vcpus(2).unwrap();
        let vcpu_fds: Vec<_> = vcpus
            .iter()
            .map(|vcpu| vcpu.kvm_vcpu.fd.as_raw_fd())
            .collect();

        let mapped = list.map(vm.guest_memory(), &vcpu_fds);

        // KVM_CAP_PRE_FAULT_MEMORY
        let can_map = cfg!(target_arch = "x86_64") && vm.kvm().fd.check_extension_raw(236) > 0;
        assert_eq!(
            mapped,
            Filled {
                done: if can_map { 11 * page } else { 0 },
                listed: 11 * page as u64,
                outside: 0
            }
        );
        let own = own_pages_of(vm.guest_memory().iter());
        assert_eq!(own, [3, 4, 30, 31, 32, 33]);
    }

    #[test]
    fn test_a_mapping_that_kvm_refuses_is_no_error() {
        let (regions, _file) = memory(16);
        let mut vm = setup_vm();
        vm.register_dram_memory_regions(regions).unwrap();
        let not_a_vcpu = File::open("/dev/null").unwrap();
        let list = read(&list(&[(1, 1, false)]), 16 * host_page_size() as u64).unwrap();

        let mapped = list.map(vm.guest_memory(), &[not_a_vcpu.as_raw_fd()]);

        assert_eq!(mapped.done, 0);
    }
}
