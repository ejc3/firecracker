// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Give a restored guest its own copy of the pages it will soon write, before it runs.
//!
//! Where guest memory maps a file privately, the guest's first write to a page leaves the guest,
//! and the vCPU waits while the host copies the page. A list from an earlier restore of the same
//! snapshot names those pages, and here they are copied in batches, by one thread per vCPU.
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
//! says that the guest only reads those pages. They stay the file's, and nothing is done for
//! them yet.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;
use std::{io, thread};

use vm_memory::GuestMemoryRegion;

use crate::arch::host_page_size;
use crate::logger::{info, warn};
use crate::vstate::memory::GuestRegionMmap;
use crate::vstate::prefault::populate;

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

/// What a list names, in bytes of the memory file.
#[derive(Debug, Default, PartialEq, Eq)]
struct PrefaultList {
    /// Offset and length of each run of pages that the guest writes.
    written: Vec<(u64, u64)>,
    /// The length of all runs that it only reads.
    only_read: u64,
}

/// What [`copy_written`] did, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Copied {
    /// Guest memory that is now private to this VM.
    pub copied: usize,
    /// Listed as only read, and left to the guest.
    pub only_read: u64,
    /// Listed as written, but in no region of guest memory.
    pub outside: u64,
}

fn number(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("8 bytes"))
}

fn parse(bytes: &[u8]) -> Result<PrefaultList, PrefaultListError> {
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
    let mut list = PrefaultList::default();
    let mut end = 0;
    for (index, entry) in body.chunks_exact(ENTRY).enumerate() {
        let (marked, length) = (number(&entry[..8]), number(&entry[8..]));
        let offset = marked & !ONLY_READ;
        let is_in_order = offset >= end && length > 0 && (offset | length) & in_page == 0;
        end = offset
            .checked_add(length)
            .filter(|_| is_in_order)
            .ok_or(PrefaultListError::Entry(index))?;
        if marked & ONLY_READ == 0 {
            list.written.push((offset, length));
        } else {
            list.only_read += length;
        }
    }
    Ok(list)
}

fn read(path: &Path, memory: u64) -> Result<PrefaultList, PrefaultListError> {
    let list = parse(&std::fs::read(path)?)?;
    // The entries do not overlap, so this cannot overflow.
    let written = list.written.iter().map(|(_, length)| length).sum();
    if written > memory / MEMORY_FRACTION {
        return Err(PrefaultListError::TooMuch { written, memory });
    }
    Ok(list)
}

/// The host address and length of each part of `runs` that `regions` map, cut into pieces.
fn pieces(regions: &[GuestRegionMmap], runs: &[(u64, u64)]) -> Vec<(usize, usize)> {
    let mut pieces = Vec::with_capacity(runs.len());
    for region in regions {
        let Some(file_offset) = region.file_offset() else {
            continue;
        };
        let start = file_offset.start();
        let end = start + region.len();
        for &(offset, length) in runs {
            let from = offset.max(start);
            let to = (offset + length).min(end);
            if from >= to {
                continue;
            }
            // Both are within the region, whose size is a usize.
            let host = region.as_ptr() as usize + usize::try_from(from - start).unwrap();
            let len = usize::try_from(to - from).unwrap();
            pieces.extend(
                (0..len)
                    .step_by(PIECE)
                    .map(|at| (host + at, PIECE.min(len - at))),
            );
        }
    }
    pieces
}

/// Copies the pages that the list at `path` names as written into `regions`, with `threads`
/// threads. `regions` have to map their file privately. In shared memory there is nothing to
/// copy, and the pages would only be allocated.
///
/// Where a userfaultfd handler still watches the memory, a thread waits until the handler has
/// answered or has given the memory to the kernel, as the guest would.
///
/// # Errors
///
/// When the list is not used at all. A copy that the kernel refuses is logged and ends the
/// copying, and what was copied until then is returned.
pub fn copy_written(
    regions: &[GuestRegionMmap],
    path: &Path,
    threads: usize,
) -> Result<Copied, PrefaultListError> {
    let started = Instant::now();
    let list = read(path, regions.iter().map(|region| region.len()).sum())?;
    let pieces = pieces(regions, &list.written);
    let next = AtomicUsize::new(0);
    let copied = AtomicUsize::new(0);
    let is_copying = AtomicBool::new(true);

    let work = || {
        while is_copying.load(Ordering::Relaxed) {
            let from = next.fetch_add(BATCH, Ordering::Relaxed);
            let Some(batch) = pieces.get(from..pieces.len().min(from + BATCH)) else {
                break;
            };
            if batch.is_empty() {
                break;
            }
            for &(host, len) in batch {
                if let Err(err) = populate(host, len) {
                    if is_copying.swap(false, Ordering::Relaxed) {
                        warn!("the prefault list is not copied any further: {err}");
                    }
                    return;
                }
                copied.fetch_add(len, Ordering::Relaxed);
            }
        }
    };
    thread::scope(|scope| {
        for _ in 0..threads {
            let spawned = thread::Builder::new()
                .name("fc_prefault".into())
                .spawn_scoped(scope, work);
            if let Err(err) = spawned {
                warn!("cannot start a prefault thread: {err}");
                break;
            }
        }
    });

    let listed: usize = pieces.iter().map(|(_, len)| len).sum();
    let written: u64 = list.written.iter().map(|(_, length)| length).sum();
    let done = Copied {
        copied: copied.into_inner(),
        only_read: list.only_read,
        outside: written - listed as u64,
    };
    info!(
        "prefault list: copied {} of {} KiB in {} runs, {} threads, {} ms; {} KiB are only read, \
         {} KiB are outside guest memory",
        done.copied >> 10,
        written >> 10,
        list.written.len(),
        threads,
        started.elapsed().as_millis(),
        done.only_read >> 10,
        done.outside >> 10
    );
    Ok(done)
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::os::unix::fs::FileExt;

    use vm_memory::GuestAddress;
    use vmm_sys_util::tempfile::TempFile;

    use super::*;
    use crate::vmm_config::machine_config::HugePageConfig;
    use crate::vstate::memory::snapshot_file;

    /// A list of `entries`: first page, number of pages, and whether the guest writes to them.
    fn list(entries: &[(u64, u64, bool)]) -> Vec<u8> {
        let page = host_page_size() as u64;
        let mut bytes = [&MAGIC[..], &[7; 32], &(entries.len() as u64).to_le_bytes()].concat();
        for &(first, pages, is_written) in entries {
            bytes.extend((first * page | u64::from(!is_written)).to_le_bytes());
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
    ) -> Result<Copied, PrefaultListError> {
        let file = TempFile::new().unwrap();
        file.as_file().write_all_at(bytes, 0).unwrap();
        copy_written(regions, file.as_path(), threads)
    }

    /// The numbers of the pages in `regions` that are private to this process.
    fn own_pages(regions: &[GuestRegionMmap]) -> Vec<u64> {
        let page = host_page_size() as u64;
        let pagemap = File::open("/proc/self/pagemap").unwrap();
        let mut own = Vec::new();
        for region in regions {
            for index in 0..region.len() / page {
                let mut entry = [0; 8];
                let at = (region.as_ptr() as u64 / page + index) * 8;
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
            Copied {
                copied: 6 * page,
                only_read: 5 * page as u64,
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
        assert_eq!(copied.copied, expected.len() * host_page_size());
        assert_eq!(own_pages(&regions), expected);
    }

    #[test]
    fn test_pages_outside_guest_memory_are_skipped() {
        let page = host_page_size();
        let (regions, _file) = memory(16);

        let copied = copy(&regions, &list(&[(15, 3, true), (1 << 30, 1, true)]), 1).unwrap();

        assert_eq!(copied.copied, page);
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

        assert_eq!(copied.copied, page);
        assert_eq!(own_pages(&regions), [1]);
    }
}
