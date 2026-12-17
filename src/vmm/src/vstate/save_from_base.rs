// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Save the memory of a restored VM as a whole new file, in file order, without asking for the
//! pages it never touched.
//!
//! A VM restored through userfaultfd holds in memory only the pages it has touched. A Full
//! snapshot of it reads every other page as well, which faults, and the memory server answers
//! one page at a time while the VM is paused. The bytes of those pages are the ones in the
//! memory file the VM was restored from, the base. Here each piece of the new file is put
//! together from guest memory where a page is there and from the base where it is not, and
//! written with one direct write per run of data, by a few threads.
//!
//! A Diff over a clone of the base writes only the pages that are there. They lie in many short
//! runs, and a copy-on-write filesystem pays for each run: 2 million runs of a 96 GiB web server
//! took it 119 s, and as many writes into a new file had not finished after 404 s.
//!
//! A page that a discard emptied (a balloon, memory unplug) is as absent as one that was never
//! touched and reads as zeros, not as the base's bytes. The caller refuses such a VM.

use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::{io, thread};

use vm_memory::{GuestMemoryBackend, VolatileMemory};

use crate::arch::host_page_size;
use crate::logger::warn;
use crate::utils::usize_to_u64;
use crate::vstate::memory::{
    DUMP_CHUNK, DumpScratch, GuestMemoryMmap, HOLE_GRANULE, MIN_HOLE, MemoryError,
};

/// How much memory a thread puts together and writes at a time.
const PIECE: usize = 2 * DUMP_CHUNK;

/// More threads wait for the disk without adding to what it takes: 8 wrote 68 GiB in 22 s.
const THREADS: usize = 8;

/// Two runs of absent pages with this many bytes or fewer between them are one read of the base.
const JOIN_READS: usize = 64 * 1024;

/// Direct writes need memory, offset and length at multiples of this.
const ALIGN: usize = 4096;

/// What a save from a base took from where, in bytes of guest memory.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SavedFromBase {
    /// Pages that were in guest memory or swapped out.
    pub from_memory: usize,
    /// Pages that were not, whose bytes are the base's.
    pub from_base: usize,
    /// Zeros left as holes.
    pub holes: usize,
}

/// A buffer of [`PIECE`] bytes whose address is a multiple of [`ALIGN`].
struct Aligned {
    bytes: Vec<u8>,
    start: usize,
}

impl Aligned {
    fn new() -> Self {
        let bytes = vec![0; PIECE + ALIGN];
        let start = bytes.as_ptr().align_offset(ALIGN);
        Self { bytes, start }
    }

    fn get(&mut self) -> &mut [u8] {
        &mut self.bytes[self.start..self.start + PIECE]
    }
}

/// Write all of `memory` to the file at `path`, which has its final length and holds no data,
/// taking absent pages from `base`. Both files hold the regions one after another, as every memory
/// file does.
pub fn save_from_base(
    memory: &GuestMemoryMmap,
    path: &Path,
    base: &File,
) -> Result<SavedFromBase, MemoryError> {
    // Region, offset in the region, length, and offset in the file.
    let mut pieces = Vec::new();
    let mut file_offset = 0;
    for region in memory.iter() {
        let size = region.size();
        for start in (0..size).step_by(PIECE) {
            pieces.push((region, start, PIECE.min(size - start), file_offset + start));
        }
        file_offset += size;
    }

    let out = Output::open(path).map_err(write_error)?;
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let work = || {
        let mut scratch = DumpScratch::default();
        let mut buffer = Aligned::new();
        let mut saved = SavedFromBase::default();
        while !stop.load(Ordering::Relaxed) {
            let Some(&(region, start, len, offset)) =
                pieces.get(next.fetch_add(1, Ordering::Relaxed))
            else {
                break;
            };
            let bytes = &mut buffer.get()[..len];
            let result = region
                .as_volatile_slice()
                .subslice(start, len)
                .map_err(MemoryError::from)
                .and_then(|piece| gather(&piece, offset, base, bytes, &mut scratch, &mut saved))
                .and_then(|()| out.write(bytes, offset, &mut saved).map_err(write_error));
            if let Err(err) = result {
                stop.store(true, Ordering::Relaxed);
                return Err(err);
            }
        }
        Ok(saved)
    };
    thread::scope(|scope| {
        let mut threads = Vec::new();
        for _ in 1..THREADS.min(pieces.len()) {
            match thread::Builder::new()
                .name("fc_save".into())
                .spawn_scoped(scope, work)
            {
                Ok(thread) => threads.push(thread),
                // This thread takes every piece that no other one does.
                Err(err) => {
                    warn!(
                        "a memory save goes on with {} threads: {err}",
                        threads.len() + 1
                    );
                    break;
                }
            }
        }
        let mut total = work();
        for thread in threads {
            let part = thread.join().expect("a memory save thread panicked");
            total = match (total, part) {
                (Ok(total), Ok(part)) => Ok(SavedFromBase {
                    from_memory: total.from_memory + part.from_memory,
                    from_base: total.from_base + part.from_base,
                    holes: total.holes + part.holes,
                }),
                (Err(err), _) | (_, Err(err)) => Err(err),
            };
        }
        total
    })
}

fn write_error(err: io::Error) -> MemoryError {
    MemoryError::WriteMemory(vm_memory::GuestMemoryError::IOError(err))
}

/// The guest's bytes of `piece`, at `offset` of the memory file, into `bytes`.
fn gather<B: vm_memory::bitmap::BitmapSlice>(
    piece: &vm_memory::VolatileSlice<'_, B>,
    offset: usize,
    base: &File,
    bytes: &mut [u8],
    scratch: &mut DumpScratch,
    saved: &mut SavedFromBase,
) -> Result<(), MemoryError> {
    let page_size = host_page_size();
    let host = piece.ptr_guard().as_ptr() as usize;
    let mut here = Vec::with_capacity(bytes.len() / page_size);
    for chunk in (0..bytes.len()).step_by(DUMP_CHUNK) {
        let count = DUMP_CHUNK.min(bytes.len() - chunk) / page_size;
        // Where the entries cannot be read, every page counts as there and is read. That asks
        // the memory server for the absent ones, so it is slow and right.
        let entries = scratch.mapped(host + chunk, count, page_size);
        here.extend((0..count).map(|page| entries[page / 64] & (1 << (page % 64)) != 0));
    }

    // The base first: a read may cover pages that are there, whose bytes then go over it.
    let mut read: Option<(usize, usize)> = None;
    let mut fill = |(start, end): (usize, usize)| {
        base.read_exact_at(&mut bytes[start..end], usize_to_u64(offset + start))
            .map_err(MemoryError::ReadBase)
    };
    for (page, _) in here.iter().enumerate().filter(|(_, here)| !**here) {
        let start = page * page_size;
        saved.from_base += page_size;
        read = match read {
            Some((from, to)) if start - to <= JOIN_READS => Some((from, start + page_size)),
            Some(run) => {
                fill(run)?;
                Some((start, start + page_size))
            }
            None => Some((start, start + page_size)),
        };
    }
    if let Some(run) = read {
        fill(run)?;
    }

    let mut page = 0;
    while page < here.len() {
        let run = here[page..]
            .iter()
            .take_while(|h| **h == here[page])
            .count();
        if here[page] {
            let (start, len) = (page * page_size, run * page_size);
            piece
                .subslice(start, len)?
                .copy_to(&mut bytes[start..start + len]);
            saved.from_memory += len;
        }
        page += run;
    }
    Ok(())
}

/// Whether `granule` is all zeros.
fn is_zero(granule: &[u8]) -> bool {
    let (lines, rest) = granule.as_chunks::<64>();
    let zeros = |bytes: &[u8]| bytes.iter().fold(0, |any, byte| any | byte) == 0;
    lines.iter().all(|line| zeros(line)) && zeros(rest)
}

/// The memory file, open for direct writes where its filesystem has them.
struct Output {
    direct: Option<File>,
    buffered: File,
    direct_works: AtomicBool,
}

impl Output {
    fn open(path: &Path) -> io::Result<Self> {
        let buffered = OpenOptions::new().write(true).open(path)?;
        let direct = OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .ok();
        Ok(Self {
            direct_works: AtomicBool::new(direct.is_some()),
            direct,
            buffered,
        })
    }

    /// Write `bytes` at `offset`, except runs of zeros of at least [`MIN_HOLE`].
    fn write(&self, bytes: &[u8], offset: usize, saved: &mut SavedFromBase) -> io::Result<()> {
        // The run of data to write next, and the zeros seen since its last page of data.
        let mut data: Option<(usize, usize)> = None;
        for (index, granule) in bytes.chunks(HOLE_GRANULE).enumerate() {
            let start = index * HOLE_GRANULE;
            if is_zero(granule) {
                continue;
            }
            data = match data {
                Some((from, to)) if start - to < MIN_HOLE => Some((from, start + granule.len())),
                Some((from, to)) => {
                    self.put(&bytes[from..to], offset + from)?;
                    saved.holes += start - to;
                    Some((start, start + granule.len()))
                }
                None => {
                    // Zeros at the start of a piece are left out whatever their length.
                    saved.holes += start;
                    Some((start, start + granule.len()))
                }
            };
        }
        match data {
            Some((from, to)) => {
                saved.holes += bytes.len() - to;
                self.put(&bytes[from..to], offset + from)
            }
            None => {
                saved.holes += bytes.len();
                Ok(())
            }
        }
    }

    fn put(&self, bytes: &[u8], offset: usize) -> io::Result<()> {
        let aligned = [bytes.as_ptr() as usize, bytes.len(), offset]
            .iter()
            .all(|value| value.is_multiple_of(ALIGN));
        if let Some(direct) = self
            .direct
            .as_ref()
            .filter(|_| aligned && self.direct_works.load(Ordering::Relaxed))
        {
            match direct.write_all_at(bytes, usize_to_u64(offset)) {
                // A filesystem that opens the file for direct writes and then refuses one.
                Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
                    self.direct_works.store(false, Ordering::Relaxed);
                }
                other => return other,
            }
        }
        self.buffered.write_all_at(bytes, usize_to_u64(offset))
    }
}
