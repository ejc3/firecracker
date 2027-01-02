// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Copy guest memory to a snapshot's memory file while the VM runs, so that the snapshot's pause
//! writes only what changed since.
//!
//! The copy goes in rounds. Each round takes the marks of the pages that were written or
//! discarded ([`Marks`]) in a short pause of the vCPUs, and copies those pages while the VM runs.
//! The first round of a Full snapshot copies all memory. When the rounds end, the client pauses
//! the VM and creates the snapshot with the same file, which takes the marks once more and copies
//! those pages.
//!
//! What is copied while the guest writes can be torn or old. It does not matter: every writer
//! marks a page after it wrote it, so a page whose bytes in the file may be behind has a mark that
//! a later copy takes.
//!
//! The marks a job took are the job's until the snapshot is finished. If anything fails before
//! that, they go back to where they came from, so a later snapshot over an older parent is
//! complete. Every change of the job's state happens on the VMM thread. The copying threads read
//! guest memory, write the file and report through an eventfd.

use std::fs::{File, OpenOptions};
use std::io::{self, Seek, SeekFrom};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, PoisonError};
use std::thread;
use std::time::Instant;

use serde::Serialize;
use vm_memory::bitmap::BitmapSlice;
use vm_memory::{
    Address, GuestMemoryBackend, GuestMemoryError, GuestMemoryRegion, MemoryRegionAddress,
    VolatileMemoryError, VolatileSlice, WriteVolatile,
};
use vmm_sys_util::eventfd::EventFd;

use crate::DirtyBitmap;
use crate::arch::host_page_size;
use crate::logger::{info, warn};
use crate::persist::CreateSnapshotError;
use crate::utils::{mib_to_bytes, u64_to_usize, usize_to_u64};
use crate::vmm_config::snapshot::SnapshotType;
use crate::vstate::memory::{
    AbsentPages, CleanGaps, DumpScratch, GuestMemoryExtension, GuestMemoryMmap, GuestMemorySlot,
    GuestRegionMmapExt, GuestRegionType, MemoryError,
};
use crate::vstate::vm::{KvmVm, VmError};

/// Threads that copy.
const THREADS: usize = 4;

/// How much memory a thread copies before it looks whether to stop. At least 64 pages.
const PIECE: usize = mib_to_bytes(4);

/// Rounds at most, for a guest that writes as fast as it is copied.
const MAX_ROUNDS: usize = 5;

/// After a round of this many bytes or fewer the rounds end. The pause writes about as much.
const SMALL_ROUND: u64 = 8 << 20;

/// Errors of the requests for a copy ahead of a snapshot.
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum CopyAheadError {
    /// Cannot copy memory ahead of a snapshot: {0}
    Refused(String),
    /// Cannot stop and restart the vCPUs to take the dirty pages: {0}
    Vcpus(crate::VmmError),
    /// Cannot take the dirty pages: {0}
    Marks(#[from] VmError),
    /// Cannot perform {0} on the memory file: {1}
    File(&'static str, io::Error),
    /// Cannot start a copying thread: {0}
    Thread(io::Error),
}

/// Where a job is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum CopyAheadState {
    /// There is no job.
    None,
    /// A round is being copied.
    Copying,
    /// The rounds ended, and the snapshot can be created.
    Ready,
    /// The job failed. Its marks are back, and the VM can be saved as if it had never been.
    Failed,
}

/// One round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CopyAheadRound {
    /// Bytes written to the memory file.
    pub bytes: u64,
    /// How long the vCPUs were stopped to take the marks the round began with.
    pub pause_us: u64,
    /// How long it took to copy and to flush the file.
    pub copy_us: u64,
}

/// The answer to `GET /snapshot/copy-ahead`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CopyAheadStatus {
    /// Where the job is.
    pub state: CopyAheadState,
    /// The rounds copied so far.
    pub rounds: Vec<CopyAheadRound>,
    /// Why the job failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// The pages written and the pages discarded in some time, one bitmap for each region.
#[derive(Debug, Clone)]
pub(crate) struct Marks {
    pub(super) dirty: DirtyBitmap,
    pub(super) discarded: DirtyBitmap,
}

impl Marks {
    pub(super) fn add(&mut self, other: &Marks) {
        let or = |into: &mut DirtyBitmap, from: &DirtyBitmap| {
            for (into, from) in into.iter_mut().flatten().zip(from.iter().flatten()) {
                *into |= from;
            }
        };
        or(&mut self.dirty, &other.dirty);
        or(&mut self.discarded, &other.discarded);
    }

    pub(super) fn put_back(&self, memory: &GuestMemoryMmap) {
        memory.store_dirty_bitmap(&self.dirty);
        memory.store_discarded(&self.discarded);
    }
}

/// The memory file, apart from `File` so that tests can fail a write and write guest memory in
/// the middle of a copy.
trait MemoryTarget: std::fmt::Debug + Send + Sync {
    fn write_from(&self, data: &VolatileSlice<'_>, offset: u64) -> io::Result<usize>;
    fn punch(&self, offset: u64, len: u64) -> io::Result<()>;
    fn sync(&self) -> io::Result<()>;
}

impl MemoryTarget for File {
    fn write_from(&self, data: &VolatileSlice<'_>, offset: u64) -> io::Result<usize> {
        let offset = i64::try_from(offset).map_err(io::Error::other)?;
        // SAFETY: `data` is valid for reads of its length while its guard lives. The kernel reads
        // it, so that the guest writes it meanwhile is no data race.
        let written = unsafe {
            libc::pwrite(
                self.as_raw_fd(),
                data.ptr_guard().as_ptr().cast(),
                data.len(),
                offset,
            )
        };
        usize::try_from(written).map_err(|_| io::Error::last_os_error())
    }

    fn punch(&self, offset: u64, len: u64) -> io::Result<()> {
        let (start, size) = (
            i64::try_from(offset).map_err(io::Error::other)?,
            i64::try_from(len).map_err(io::Error::other)?,
        );
        // SAFETY: fallocate takes no memory of this process.
        let ret = unsafe {
            libc::fallocate(
                self.as_raw_fd(),
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                start,
                size,
            )
        };
        if ret == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EOPNOTSUPP) {
            return Err(err);
        }
        let zeros = vec![0; u64_to_usize(len.min(1 << 20))];
        let mut done = 0;
        while done < len {
            let part = u64_to_usize((len - done).min(usize_to_u64(zeros.len())));
            self.write_all_at(&zeros[..part], offset + done)?;
            done += usize_to_u64(part);
        }
        Ok(())
    }

    fn sync(&self) -> io::Result<()> {
        self.sync_all()
    }
}

/// A place in the memory file, for the dumps of a [`GuestMemorySlot`].
struct Cursor<'a> {
    target: &'a dyn MemoryTarget,
    offset: u64,
    written: u64,
    /// Whether what the dump moves over is zeros that the file may hold data under.
    punch: bool,
}

impl WriteVolatile for Cursor<'_> {
    fn write_volatile<B: BitmapSlice>(
        &mut self,
        data: &VolatileSlice<B>,
    ) -> Result<usize, VolatileMemoryError> {
        // SAFETY: the same memory as `data`, which outlives it.
        let data = unsafe { VolatileSlice::new(data.ptr_guard_mut().as_ptr(), data.len()) };
        let written = self
            .target
            .write_from(&data, self.offset)
            .map_err(VolatileMemoryError::IOError)?;
        self.offset += usize_to_u64(written);
        self.written += usize_to_u64(written);
        Ok(written)
    }
}

impl Seek for Cursor<'_> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let SeekFrom::Current(len) = to else {
            return Err(io::ErrorKind::Unsupported.into());
        };
        let len = u64::try_from(len).map_err(io::Error::other)?;
        if self.punch && len > 0 {
            self.target.punch(self.offset, len)?;
        }
        self.offset += len;
        Ok(self.offset)
    }
}

/// Which pages a copy writes, and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pages {
    /// All of memory, into a file that holds no data.
    All,
    /// The marked pages, for a Full. A page's bytes are the ones in memory, a page without an
    /// entry is zeros, and long runs of zeros become holes. That needs no look at whether a
    /// write or a discard marked the page.
    MarkedOfFull,
    /// The marked pages, for a Diff: a page that is absent and not discarded has the parent's
    /// bytes and is neither read nor written.
    MarkedOfDiff(CleanGaps),
}

/// A part of a slot that one thread copies.
struct Piece<'a> {
    region: &'a GuestRegionMmapExt,
    slot: u32,
    /// Where it is in its region.
    start: usize,
    len: usize,
    /// Where it is in the memory file.
    offset: u64,
    /// The words of the region's bitmaps for it: dirty pages, and discarded ones.
    marks: (&'a [u64], &'a [u64]),
}

impl Piece<'_> {
    /// Copies the piece and returns the bytes written.
    fn copy(
        &self,
        target: &dyn MemoryTarget,
        pages: Pages,
        scratch: &mut DumpScratch,
    ) -> Result<u64, MemoryError> {
        let page_size = host_page_size();
        let start = usize_to_u64(self.start);
        let memory = GuestMemorySlot {
            slot: self.slot,
            guest_addr: self.region.start_addr().unchecked_add(start),
            slice: self
                .region
                .get_slice(MemoryRegionAddress(start), self.len)
                .map_err(MemoryError::WriteMemory)?,
        };
        // The absent page of a file mapping holds the file's data.
        let absent = match self.region.file_offset() {
            Some(_) => AbsentPages::Read,
            None => AbsentPages::Skip,
        };
        let (dirty, discarded) = self.marks;
        let mut out = Cursor {
            target,
            offset: self.offset,
            written: 0,
            punch: pages == Pages::MarkedOfFull,
        };
        match pages {
            Pages::All => memory.dump_nonzero(&mut out, absent, scratch)?,
            Pages::MarkedOfDiff(gaps) => {
                memory.dump_dirty(&mut out, Some(dirty), discarded, page_size, scratch, gaps)?
            }
            Pages::MarkedOfFull => {
                let count = self.len / page_size;
                let marked = |page: usize| {
                    ((dirty[page / 64] | discarded[page / 64]) >> (page % 64)) & 1 != 0
                };
                let mut page = 0;
                while page < count {
                    let run = (page..count)
                        .take_while(|next| marked(*next) == marked(page))
                        .count();
                    if marked(page) {
                        out.offset = self.offset + usize_to_u64(page * page_size);
                        part_of(&memory, page * page_size, run * page_size)?
                            .dump_nonzero(&mut out, absent, scratch)?;
                    }
                    page += run;
                }
            }
        }
        Ok(out.written)
    }
}

/// `len` bytes of `slot` from `start`, as a slot of its own.
fn part_of<'a>(
    slot: &GuestMemorySlot<'a>,
    start: usize,
    len: usize,
) -> Result<GuestMemorySlot<'a>, MemoryError> {
    Ok(GuestMemorySlot {
        slot: slot.slot,
        guest_addr: slot.guest_addr.unchecked_add(usize_to_u64(start)),
        slice: slot.slice.subslice(start, len)?,
    })
}

/// Copies `pages` of `memory` to `target` with a few threads, this one included, and returns the
/// bytes written. When `stop` is set each thread ends after the piece it copies.
fn copy(
    memory: &GuestMemoryMmap,
    target: &dyn MemoryTarget,
    pages: Pages,
    marks: &Marks,
    stop: &AtomicBool,
) -> Result<u64, MemoryError> {
    let page_size = host_page_size();
    let words = (PIECE / page_size / 64).max(1);
    let mut pieces = Vec::new();
    let mut region_offset = 0;
    for ((region, dirty), discarded) in memory.iter().zip(&marks.dirty).zip(&marks.discarded) {
        for (slot, _) in region.slots() {
            let from = u64_to_usize(slot.guest_addr.unchecked_offset_from(region.start_addr()));
            for start in (from..from + slot.slice.len()).step_by(words * 64 * page_size) {
                let len = (words * 64 * page_size).min(from + slot.slice.len() - start);
                let first = start / page_size / 64;
                let range = first..first + (len / page_size).div_ceil(64);
                let marks = (&dirty[range.clone()], &discarded[range]);
                if pages == Pages::All || marks.0.iter().chain(marks.1).any(|word| *word != 0) {
                    pieces.push(Piece {
                        region,
                        slot: slot.slot,
                        start,
                        len,
                        offset: region_offset + usize_to_u64(start),
                        marks,
                    });
                }
            }
        }
        region_offset += region.len();
    }

    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let written = AtomicU64::new(0);
    let work = || -> Result<(), MemoryError> {
        let mut scratch = DumpScratch::default();
        while !stop.load(Ordering::Relaxed) && !failed.load(Ordering::Relaxed) {
            let Some(piece) = pieces.get(next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            let bytes = piece
                .copy(target, pages, &mut scratch)
                .inspect_err(|_| failed.store(true, Ordering::Relaxed))?;
            written.fetch_add(bytes, Ordering::Relaxed);
        }
        Ok(())
    };
    thread::scope(|scope| {
        let mut threads = Vec::new();
        for _ in 1..THREADS.min(pieces.len()) {
            match thread::Builder::new()
                .name("fc_copy_ahead".into())
                .spawn_scoped(scope, work)
            {
                Ok(thread) => threads.push(thread),
                // The threads there are take every piece.
                Err(err) => {
                    warn!("a memory copy goes on with fewer threads: {err}");
                    break;
                }
            }
        }
        let own = work();
        threads
            .into_iter()
            .map(|thread| thread.join().expect("a memory copy thread panicked"))
            .fold(own, Result::and)
    })?;
    Ok(written.into_inner())
}

/// What the threads of a round report.
#[derive(Debug)]
enum Report {
    /// No thread writes the file any more.
    Written,
    /// The round ended: the bytes written, or why it failed.
    Ended(Result<u64, MemoryError>),
}

/// A round that is being copied.
#[derive(Debug)]
struct Copying {
    reports: Receiver<Report>,
    stop: Arc<AtomicBool>,
    pause_us: u64,
    started: Instant,
}

impl Copying {
    fn start(
        memory: GuestMemoryMmap,
        target: Arc<dyn MemoryTarget>,
        pages: Pages,
        marks: Marks,
        pause_us: u64,
        ended: &EventFd,
    ) -> io::Result<Self> {
        let ended = ended.try_clone()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let (report, reports) = channel();
        // The thread ends by itself. Nobody receives from one that was cancelled.
        thread::Builder::new()
            .name("fc_copy_ahead".into())
            .spawn(move || {
                let copied = copy(&memory, target.as_ref(), pages, &marks, &stopped);
                let _ = report.send(Report::Written);
                // The flush leaves the pause's own flush little to do.
                let result = copied.and_then(|bytes| {
                    if !stopped.load(Ordering::Relaxed) {
                        target.sync().map_err(|err| {
                            MemoryError::WriteMemory(GuestMemoryError::IOError(err))
                        })?;
                    }
                    Ok(bytes)
                });
                let _ = report.send(Report::Ended(result));
                let _ = ended.write(1);
            })?;
        Ok(Self {
            reports,
            stop,
            pause_us,
            started: Instant::now(),
        })
    }

    /// Stops the copy and waits until nothing writes the file.
    fn cancel(self) {
        self.stop.store(true, Ordering::Relaxed);
        // `Written`, or an error when the thread is gone.
        let _ = self.reports.recv();
    }
}

#[derive(Debug)]
enum Phase {
    Copying(Copying),
    Ready,
    Failed(String),
}

/// Memory copied ahead of a snapshot: the file, and the marks taken for it.
#[derive(Debug)]
pub(crate) struct CopyAhead {
    snapshot_type: SnapshotType,
    target: Arc<dyn MemoryTarget>,
    /// The file's device and inode.
    file: (u64, u64),
    /// How the pages marked since the round before are copied.
    marked: Pages,
    /// Every mark taken for this job. Empty once they are put back.
    held: Option<Marks>,
    rounds: Vec<CopyAheadRound>,
    phase: Phase,
}

/// Whether to copy another round after `rounds`.
fn another_round(rounds: &[CopyAheadRound]) -> bool {
    match rounds {
        [] => true,
        [.., last] if rounds.len() >= MAX_ROUNDS || last.bytes <= SMALL_ROUND => false,
        [.., before, last] => last.bytes <= before.bytes / 2,
        [_] => true,
    }
}

impl CopyAhead {
    /// Starts to copy `marks`, or all of memory. On an error the marks are put back.
    fn copy_round(&mut self, vm: &KvmVm, pages: Pages) -> Result<(), CopyAheadError> {
        let (marks, pause_us) = vm.take_marks_of_running_vm()?;
        match &mut self.held {
            Some(held) => held.add(&marks),
            held => *held = Some(marks.clone()),
        }
        self.phase = Phase::Copying(
            Copying::start(
                vm.guest_memory().clone(),
                self.target.clone(),
                pages,
                marks,
                pause_us,
                vm.copy_ahead_evt(),
            )
            .map_err(CopyAheadError::Thread)?,
        );
        Ok(())
    }

    fn put_back(&mut self, memory: &GuestMemoryMmap) {
        if let Some(held) = self.held.take() {
            held.put_back(memory);
        }
    }

    fn fail(&mut self, memory: &GuestMemoryMmap, why: String) {
        warn!("copying memory ahead of a snapshot failed: {why}");
        self.put_back(memory);
        self.phase = Phase::Failed(why);
    }

    /// Ends the job as if it had never been.
    fn cancel(mut self, memory: &GuestMemoryMmap) {
        if let Phase::Copying(copying) = std::mem::replace(&mut self.phase, Phase::Ready) {
            copying.cancel();
        }
        self.put_back(memory);
    }

    /// The round that is being copied reported: ends the rounds or starts the next one.
    fn round_ended(&mut self, vm: &KvmVm) {
        let Phase::Copying(copying) = &self.phase else {
            return;
        };
        // The event of a cancelled job can come while this one copies.
        let Some(result) = copying.reports.try_iter().find_map(|report| match report {
            Report::Ended(result) => Some(result),
            Report::Written => None,
        }) else {
            return;
        };
        let (pause_us, copy_us) = (copying.pause_us, micros(copying.started));
        match result {
            Err(err) => self.fail(vm.guest_memory(), err.to_string()),
            Ok(bytes) => {
                self.rounds.push(CopyAheadRound {
                    bytes,
                    pause_us,
                    copy_us,
                });
                info!(
                    "copied memory ahead of a snapshot, round {}: {bytes} bytes in {copy_us} us \
                     after a pause of {pause_us} us",
                    self.rounds.len()
                );
                if !another_round(&self.rounds) {
                    self.phase = Phase::Ready;
                } else if let Err(err) = self.copy_round(vm, self.marked) {
                    self.fail(vm.guest_memory(), err.to_string());
                }
            }
        }
    }
}

fn micros(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_micros()).unwrap_or(u64::MAX)
}

impl KvmVm {
    /// Takes the marks of the pages written and discarded since they were last taken. No vCPU may
    /// be running.
    pub(super) fn take_marks(&self) -> Result<Marks, VmError> {
        Ok(Marks {
            dirty: self.take_dirty_bitmap()?,
            discarded: self.guest_memory().take_discarded(),
        })
    }

    /// [`KvmVm::take_marks`] with the vCPUs stopped for as long as it takes, and how long that
    /// was in microseconds. The devices go on: they mark a page after they wrote it, so what
    /// they write now is in this take or in a later one.
    pub(super) fn take_marks_of_running_vm(&self) -> Result<(Marks, u64), CopyAheadError> {
        let started = Instant::now();
        let marks = match self.pause_vcpus() {
            Ok(()) => self.take_marks().map_err(CopyAheadError::Marks),
            Err(err) => Err(CopyAheadError::Vcpus(err)),
        };
        match (marks, self.resume_vcpus()) {
            (Ok(marks), Ok(())) => Ok((marks, micros(started))),
            (Ok(marks), Err(err)) => {
                marks.put_back(self.guest_memory());
                Err(CopyAheadError::Vcpus(err))
            }
            (Err(err), _) => Err(err),
        }
    }

    /// Starts to copy memory to the file at `path`, ahead of a snapshot of `snapshot_type`: for a
    /// Full a new or empty file, for a Diff one that holds the memory of the last snapshot, or an
    /// empty one for the difference alone.
    pub(crate) fn start_copy_ahead(
        &self,
        path: &Path,
        snapshot_type: SnapshotType,
    ) -> Result<(), CopyAheadError> {
        let refuse = |why: &str| Err(CopyAheadError::Refused(why.to_string()));
        let memory = self.guest_memory();
        if !matches!(
            self.copy_ahead_status().state,
            CopyAheadState::None | CopyAheadState::Failed
        ) {
            return refuse("one was started already; cancel it first");
        }
        if self.has_taken_marks() {
            return refuse("the dirty pages were taken for a caller; give them back first");
        }
        if !self.tracks_dirty_pages() {
            return refuse("the microVM does not track dirty pages");
        }
        if memory
            .iter()
            .any(|region| region.region_type != GuestRegionType::Dram)
        {
            return refuse("the microVM has hotpluggable memory");
        }
        if snapshot_type == SnapshotType::Full && self.has_uffd() {
            return refuse(
                "a full snapshot would ask the page fault handler for every page the microVM \
                 does not have",
            );
        }

        let size: u64 = memory.iter().map(|region| region.len()).sum();
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|err| CopyAheadError::File("open", err))?;
        let metadata = file
            .metadata()
            .map_err(|err| CopyAheadError::File("get_metadata", err))?;
        let empty = metadata.len() == 0;
        if !empty && (snapshot_type == SnapshotType::Full || metadata.len() != size) {
            return refuse("the memory file is neither empty nor one a diff can be written into");
        }
        file.set_len(size)
            .map_err(|err| CopyAheadError::File("set_length", err))?;
        self.start_copy_ahead_to(
            Arc::new(file),
            (metadata.dev(), metadata.ino()),
            empty,
            snapshot_type,
        )
    }

    fn start_copy_ahead_to(
        &self,
        target: Arc<dyn MemoryTarget>,
        file: (u64, u64),
        empty: bool,
        snapshot_type: SnapshotType,
    ) -> Result<(), CopyAheadError> {
        // With a page fault handler too, only pages that are there are read, so that the copy
        // fetches none.
        let marked = match (snapshot_type, empty) {
            (SnapshotType::Full, _) => Pages::MarkedOfFull,
            (SnapshotType::Diff, true) => Pages::MarkedOfDiff(CleanGaps::Seek),
            (SnapshotType::Diff, false) => {
                Pages::MarkedOfDiff(CleanGaps::Bridge(AbsentPages::Skip))
            }
        };
        let first = match snapshot_type {
            SnapshotType::Full => Pages::All,
            SnapshotType::Diff => marked,
        };
        let mut job = CopyAhead {
            snapshot_type,
            target,
            file,
            marked,
            held: None,
            rounds: Vec::new(),
            phase: Phase::Ready,
        };
        if let Err(err) = job.copy_round(self, first) {
            job.put_back(self.guest_memory());
            return Err(err);
        }
        *self.copy_ahead() = Some(job);
        Ok(())
    }

    /// A round of the copy reported through [`KvmVm::copy_ahead_evt`].
    pub(crate) fn copy_ahead_round_ended(&self) {
        let _ = self.copy_ahead_evt().read();
        if let Some(job) = self.copy_ahead().as_mut() {
            job.round_ended(self);
        }
    }

    /// Where the copy is.
    pub(crate) fn copy_ahead_status(&self) -> CopyAheadStatus {
        let job = self.copy_ahead();
        let (state, error) = match job.as_ref().map(|job| &job.phase) {
            None => (CopyAheadState::None, None),
            Some(Phase::Copying(_)) => (CopyAheadState::Copying, None),
            Some(Phase::Ready) => (CopyAheadState::Ready, None),
            Some(Phase::Failed(why)) => (CopyAheadState::Failed, Some(why.clone())),
        };
        CopyAheadStatus {
            state,
            rounds: job.as_ref().map_or(Vec::new(), |job| job.rounds.clone()),
            error,
        }
    }

    /// Ends the copy, if there is one, and marks again every page it took.
    pub(crate) fn cancel_copy_ahead(&self) {
        if let Some(job) = self.copy_ahead().take() {
            job.cancel(self.guest_memory());
        }
    }

    /// Finishes a snapshot whose memory was copied ahead to `path`: writes the pages marked since
    /// the last round. The microVM is paused and its devices are saved.
    ///
    /// `None` when there is no copy that is ready for that file and type. One for something else
    /// is cancelled, so the caller can save memory as if there had been none.
    pub(crate) fn finish_copy_ahead(
        &self,
        path: Option<&Path>,
        snapshot_type: SnapshotType,
        sync: bool,
    ) -> Option<Result<(), CreateSnapshotError>> {
        let mut job = self.copy_ahead().take()?;
        let same_file = path
            .and_then(|path| std::fs::metadata(path).ok())
            .is_some_and(|metadata| (metadata.dev(), metadata.ino()) == job.file);
        if !matches!(job.phase, Phase::Ready) || !same_file || job.snapshot_type != snapshot_type {
            warn!("a snapshot does not use the memory that was copied ahead, and saves all of it");
            job.cancel(self.guest_memory());
            return None;
        }

        let started = Instant::now();
        let finished = self
            .take_marks()
            .map_err(CreateSnapshotError::DirtyBitmap)
            .and_then(|marks| {
                let target = job.target.as_ref();
                copy(
                    self.guest_memory(),
                    target,
                    job.marked,
                    &marks,
                    &AtomicBool::new(false),
                )
                .map_err(CreateSnapshotError::Memory)
                .and_then(|bytes| {
                    if sync {
                        target.sync().map_err(|err| {
                            CreateSnapshotError::MemoryBackingFile("sync_all", err)
                        })?;
                    }
                    Ok(bytes)
                })
                .inspect_err(|_| marks.put_back(self.guest_memory()))
            });
        Some(match finished {
            Ok(bytes) => {
                info!(
                    "wrote {bytes} bytes that changed after {} rounds in {} us",
                    job.rounds.len(),
                    micros(started)
                );
                Ok(())
            }
            Err(err) => {
                job.put_back(self.guest_memory());
                Err(err)
            }
        })
    }

    /// Whether there is a copy, in whatever state.
    pub(super) fn copies_ahead(&self) -> bool {
        self.copy_ahead().is_some()
    }

    fn copy_ahead(&self) -> std::sync::MutexGuard<'_, Option<CopyAhead>> {
        self.common
            .copy_ahead
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Written when a round of the copy ends.
    pub(crate) fn copy_ahead_evt(&self) -> &EventFd {
        &self.common.copy_ahead_evt
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::os::fd::FromRawFd;
    use std::path::PathBuf;
    use std::sync::Mutex;

    use userfaultfd::UffdBuilder;
    use vmm_sys_util::tempdir::TempDir;

    use super::*;
    use crate::vmm_config::machine_config::HugePageConfig;
    use crate::vstate::memory::{Bytes, GuestAddress, MIN_HOLE, anonymous};
    use crate::vstate::vm::tests::setup_vm;

    /// Four pieces with 4 KiB pages.
    const SIZE: usize = 4 * PIECE;

    /// Something that happens while a copy writes the file, once for each write.
    type During = Box<dyn FnMut(&GuestMemoryMmap) + Send>;

    /// A memory file that fails a step, or lets something happen in the middle of a copy.
    struct TestTarget {
        file: File,
        memory: GuestMemoryMmap,
        fails: Mutex<Option<&'static str>>,
        during: Mutex<During>,
    }

    impl std::fmt::Debug for TestTarget {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("TestTarget")
        }
    }

    impl TestTarget {
        fn step(&self, step: &str) -> io::Result<()> {
            match *self.fails.lock().unwrap() {
                Some(fails) if fails == step => Err(io::Error::other(format!("{step} failed"))),
                _ => Ok(()),
            }
        }
    }

    impl MemoryTarget for TestTarget {
        fn write_from(&self, data: &VolatileSlice<'_>, offset: u64) -> io::Result<usize> {
            self.step("write")?;
            let written = self.file.write_from(data, offset);
            (self.during.lock().unwrap())(&self.memory);
            written
        }

        fn punch(&self, offset: u64, len: u64) -> io::Result<()> {
            self.step("punch")?;
            self.file.punch(offset, len)
        }

        fn sync(&self) -> io::Result<()> {
            self.step("sync")
        }
    }

    pub(in crate::vstate) fn vm(tracked: bool) -> KvmVm {
        let mut vm = setup_vm();
        vm.register_dram_memory_regions(
            anonymous(
                &[
                    (GuestAddress(0), SIZE / 2),
                    (GuestAddress(2 * SIZE as u64), SIZE / 2),
                ],
                tracked,
                HugePageConfig::None,
            )
            .unwrap(),
        )
        .unwrap();
        vm
    }

    /// The guest address of a page of the memory file.
    pub(in crate::vstate) fn page(index: usize) -> GuestAddress {
        let offset = index * host_page_size();
        assert!(offset < SIZE);
        GuestAddress((offset + if offset < SIZE / 2 { 0 } else { SIZE * 3 / 2 }) as u64)
    }

    pub(in crate::vstate) fn pages() -> usize {
        SIZE / host_page_size()
    }

    /// Writes a page as a device does: the bytes, and then the mark.
    pub(in crate::vstate) fn fill(memory: &GuestMemoryMmap, index: usize, byte: u8) {
        memory
            .write_slice(&vec![byte; host_page_size()], page(index))
            .unwrap();
    }

    /// What guest memory holds, in the order of the memory file.
    fn contents(vm: &KvmVm) -> Vec<u8> {
        let mut bytes = vec![0; SIZE];
        for (index, bytes) in bytes.chunks_mut(host_page_size()).enumerate() {
            vm.guest_memory().read_slice(bytes, page(index)).unwrap();
        }
        bytes
    }

    /// The first page in which the file is not what is expected.
    fn wrong_page(file: &Path, expected: &[u8]) -> Option<usize> {
        let bytes = std::fs::read(file).unwrap();
        assert_eq!(bytes.len(), expected.len());
        bytes
            .chunks(host_page_size())
            .zip(expected.chunks(host_page_size()))
            .position(|(bytes, expected)| bytes != expected)
    }

    /// Starts a copy to `path` through a [`TestTarget`].
    fn start(
        vm: &KvmVm,
        path: &Path,
        snapshot_type: SnapshotType,
        during: During,
    ) -> Arc<TestTarget> {
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .unwrap();
        let metadata = file.metadata().unwrap();
        file.set_len(SIZE as u64).unwrap();
        let target = Arc::new(TestTarget {
            file,
            memory: vm.guest_memory().clone(),
            fails: Mutex::new(None),
            during: Mutex::new(during),
        });
        vm.start_copy_ahead_to(
            target.clone(),
            (metadata.dev(), metadata.ino()),
            metadata.len() == 0,
            snapshot_type,
        )
        .unwrap();
        target
    }

    /// Does what the event loop does for one round.
    fn end_round(vm: &KvmVm) {
        let mut event = libc::pollfd {
            fd: vm.copy_ahead_evt().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: polls one valid pollfd.
        let ready = unsafe { libc::poll(&mut event, 1, 120_000) };
        assert_eq!(ready, 1, "no round ended in 120 s");
        vm.copy_ahead_round_ended();
    }

    fn end_rounds(vm: &KvmVm) -> CopyAheadState {
        while vm.copy_ahead_status().state == CopyAheadState::Copying {
            end_round(vm);
        }
        vm.copy_ahead_status().state
    }

    fn nothing() -> During {
        Box::new(|_| ())
    }

    /// A file with the VM's memory, and no marks left: what a snapshot leaves behind.
    fn parent(vm: &KvmVm, dir: &TempDir) -> PathBuf {
        let path = dir.as_path().join("parent");
        vm.snapshot_memory_to_path(&path, SnapshotType::Full, false)
            .unwrap();
        path
    }

    #[test]
    fn test_writes_and_discards_during_the_rounds_are_in_the_file() {
        for snapshot_type in [SnapshotType::Full, SnapshotType::Diff] {
            let vm = vm(true);
            for index in 0..pages() {
                fill(vm.guest_memory(), index, 1);
            }
            let dir = TempDir::new().unwrap();
            let path = dir.as_path().join("memory");
            if snapshot_type == SnapshotType::Diff {
                std::fs::copy(parent(&vm, &dir), &path).unwrap();
                (0..pages()).for_each(|index| fill(vm.guest_memory(), index, 2));
            }
            // All over memory, so in pages already copied and in pages not copied yet.
            let mut step = 0_usize;
            let during = Box::new(move |memory: &GuestMemoryMmap| {
                step += 1;
                for n in 0..40 {
                    let index = (step * 40 + n) * 7919 % pages();
                    if n % 8 == 0 {
                        memory.discard_range(page(index), host_page_size()).unwrap();
                    } else {
                        fill(memory, index, u8::try_from((step + n) % 251).unwrap());
                    }
                }
            });
            start(&vm, &path, snapshot_type, during);
            assert_eq!(end_rounds(&vm), CopyAheadState::Ready);
            // Between the last round and the pause.
            fill(vm.guest_memory(), 3, 0xee);
            vm.guest_memory()
                .discard_range(page(5), host_page_size())
                .unwrap();

            // Only so many writes happen in the last copy, when the VM is paused.
            vm.copy_ahead().as_mut().unwrap().target =
                Arc::new(OpenOptions::new().write(true).open(&path).unwrap());
            let expected = contents(&vm);
            vm.finish_copy_ahead(Some(&path), snapshot_type, true)
                .expect("the copy is ready")
                .unwrap();
            assert_eq!(wrong_page(&path, &expected), None, "{snapshot_type:?}");

            let full = dir.as_path().join("full");
            vm.snapshot_memory_to_path(&full, SnapshotType::Full, false)
                .unwrap();
            assert_eq!(wrong_page(&path, &std::fs::read(full).unwrap()), None);
        }
    }

    #[test]
    fn test_a_copy_that_does_not_finish_loses_no_mark() {
        // Whatever ends the copy, a Diff over the older parent must be complete.
        let ends = [
            "round 1 fails",
            "round 2 fails",
            "a flush fails",
            "cancelled in a round",
            "cancelled when ready",
            "the last copy fails",
            "another file",
            "another type",
        ];
        for (snapshot_type, end) in [SnapshotType::Full, SnapshotType::Diff]
            .into_iter()
            .flat_map(|snapshot_type| ends.map(|end| (snapshot_type, end)))
        {
            let vm = vm(true);
            let memory = vm.guest_memory();
            (0..pages()).for_each(|index| fill(memory, index, 1));
            let dir = TempDir::new().unwrap();
            let parent = parent(&vm, &dir);
            let path = dir.as_path().join("memory");
            if snapshot_type == SnapshotType::Diff {
                std::fs::copy(&parent, &path).unwrap();
            }
            // Not the last quarter: a Diff writes the short runs of clean pages between dirty ones
            // too, which would hide a mark that is lost there.
            (0..pages() * 3 / 4)
                .step_by(2)
                .for_each(|index| fill(memory, index, 2));
            memory.discard_range(page(6), 3 * host_page_size()).unwrap();

            let mut writes = 0_usize;
            let target = start(
                &vm,
                &path,
                snapshot_type,
                // Enough that there is a second round.
                Box::new(move |memory| {
                    writes += 1;
                    if writes == 1 {
                        (0..pages() * 3 / 4)
                            .step_by(3)
                            .for_each(|index| fill(memory, index, 3));
                    }
                }),
            );
            let fail = |step| *target.fails.lock().unwrap() = Some(step);
            match end {
                "round 1 fails" => fail("write"),
                "a flush fails" => fail("sync"),
                "round 2 fails" => {
                    vm.copy_ahead()
                        .as_mut()
                        .unwrap()
                        .rounds
                        .push(CopyAheadRound {
                            bytes: u64::MAX,
                            pause_us: 0,
                            copy_us: 0,
                        });
                    // The round before this one looks large, so there is another.
                    end_round(&vm);
                    assert_eq!(vm.copy_ahead_status().state, CopyAheadState::Copying);
                    fail("write");
                }
                "cancelled in a round" => vm.cancel_copy_ahead(),
                _ => assert_eq!(end_rounds(&vm), CopyAheadState::Ready),
            }
            match end {
                "round 1 fails" | "round 2 fails" | "a flush fails" => {
                    assert_eq!(end_rounds(&vm), CopyAheadState::Failed, "{end}");
                    assert!(vm.copy_ahead_status().error.is_some());
                    assert!(
                        vm.finish_copy_ahead(Some(&path), snapshot_type, false)
                            .is_none()
                    );
                }
                "cancelled in a round" => {}
                "cancelled when ready" => vm.cancel_copy_ahead(),
                "the last copy fails" => {
                    fill(memory, pages() - 9, 11);
                    fail("write");
                    vm.finish_copy_ahead(Some(&path), snapshot_type, false)
                        .unwrap()
                        .unwrap_err();
                }
                "another file" => assert!(
                    vm.finish_copy_ahead(Some(&parent), snapshot_type, false)
                        .is_none()
                ),
                "another type" => {
                    let other = match snapshot_type {
                        SnapshotType::Full => SnapshotType::Diff,
                        SnapshotType::Diff => SnapshotType::Full,
                    };
                    assert!(vm.finish_copy_ahead(Some(&path), other, false).is_none());
                }
                _ => unreachable!(),
            }
            assert!(matches!(
                vm.copy_ahead_status().state,
                CopyAheadState::None | CopyAheadState::Failed
            ));

            let expected = contents(&vm);
            vm.snapshot_memory_to_path(&parent, SnapshotType::Diff, false)
                .unwrap();
            assert_eq!(
                wrong_page(&parent, &expected),
                None,
                "{snapshot_type:?}, {end}"
            );
        }
    }

    #[test]
    fn test_nothing_writes_the_file_after_a_cancel() {
        let vm = vm(true);
        (0..pages()).for_each(|index| fill(vm.guest_memory(), index, 1));
        let dir = TempDir::new().unwrap();
        let path = dir.as_path().join("memory");
        let (entered, first_write) = channel();
        let writes = Arc::new(AtomicUsize::new(0));
        let counted = writes.clone();
        start(
            &vm,
            &path,
            SnapshotType::Full,
            Box::new(move |_| {
                counted.fetch_add(1, Ordering::SeqCst);
                let _ = entered.send(());
            }),
        );
        first_write.recv().unwrap();
        vm.cancel_copy_ahead();
        let at_the_cancel = writes.load(Ordering::SeqCst);
        // The thread reports the end of its round last of all.
        end_round(&vm);
        assert_eq!(writes.load(Ordering::SeqCst), at_the_cancel);
        assert_eq!(vm.copy_ahead_status().state, CopyAheadState::None);
    }

    #[test]
    fn test_zeros_and_discards_become_holes_of_a_full_and_zeros_of_a_diff() {
        use std::os::unix::fs::MetadataExt;

        for snapshot_type in [SnapshotType::Full, SnapshotType::Diff] {
            let vm = vm(true);
            let memory = vm.guest_memory();
            (0..pages()).for_each(|index| fill(memory, index, 1));
            let dir = TempDir::new().unwrap();
            let path = dir.as_path().join("memory");
            if snapshot_type == SnapshotType::Diff {
                std::fs::copy(parent(&vm, &dir), &path).unwrap();
                (0..pages()).for_each(|index| fill(memory, index, 2));
            }
            start(&vm, &path, snapshot_type, nothing());
            assert_eq!(end_rounds(&vm), CopyAheadState::Ready);

            // What the rounds wrote as data: half of it is discarded, a quarter written as zeros.
            let quarter = SIZE / 4;
            assert!(quarter >= MIN_HOLE);
            memory.discard_range(page(0), 2 * quarter).unwrap();
            let zeros = 2 * quarter / host_page_size();
            (zeros..zeros + quarter / host_page_size()).for_each(|index| fill(memory, index, 0));
            let expected = contents(&vm);
            vm.finish_copy_ahead(Some(&path), snapshot_type, true)
                .unwrap()
                .unwrap();
            assert_eq!(wrong_page(&path, &expected), None, "{snapshot_type:?}");
            if snapshot_type == SnapshotType::Full {
                let full = dir.as_path().join("full");
                vm.snapshot_memory_to_path(&full, SnapshotType::Full, true)
                    .unwrap();
                let blocks = |path: &Path| std::fs::metadata(path).unwrap().blocks();
                assert_eq!(blocks(&path), blocks(&full), "a Full keeps other holes");
            }
        }
    }

    #[test]
    fn test_the_rounds_end_for_a_guest_that_writes_as_fast_as_it_is_copied() {
        let round = |bytes| CopyAheadRound {
            bytes,
            pause_us: 0,
            copy_us: 0,
        };
        let more =
            |sizes: &[u64]| another_round(&sizes.iter().map(|s| round(*s)).collect::<Vec<_>>());
        let small = SMALL_ROUND;
        assert!(more(&[64 * small]));
        assert!(!more(&[small]));
        assert!(more(&[64 * small, 32 * small]));
        assert!(!more(&[64 * small, 33 * small]));
        assert!(more(&[512 * small, 128 * small, 64 * small, 32 * small]));
        assert!(!more(&[
            512 * small,
            128 * small,
            64 * small,
            32 * small,
            16 * small
        ]));

        // The same with a guest that writes everything again in every round.
        let vm = vm(true);
        (0..pages()).for_each(|index| fill(vm.guest_memory(), index, 1));
        let dir = TempDir::new().unwrap();
        let path = dir.as_path().join("memory");
        start(
            &vm,
            &path,
            SnapshotType::Full,
            Box::new(|memory| {
                (0..pages())
                    .step_by(4)
                    .for_each(|index| fill(memory, index, 7))
            }),
        );
        for _ in 0..MAX_ROUNDS {
            if vm.copy_ahead_status().state == CopyAheadState::Copying {
                end_round(&vm);
            }
        }
        let status = vm.copy_ahead_status();
        assert_eq!(status.state, CopyAheadState::Ready, "{status:?}");
    }

    #[test]
    fn test_a_diff_fetches_no_absent_page() {
        let mut vm = vm(true);
        let memory = vm.guest_memory().clone();
        let dir = TempDir::new().unwrap();
        let path = dir.as_path().join("memory");
        std::fs::write(&path, vec![5; SIZE]).unwrap();
        // Pages 1 and 3 were written, page 2 between them is absent. A handler that never answers
        // makes a read of it hang.
        fill(&memory, 1, 1);
        fill(&memory, 3, 3);
        let uffd = UffdBuilder::new()
            .close_on_exec(true)
            .non_blocking(true)
            .user_mode_only(false)
            .create()
            .expect("this test needs vm.unprivileged_userfaultfd=1 or CAP_SYS_PTRACE");
        for region in memory.iter() {
            uffd.register(region.as_ptr().cast(), region.size())
                .unwrap();
        }
        // SAFETY: dup returns a new descriptor that this Uffd owns.
        let faults = unsafe { userfaultfd::Uffd::from_raw_fd(libc::dup(uffd.as_raw_fd())) };
        vm.set_uffd(Some(uffd));

        assert!(matches!(
            vm.start_copy_ahead(&dir.as_path().join("full"), SnapshotType::Full),
            Err(CopyAheadError::Refused(_))
        ));
        vm.start_copy_ahead(&path, SnapshotType::Diff).unwrap();
        let ended = {
            let mut event = libc::pollfd {
                fd: vm.copy_ahead_evt().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: polls one valid pollfd.
            unsafe { libc::poll(&mut event, 1, 10_000) }
        };
        let fault = faults.read_event().unwrap();
        if fault.is_some() {
            // Lets the copy go on, so that the test can end.
            for region in memory.iter() {
                let _ = faults.unregister(region.as_ptr().cast(), region.size());
            }
        }
        assert!(fault.is_none(), "the copy asked for a page: {fault:?}");
        assert_eq!(ended, 1);
        vm.copy_ahead_round_ended();
        assert_eq!(end_rounds(&vm), CopyAheadState::Ready);
        vm.finish_copy_ahead(Some(&path), SnapshotType::Diff, false)
            .unwrap()
            .unwrap();
        assert!(faults.read_event().unwrap().is_none());

        let mut expected = vec![5; SIZE];
        let size = host_page_size();
        expected[size..2 * size].fill(1);
        expected[3 * size..4 * size].fill(3);
        assert_eq!(wrong_page(&path, &expected), None);
    }

    #[test]
    fn test_what_a_start_refuses() {
        let dir = TempDir::new().unwrap();
        let path = dir.as_path().join("memory");
        let refused = |vm: &KvmVm, path: &Path, snapshot_type, why: &str| {
            let err = vm
                .start_copy_ahead(path, snapshot_type)
                .unwrap_err()
                .to_string();
            assert!(err.contains(why), "{err}");
        };
        refused(&vm(false), &path, SnapshotType::Full, "dirty pages");

        let vm = vm(true);
        let full = dir.as_path().join("not-empty");
        std::fs::write(&full, vec![1; SIZE]).unwrap();
        refused(&vm, &full, SnapshotType::Full, "neither empty");
        std::fs::write(&full, vec![1; SIZE / 2]).unwrap();
        refused(&vm, &full, SnapshotType::Diff, "neither empty");

        vm.start_copy_ahead(&path, SnapshotType::Full).unwrap();
        refused(&vm, &path, SnapshotType::Full, "started already");
        assert_eq!(end_rounds(&vm), CopyAheadState::Ready);
        refused(&vm, &path, SnapshotType::Full, "started already");
        vm.cancel_copy_ahead();
    }
}
