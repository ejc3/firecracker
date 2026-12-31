// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! A drive whose file is still being filled by another process.
//!
//! Beside such a file, at its path with `.arriving` added, lies a table of 32-bit words in the
//! host's byte order: the piece size in bytes, then one state per piece of the file. The other
//! process fills a piece while its state is `MISSING` or `WANTED`, then stores `PRESENT` and
//! never writes the piece again, or stores `FAILED`. It may wake the word's waiters (a shared
//! futex); a request that nobody wakes sees the new state within milliseconds.
//!
//! Every read, write and discard waits here until each piece it touches is present. A guest
//! write therefore comes after the piece it lands in has arrived, and nothing overwrites it. A
//! piece that failed fails the request. So does one that does not arrive within [`LIMIT`], and it
//! is `FAILED` from then on. A word that is none of these states fails the request too.

use std::fs::OpenOptions;
use std::io::{Error, ErrorKind};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use crate::logger::error;

pub const MISSING: u32 = 0;
pub const PRESENT: u32 = 1;
pub const FAILED: u32 = 2;
/// Missing, and a request waits for it.
pub const WANTED: u32 = 3;

/// How long a request waits for a piece.
const LIMIT: Duration = Duration::from_secs(60);
/// How long it sleeps before it looks again without having been woken. A process that stores
/// states with plain writes wakes nobody.
static LOOK: libc::timespec = libc::timespec {
    tv_sec: 0,
    tv_nsec: 2_000_000,
};

#[derive(Debug)]
pub struct Arrival {
    table: *mut AtomicU32,
    words: usize,
    piece: u64,
    path: String,
    limit: Duration,
}

// SAFETY: the table is shared memory that is only touched through atomics.
unsafe impl Send for Arrival {}

impl Arrival {
    /// The table beside the file of `disk_size` bytes at `disk_path`, or `None` for a file that is
    /// whole. The table has a state for every piece of the file: a request for a piece that it
    /// left out would read what is not there yet.
    pub fn beside(disk_path: &str, disk_size: u64) -> Result<Option<Self>, Error> {
        let path = format!("{disk_path}.arriving");
        let file = match OpenOptions::new().read(true).write(true).open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err),
        };
        let len = usize::try_from(file.metadata()?.len()).map_err(Error::other)?;
        if len < 8 || len % 4 != 0 {
            return Err(Error::other(format!("{path} is not a table of pieces")));
        }
        // SAFETY: a new shared mapping of `len` bytes of an open file, checked below.
        let table = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if table == libc::MAP_FAILED {
            return Err(Error::last_os_error());
        }
        let mut arrival = Arrival {
            table: table.cast(),
            words: len / 4,
            piece: 0,
            path,
            limit: LIMIT,
        };
        arrival.piece = u64::from(arrival.word(0).load(Ordering::Acquire));
        if arrival.piece == 0 {
            return Err(Error::other(format!("{} has no piece size", arrival.path)));
        }
        let pieces = disk_size.div_ceil(arrival.piece);
        if (arrival.words as u64 - 1) < pieces {
            return Err(Error::other(format!(
                "{} has {} of the file's {pieces} pieces",
                arrival.path,
                arrival.words - 1
            )));
        }
        Ok(Some(arrival))
    }

    fn word(&self, index: usize) -> &AtomicU32 {
        assert!(index < self.words);
        // SAFETY: the mapping holds `words` words and lives as long as `self`.
        unsafe { &*self.table.add(index) }
    }

    /// Wait until the pieces that hold `len` bytes from `offset` on are present. A piece past
    /// the table's end is past the file's, where a request fails by itself.
    pub fn wait(&self, offset: u64, len: u64) -> Result<(), Error> {
        if len == 0 {
            return Ok(());
        }
        let last = (offset + len - 1) / self.piece;
        for piece in offset / self.piece..=last {
            let index = usize::try_from(piece).map_err(Error::other)? + 1;
            if index >= self.words {
                break;
            }
            self.wait_for(index).inspect_err(|err| {
                error!("{}: piece {piece}: {err}", self.path);
            })?;
        }
        Ok(())
    }

    fn wait_for(&self, index: usize) -> Result<(), Error> {
        let word = self.word(index);
        let mut started = None;
        loop {
            let state = word.load(Ordering::Acquire);
            match state {
                PRESENT => return Ok(()),
                FAILED => return Err(Error::other("it could not be fetched")),
                MISSING => {
                    // Failing means that the state moved on: the next look sees where to.
                    let _ =
                        word.compare_exchange(MISSING, WANTED, Ordering::AcqRel, Ordering::Acquire);
                    continue;
                }
                WANTED => {}
                _ => return Err(Error::other(format!("its state is {state}"))),
            }
            if started.get_or_insert_with(Instant::now).elapsed() > self.limit {
                // The guest has seen an error, so the piece must not come after all, and the
                // next request for it need not wait as long again.
                if word
                    .compare_exchange(WANTED, FAILED, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                return Err(Error::new(
                    ErrorKind::TimedOut,
                    format!("it did not arrive within {} s", self.limit.as_secs()),
                ));
            }
            // SAFETY: `word` is a live futex word and `LOOK` a valid timeout. Every way this
            // returns leads to another look.
            unsafe {
                libc::syscall(
                    libc::SYS_futex,
                    word.as_ptr(),
                    libc::FUTEX_WAIT,
                    state,
                    &raw const LOOK,
                )
            };
        }
    }
}

impl Drop for Arrival {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `beside`, which nothing uses after this.
        unsafe { libc::munmap(self.table.cast(), self.words * 4) };
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::FileExt;

    use vmm_sys_util::tempdir::TempDir;

    use super::*;

    const PIECE: u32 = 4096;

    fn table(states: &[u32]) -> (TempDir, String) {
        let dir = TempDir::new().unwrap();
        let disk = dir.as_path().join("disk").to_str().unwrap().to_string();
        let words: Vec<u8> = std::iter::once(&PIECE)
            .chain(states)
            .flat_map(|word| word.to_ne_bytes())
            .collect();
        std::fs::write(format!("{disk}.arriving"), words).unwrap();
        (dir, disk)
    }

    #[test]
    fn test_a_file_without_a_table_is_whole() {
        let dir = TempDir::new().unwrap();
        let disk = dir.as_path().join("disk");
        assert!(
            Arrival::beside(disk.to_str().unwrap(), 1)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn test_a_request_waits_for_every_piece_it_touches() {
        let (_dir, disk) = table(&[PRESENT, MISSING, PRESENT]);
        let arrival = Arrival::beside(&disk, 3 * u64::from(PIECE))
            .unwrap()
            .unwrap();
        arrival.wait(0, u64::from(PIECE)).unwrap();
        let table = std::fs::File::options()
            .read(true)
            .write(true)
            .open(format!("{disk}.arriving"))
            .unwrap();
        let filler = std::thread::spawn(move || {
            // The request asks for the piece before it sleeps.
            let mut state = [0; 4];
            while u32::from_ne_bytes(state) != WANTED {
                table.read_exact_at(&mut state, 8).unwrap();
            }
            table.write_all_at(&PRESENT.to_ne_bytes(), 8).unwrap();
        });
        // The last byte of piece 0 and the first of piece 1.
        arrival.wait(u64::from(PIECE) - 1, 2).unwrap();
        filler.join().unwrap();
        // Past the last piece, where the file ends.
        arrival.wait(3 * u64::from(PIECE), 1).unwrap();
    }

    #[test]
    fn test_a_piece_that_does_not_come_fails_the_request() {
        let (_dir, disk) = table(&[FAILED, MISSING]);
        let mut arrival = Arrival::beside(&disk, 2 * u64::from(PIECE))
            .unwrap()
            .unwrap();
        arrival.limit = Duration::from_millis(100);
        arrival.wait(0, 1).unwrap_err();
        assert_eq!(
            arrival.wait(u64::from(PIECE), 1).unwrap_err().kind(),
            ErrorKind::TimedOut
        );
        // The next request does not wait for it again.
        assert_eq!(arrival.word(2).load(Ordering::Acquire), FAILED);
        assert_eq!(
            arrival.wait(u64::from(PIECE), 1).unwrap_err().kind(),
            ErrorKind::Other
        );
    }

    /// Not a wait without an end: only a `WANTED` piece can be given up on.
    #[test]
    fn test_a_piece_in_an_unknown_state_fails_the_request() {
        let (_dir, disk) = table(&[7]);
        let mut arrival = Arrival::beside(&disk, 1).unwrap().unwrap();
        arrival.limit = Duration::ZERO;
        let err = arrival.wait(0, 1).unwrap_err();
        assert!(err.to_string().contains("state is 7"), "{err}");
    }

    #[test]
    fn test_a_table_without_every_piece_is_refused() {
        let (_dir, disk) = table(&[PRESENT, PRESENT]);
        let size = 2 * u64::from(PIECE);
        Arrival::beside(&disk, size).unwrap().unwrap();
        let err = Arrival::beside(&disk, size + 1).unwrap_err();
        assert!(err.to_string().contains("2 of the file's 3"), "{err}");
    }
}
