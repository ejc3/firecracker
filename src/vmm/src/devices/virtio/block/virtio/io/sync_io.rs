// Copyright 2021 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs::File;
use std::io::{ErrorKind, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileTypeExt;

use libc::iovec;
use vm_memory::GuestMemoryError;

use super::{iovecs, mark_dirty};
use crate::devices::virtio::block::virtio::{BLOCK_SEG_MAX, DataPiece};
use crate::vstate::memory::GuestMemoryMmap;

#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum SyncIoError {
    /// Discard: {0}
    Discard(std::io::Error),
    /// Flush: {0}
    Flush(std::io::Error),
    /// SyncAll: {0}
    SyncAll(std::io::Error),
    /// Transfer: {0}
    Transfer(GuestMemoryError),
}

#[derive(Debug)]
pub struct SyncFileEngine {
    file: File,
    // The host memory of the request being served. It is empty or stale between requests, and kept
    // so that a request allocates nothing.
    iovecs: Vec<iovec>,
}

// SAFETY: `File` is `Send`, and `iovecs` is filled and used within one call.
unsafe impl Send for SyncFileEngine {}

#[derive(Debug, Clone, Copy)]
enum Direction {
    Read,
    Write,
}

// `preadv` and `pwritev` refuse more buffers than this.
const _: () = assert!(BLOCK_SEG_MAX as i64 <= libc::UIO_MAXIOV as i64);

/// Transfers bytes between `file` at `offset` and the memory of `iovecs` with one system call, and
/// returns how many.
fn preadv_or_pwritev(
    file: &File,
    direction: Direction,
    iovecs: &[iovec],
    offset: u64,
) -> std::io::Result<usize> {
    let fd = file.as_raw_fd();
    let num_iovecs = libc::c_int::try_from(iovecs.len()).unwrap();
    let offset = libc::off_t::try_from(offset)
        .map_err(|_| std::io::Error::new(ErrorKind::InvalidInput, "file offset overflow"))?;
    // SAFETY: `file` is a valid fd, and `iovecs` holds `num_iovecs` ranges that `iovecs()` checked
    // to be guest memory, which the device keeps mapped.
    let ret = unsafe {
        match direction {
            Direction::Read => libc::preadv(fd, iovecs.as_ptr(), num_iovecs, offset),
            Direction::Write => libc::pwritev(fd, iovecs.as_ptr(), num_iovecs, offset),
        }
    };
    usize::try_from(ret).map_err(|_| std::io::Error::last_os_error())
}

/// Takes the first `len` bytes off `iovecs` and returns what is left of them.
fn skip_bytes(iovecs: &mut [iovec], mut len: usize) -> &mut [iovec] {
    let mut whole = 0;
    while let Some(iov) = iovecs.get(whole)
        && iov.iov_len <= len
    {
        len -= iov.iov_len;
        whole += 1;
    }
    let left = &mut iovecs[whole..];
    if let Some(iov) = left.first_mut() {
        iov.iov_base = iov.iov_base.wrapping_byte_add(len);
        iov.iov_len -= len;
    }
    left
}

const BLKDISCARD: libc::Ioctl = 0x1277;
const FALLOC_FL_KEEP_SIZE: libc::c_int = 0x01;
const FALLOC_FL_PUNCH_HOLE: libc::c_int = 0x02;

pub(super) fn file_discard_range(file: &File, range: (u64, u32)) -> Result<u32, std::io::Error> {
    let file_type = file.metadata()?.file_type();
    let (offset, len) = range;

    if len == 0 {
        return Ok(0);
    }
    let discarded = len;
    let len = u64::from(len);

    if file_type.is_block_device() {
        let mut range = [offset, len];
        // SAFETY: file is a valid fd, BLKDISCARD expects a pointer to two u64 values
        // representing byte offset and byte length.
        let ret = unsafe { libc::ioctl(file.as_raw_fd(), BLKDISCARD, range.as_mut_ptr()) };
        if ret < 0 {
            return Err(std::io::Error::last_os_error());
        }
    } else {
        let off = libc::off_t::try_from(offset).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "discard offset overflow")
        })?;
        let len = libc::off_t::try_from(len).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "discard length overflow")
        })?;
        // SAFETY: file is a valid fd and fallocate does not retain the passed values.
        let ret = unsafe {
            libc::fallocate(
                file.as_raw_fd(),
                FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE,
                off,
                len,
            )
        };
        if ret < 0 {
            return Err(std::io::Error::last_os_error());
        }
    }

    Ok(discarded)
}

impl SyncFileEngine {
    pub fn from_file(file: File) -> SyncFileEngine {
        SyncFileEngine {
            file,
            iovecs: Vec::new(),
        }
    }

    pub fn file(&self) -> &File {
        &self.file
    }

    /// Update the backing file of the engine
    pub fn update_file(&mut self, file: File) {
        self.file = file
    }

    pub fn read(
        &mut self,
        offset: u64,
        mem: &GuestMemoryMmap,
        data: &[DataPiece],
        count: u32,
    ) -> Result<u32, SyncIoError> {
        let (read, result) = self.transfer(Direction::Read, offset, mem, data, count);
        // A `preadv` fills the pieces in order and a failed one writes nothing, so this is all
        // that was written, whether or not the whole read succeeded.
        mark_dirty(mem, data, read);
        result.map(|()| count)
    }

    pub fn write(
        &mut self,
        offset: u64,
        mem: &GuestMemoryMmap,
        data: &[DataPiece],
        count: u32,
    ) -> Result<u32, SyncIoError> {
        let (_, result) = self.transfer(Direction::Write, offset, mem, data, count);
        result.map(|()| count)
    }

    /// Reads or writes the `count` bytes of the file at `offset` into or from `data`, whose lengths
    /// add up to `count`. Also returns how many bytes were transferred, which is less than `count`
    /// on an error.
    fn transfer(
        &mut self,
        direction: Direction,
        offset: u64,
        mem: &GuestMemoryMmap,
        data: &[DataPiece],
        count: u32,
    ) -> (usize, Result<(), SyncIoError>) {
        self.iovecs.clear();
        for iov in iovecs(mem, data) {
            match iov {
                Ok(iov) => self.iovecs.push(iov),
                Err(err) => return (0, Err(SyncIoError::Transfer(err))),
            }
        }

        let count = count as usize;
        let mut done = 0;
        let mut left = self.iovecs.as_mut_slice();
        while done < count {
            let result = preadv_or_pwritev(&self.file, direction, left, offset + done as u64);
            let err = match result {
                Ok(0) => std::io::Error::from(match direction {
                    Direction::Read => ErrorKind::UnexpectedEof,
                    Direction::Write => ErrorKind::WriteZero,
                }),
                Ok(transferred) => {
                    done += transferred;
                    left = skip_bytes(left, transferred);
                    continue;
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => err,
            };
            return (
                done,
                Err(SyncIoError::Transfer(GuestMemoryError::IOError(err))),
            );
        }
        (done, Ok(()))
    }

    pub fn flush(&mut self) -> Result<(), SyncIoError> {
        // flush() first to force any cached data out of rust buffers.
        self.file.flush().map_err(SyncIoError::Flush)?;
        // Sync data out to physical media on host.
        self.file.sync_all().map_err(SyncIoError::SyncAll)
    }

    pub fn discard(&mut self, range: (u64, u32)) -> Result<u32, SyncIoError> {
        file_discard_range(&self.file, range).map_err(SyncIoError::Discard)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, SeekFrom, Write};

    use vmm_sys_util::tempfile::TempFile;

    use super::file_discard_range;

    #[test]
    fn test_discard_regular_file() {
        let mut file = TempFile::new().unwrap().into_file();
        file.write_all(&vec![0x5a; 4096]).unwrap();

        match file_discard_range(&file, (1024, 2048)) {
            Ok(discarded) => assert_eq!(discarded, 2048),
            // Some filesystems do not support hole punching; that is a host/filesystem
            // capability limitation, not a test failure for the regular discard path.
            Err(err)
                if matches!(
                    err.raw_os_error(),
                    Some(libc::EOPNOTSUPP) | Some(libc::ENOSYS)
                ) =>
            {
                return;
            }
            Err(err) => panic!("discard failed: {err}"),
        }

        file.seek(SeekFrom::Start(0)).unwrap();
        let mut data = vec![0u8; 4096];
        file.read_exact(&mut data).unwrap();

        assert_eq!(&data[..1024], vec![0x5a; 1024].as_slice());
        assert_eq!(&data[1024..3072], vec![0; 2048].as_slice());
        assert_eq!(&data[3072..], vec![0x5a; 1024].as_slice());
    }
}
