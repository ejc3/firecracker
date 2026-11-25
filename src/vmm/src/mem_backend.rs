// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! The handshake with a memory backend: Firecracker hands guest memory to an external process
//! over a Unix domain socket.

use std::io::{self, Write};
use std::mem::forget;
use std::os::unix::io::RawFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use vmm_sys_util::sock_ctrl_msg::ScmSocket;

use crate::vmm_config::machine_config::HugePageConfig;
use crate::vstate::memory::GuestRegionMmap;

/// This describes the mapping between Firecracker base virtual address and
/// offset in the buffer or file backend for a guest memory region. It is used
/// to tell an external process/thread where to populate the guest memory data
/// for this range.
///
/// E.g. Guest memory contents for a region of `size` bytes can be found in the
/// backend at `offset` bytes from the beginning, and should be copied/populated
/// into `base_host_address`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GuestRegionMapping {
    /// Base host virtual address where the guest memory contents for this
    /// region should be copied/populated.
    pub base_host_virt_addr: u64,
    /// Region size.
    pub size: usize,
    /// Offset in the backend file/buffer where the region contents are.
    pub offset: u64,
    /// The configured page size for this memory region.
    pub page_size: usize,
    /// The configured page size **in bytes** for this memory region. The name is
    /// wrong but cannot be changed due to being API, so this field is deprecated,
    /// to be removed in 2.0.
    #[deprecated]
    pub page_size_kib: usize,
}

/// How long the whole handshake message may take to send. A per-write timeout alone lets a
/// peer that drains a few bytes at a time hold up the restore indefinitely.
pub(crate) const HANDSHAKE_SEND_TIMEOUT: Duration = Duration::from_secs(5);

/// Error type for [`Handshake::send`]
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum HandshakeError {
    /// Failed to connect to UDS Unix stream: {0}
    Connect(#[from] std::io::Error),
    /// Failed to send file descriptors: {0}
    Send(#[from] vmm_sys_util::errno::Error),
    /// Failed to send the complete memory backend handshake: {0}
    SendPayload(std::io::Error),
    /// Timed out while sending the memory backend handshake.
    Timeout,
}

/// The socket operations the handshake makes, so that tests can stand in for a peer that
/// takes the message a few bytes at a time.
pub(crate) trait HandshakeSocket {
    fn set_write_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()>;

    fn send_with_fds_once(
        &mut self,
        payload: &[u8],
        fds: &[RawFd],
    ) -> Result<usize, vmm_sys_util::errno::Error>;

    fn write_some(&mut self, payload: &[u8]) -> io::Result<usize>;
}

impl HandshakeSocket for UnixStream {
    fn set_write_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        UnixStream::set_write_timeout(self, timeout)
    }

    fn send_with_fds_once(
        &mut self,
        payload: &[u8],
        fds: &[RawFd],
    ) -> Result<usize, vmm_sys_util::errno::Error> {
        self.send_with_fds(&[payload], fds)
    }

    fn write_some(&mut self, payload: &[u8]) -> io::Result<usize> {
        self.write(payload)
    }
}

/// Sends `payload` with `fds` attached to its first non-empty part. A Unix stream keeps no
/// message boundaries, so the send may be short: the rest is written without the fds, all under
/// one deadline of `timeout`.
pub(crate) fn send_payload(
    socket: &mut impl HandshakeSocket,
    payload: &[u8],
    fds: &[RawFd],
    timeout: Duration,
) -> Result<(), HandshakeError> {
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or(HandshakeError::Timeout)?;
    socket
        .set_write_timeout(Some(timeout))
        .map_err(map_payload_io_error)?;
    let written = socket.send_with_fds_once(payload, fds).map_err(|error| {
        if matches!(
            io::Error::from_raw_os_error(error.errno()).kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        ) {
            HandshakeError::Timeout
        } else {
            HandshakeError::Send(error)
        }
    })?;
    if written == 0 {
        return Err(HandshakeError::SendPayload(io::Error::new(
            io::ErrorKind::WriteZero,
            "descriptor-bearing handshake send wrote zero bytes",
        )));
    }
    if written > payload.len() {
        return Err(HandshakeError::SendPayload(io::Error::new(
            io::ErrorKind::InvalidData,
            "descriptor-bearing handshake send reported too many bytes",
        )));
    }
    let mut sent = written;
    while sent < payload.len() {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|duration| !duration.is_zero())
            .ok_or(HandshakeError::Timeout)?;
        socket
            .set_write_timeout(Some(remaining))
            .map_err(map_payload_io_error)?;
        match socket.write_some(&payload[sent..]) {
            Ok(0) => {
                return Err(HandshakeError::SendPayload(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "handshake write wrote zero bytes",
                )));
            }
            Ok(count) if count > payload.len() - sent => {
                return Err(HandshakeError::SendPayload(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "handshake write reported too many bytes",
                )));
            }
            Ok(count) => sent += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(map_payload_io_error(error)),
        }
    }
    Ok(())
}

fn map_payload_io_error(error: io::Error) -> HandshakeError {
    if matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    ) {
        HandshakeError::Timeout
    } else {
        HandshakeError::SendPayload(error)
    }
}

/// The message Firecracker sends to a memory backend once guest memory is set up: the layout of
/// guest memory, with the file descriptors the backend needs attached as `SCM_RIGHTS` data.
#[derive(Debug)]
pub struct Handshake {
    /// One entry per guest memory region, in the order the regions were allocated. A region's
    /// `offset` is its offset in a guest memory file.
    pub regions: Vec<GuestRegionMapping>,
}

impl Handshake {
    /// Describes `regions`, all backed by pages of the size `huge_pages` selects.
    pub fn new<'a>(
        regions: impl Iterator<Item = &'a GuestRegionMmap>,
        huge_pages: HugePageConfig,
    ) -> Self {
        let mut mappings = Vec::new();
        let mut offset = 0;
        for mem_region in regions {
            #[allow(deprecated)]
            mappings.push(GuestRegionMapping {
                base_host_virt_addr: mem_region.as_ptr() as u64,
                size: mem_region.size(),
                offset,
                page_size: huge_pages.page_size(),
                page_size_kib: huge_pages.page_size(),
            });
            offset += mem_region.size() as u64;
        }
        Self { regions: mappings }
    }

    /// Connects to `uds_path` and sends the message with `fds` attached (the uffd and/or the guest
    /// memory memfd, depending on the backend), then keeps the connection open for the life of the
    /// process.
    pub fn send(&self, uds_path: &Path, fds: &[RawFd]) -> Result<(), HandshakeError> {
        let socket = UnixStream::connect(uds_path)?;
        self.send_on(socket, fds)
    }

    /// Like [`Handshake::send`], on a connection the caller has already made (a `UffdMinor`
    /// restore receives the backing file on it first).
    pub fn send_on(&self, mut socket: UnixStream, fds: &[RawFd]) -> Result<(), HandshakeError> {
        // This is safe to unwrap() because we control the contents of the vector
        // (i.e GuestRegionMapping entries).
        let backend_mappings = serde_json::to_string(&self.regions).unwrap();

        send_payload(
            &mut socket,
            backend_mappings.as_bytes(),
            // The other process gets its own copies of the fds: a userfaultfd to serve our page
            // faults with, the guest memory memfd to read and write our memory through, or
            // both.
            //
            // Firecracker does not watch that process. When a userfaultfd is among the fds
            // and the process crashes/exits, nobody serves page faults anymore.
            //
            // To tackle this scenario, the page fault handler can notify Firecracker of any
            // crashes/exits. There is no need for Firecracker to explicitly send its process ID.
            // The external process can obtain Firecracker's PID by calling `getsockopt` with
            // `libc::SO_PEERCRED` option like so:
            //
            // let mut val = libc::ucred { pid: 0, gid: 0, uid: 0 };
            // let mut ucred_size: u32 = mem::size_of::<libc::ucred>() as u32;
            // libc::getsockopt(
            //      socket.as_raw_fd(),
            //      libc::SOL_SOCKET,
            //      libc::SO_PEERCRED,
            //      &mut val as *mut _ as *mut _,
            //      &mut ucred_size as *mut libc::socklen_t,
            // );
            //
            // Per this linux man page: https://man7.org/linux/man-pages/man7/unix.7.html,
            // `SO_PEERCRED` returns the credentials (PID, UID and GID) of the peer process
            // connected to this socket. The returned credentials are those that were in effect
            // at the time of the `connect` call.
            //
            // Moreover, Firecracker holds a copy of each fd as well. Even if the page fault
            // handler process does not tear down Firecracker when necessary, the uffd is still
            // alive but with no one to serve faults, leading to guest freeze. The memfd stays
            // valid too, so a microVM that only shares its memory keeps running.
            fds,
            HANDSHAKE_SEND_TIMEOUT,
        )?;

        // We prevent Rust from closing the socket file descriptor to avoid a potential race
        // condition between the mappings message and the connection shutdown. If the latter
        // arrives at the backend first, the backend never sees the mappings.
        forget(socket);

        Ok(())
    }
}

/// Receives one handshake on `listener`: the message and the fds that came with it.
#[cfg(test)]
pub(crate) fn receive_handshake(
    listener: &std::os::unix::net::UnixListener,
) -> (Vec<GuestRegionMapping>, Vec<std::fs::File>) {
    use std::os::unix::io::FromRawFd;

    let (stream, _) = listener.accept().expect("Cannot listen on UDS socket");

    let mut message_buf = [0u8; 1024];
    let mut fds = [-1; 3];
    let mut iovecs = [libc::iovec {
        iov_base: message_buf.as_mut_ptr().cast(),
        iov_len: message_buf.len(),
    }];
    // SAFETY: `iovecs` points into `message_buf`, which outlives the call.
    let (bytes_read, fd_count) = unsafe {
        stream
            .recv_with_fds(&mut iovecs, &mut fds)
            .expect("Cannot recv_with_fds")
    };
    let files = fds[..fd_count]
        .iter()
        // SAFETY: the kernel just gave us these fds; nobody else owns them.
        .map(|&fd| unsafe { std::fs::File::from_raw_fd(fd) })
        .collect();
    (
        serde_json::from_slice(&message_buf[..bytes_read]).unwrap(),
        files,
    )
}

#[cfg(test)]
mod tests {
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixListener;

    use vm_memory::GuestAddress;
    use vmm_sys_util::tempfile::TempFile;

    use super::*;
    use crate::vstate::memory;

    struct PartialHandshakeSocket {
        first_write_len: usize,
        payload: Vec<u8>,
        sent_fds: Vec<RawFd>,
        write_timeouts: Vec<Option<Duration>>,
        remaining_writes: usize,
        remaining_error: Option<io::ErrorKind>,
    }

    impl HandshakeSocket for PartialHandshakeSocket {
        fn set_write_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
            self.write_timeouts.push(timeout);
            Ok(())
        }

        fn send_with_fds_once(
            &mut self,
            payload: &[u8],
            fds: &[RawFd],
        ) -> Result<usize, vmm_sys_util::errno::Error> {
            let recorded = self.first_write_len.min(payload.len());
            self.payload.extend_from_slice(&payload[..recorded]);
            self.sent_fds.extend_from_slice(fds);
            Ok(self.first_write_len)
        }

        fn write_some(&mut self, payload: &[u8]) -> io::Result<usize> {
            self.remaining_writes += 1;
            if let Some(error_kind) = self.remaining_error {
                return Err(io::Error::from(error_kind));
            }
            self.payload.extend_from_slice(payload);
            Ok(payload.len())
        }
    }

    #[test]
    fn test_uffd_handshake_completes_partial_send() {
        let expected = b"complete mappings payload";
        let sent_fd = 42;
        let mut socket = PartialHandshakeSocket {
            first_write_len: 5,
            payload: Vec::new(),
            sent_fds: Vec::new(),
            write_timeouts: Vec::new(),
            remaining_writes: 0,
            remaining_error: None,
        };

        send_payload(
            &mut socket,
            expected,
            &[sent_fd],
            HANDSHAKE_SEND_TIMEOUT,
        )
        .unwrap();

        assert_eq!(socket.payload, expected);
        assert_eq!(socket.sent_fds, [sent_fd]);
        // The tail write gets whatever is left of the one deadline.
        assert_eq!(socket.write_timeouts.len(), 2);
        assert_eq!(
            socket.write_timeouts[0],
            Some(HANDSHAKE_SEND_TIMEOUT)
        );
        assert!(socket.write_timeouts[1].unwrap() <= HANDSHAKE_SEND_TIMEOUT);
        assert_eq!(socket.remaining_writes, 1);
    }

    #[test]
    fn test_uffd_handshake_full_send_has_no_plain_tail() {
        let expected = b"complete mappings payload";
        let sent_fd = 42;
        let mut socket = PartialHandshakeSocket {
            first_write_len: expected.len(),
            payload: Vec::new(),
            sent_fds: Vec::new(),
            write_timeouts: Vec::new(),
            remaining_writes: 0,
            remaining_error: None,
        };

        send_payload(
            &mut socket,
            expected,
            &[sent_fd],
            HANDSHAKE_SEND_TIMEOUT,
        )
        .unwrap();

        assert_eq!(socket.payload, expected);
        assert_eq!(socket.sent_fds, [sent_fd]);
        assert_eq!(socket.remaining_writes, 0);
    }

    #[test]
    fn test_uffd_handshake_rejects_invalid_send_lengths() {
        let expected = b"complete mappings payload";
        for (first_write_len, error_kind) in [
            (0, io::ErrorKind::WriteZero),
            (expected.len() + 1, io::ErrorKind::InvalidData),
        ] {
            let mut socket = PartialHandshakeSocket {
                first_write_len,
                payload: Vec::new(),
                sent_fds: Vec::new(),
                write_timeouts: Vec::new(),
                remaining_writes: 0,
                remaining_error: None,
            };

            let error = send_payload(
                &mut socket,
                expected,
                &[42],
                HANDSHAKE_SEND_TIMEOUT,
            )
            .unwrap_err();

            assert!(matches!(
                error,
                HandshakeError::SendPayload(error) if error.kind() == error_kind
            ));
            assert_eq!(socket.sent_fds, [42]);
            assert_eq!(socket.remaining_writes, 0);
        }
    }

    #[test]
    fn test_uffd_handshake_propagates_plain_tail_error() {
        let expected = b"complete mappings payload";
        let mut socket = PartialHandshakeSocket {
            first_write_len: 5,
            payload: Vec::new(),
            sent_fds: Vec::new(),
            write_timeouts: Vec::new(),
            remaining_writes: 0,
            remaining_error: Some(io::ErrorKind::BrokenPipe),
        };

        let error = send_payload(
            &mut socket,
            expected,
            &[42],
            HANDSHAKE_SEND_TIMEOUT,
        )
        .unwrap_err();

        assert!(matches!(
            error,
            HandshakeError::SendPayload(error)
                if error.kind() == io::ErrorKind::BrokenPipe
        ));
        assert_eq!(socket.payload, &expected[..5]);
        assert_eq!(socket.sent_fds, [42]);
        assert_eq!(socket.remaining_writes, 1);
    }

    #[test]
    fn test_uffd_handshake_bounds_the_whole_send() {
        // A peer that drains one byte at a time never trips a per-write timeout, so the deadline
        // has to cover the whole mappings reply.
        struct SlowTailSocket {
            tail_writes: usize,
        }

        impl HandshakeSocket for SlowTailSocket {
            fn set_write_timeout(&mut self, _timeout: Option<Duration>) -> io::Result<()> {
                Ok(())
            }

            fn send_with_fds_once(
                &mut self,
                _payload: &[u8],
                _fds: &[RawFd],
            ) -> Result<usize, vmm_sys_util::errno::Error> {
                Ok(1)
            }

            fn write_some(&mut self, _payload: &[u8]) -> io::Result<usize> {
                self.tail_writes += 1;
                std::thread::sleep(Duration::from_millis(2));
                Ok(1)
            }
        }

        let payload = vec![b'x'; 1000];
        let mut socket = SlowTailSocket { tail_writes: 0 };
        let error =
            send_payload(&mut socket, &payload, &[42], Duration::from_millis(20)).unwrap_err();

        assert!(
            matches!(error, HandshakeError::Timeout),
            "{error}"
        );
        assert!(
            socket.tail_writes < payload.len() - 1,
            "{} tail writes",
            socket.tail_writes
        );
    }

    #[test]
    fn test_uffd_handshake_maps_write_timeout() {
        let expected = b"complete mappings payload";
        let mut socket = PartialHandshakeSocket {
            first_write_len: 5,
            payload: Vec::new(),
            sent_fds: Vec::new(),
            write_timeouts: Vec::new(),
            remaining_writes: 0,
            remaining_error: Some(io::ErrorKind::TimedOut),
        };

        let error = send_payload(
            &mut socket,
            expected,
            &[42],
            HANDSHAKE_SEND_TIMEOUT,
        )
        .unwrap_err();

        assert!(matches!(
            error,
            HandshakeError::Timeout
        ));
        assert_eq!(socket.sent_fds, [42]);
        assert_eq!(socket.remaining_writes, 1);
    }

    #[test]
    fn test_handshake_new() {
        let regions = [
            (GuestAddress(0), 0x20000),
            (GuestAddress(0x100000), 0x10000),
        ];
        let guest_memory = memory::anonymous(&regions, false, HugePageConfig::None).unwrap();

        let handshake = Handshake::new(guest_memory.iter(), HugePageConfig::None);
        let regions = &handshake.regions;

        assert_eq!(regions.len(), 2);
        assert_eq!(
            regions[0].base_host_virt_addr,
            guest_memory[0].as_ptr() as u64
        );
        assert_eq!(regions[0].size, 0x20000);
        assert_eq!(regions[0].offset, 0);
        assert_eq!(regions[0].page_size, HugePageConfig::None.page_size());
        // Regions are contiguous in the memory file, whatever the gap between them in guest
        // physical memory.
        assert_eq!(
            regions[1].base_host_virt_addr,
            guest_memory[1].as_ptr() as u64
        );
        assert_eq!(regions[1].size, 0x10000);
        assert_eq!(regions[1].offset, 0x20000);
    }

    #[test]
    fn test_handshake_send() {
        #[allow(deprecated)]
        let handshake = Handshake {
            regions: vec![
                GuestRegionMapping {
                    base_host_virt_addr: 0,
                    size: 0x100000,
                    offset: 0,
                    page_size: HugePageConfig::None.page_size(),
                    page_size_kib: HugePageConfig::None.page_size(),
                },
                GuestRegionMapping {
                    base_host_virt_addr: 0x100000,
                    size: 0x200000,
                    offset: 0,
                    page_size: HugePageConfig::Hugetlbfs2M.page_size(),
                    page_size_kib: HugePageConfig::Hugetlbfs2M.page_size(),
                },
            ],
        };

        let uds_path = TempFile::new().unwrap();
        let uds_path = uds_path.as_path();
        std::fs::remove_file(uds_path).unwrap();

        let listener = UnixListener::bind(uds_path).expect("Cannot bind to socket path");

        let fds = [std::io::stdin().as_raw_fd(), std::io::stdout().as_raw_fd()];
        handshake.send(uds_path, &fds).unwrap();

        let (deserialized, files) = receive_handshake(&listener);
        assert_eq!(handshake.regions, deserialized);
        assert_eq!(files.len(), 2);
    }
}
