// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::tests_outside_test_module)]

//! Firecracker runs on the kernel's global futex hash (`use_global_futex_hash` in main.rs), and
//! starts all the same on a kernel that refuses the call.

use std::io;
use std::os::unix::fs::FileExt;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const PR_FUTEX_HASH: libc::c_int = 78;
const PR_FUTEX_HASH_GET_SLOTS: libc::c_ulong = 2;
const REFUSED: &str = "Could not switch to the global futex hash";

struct Vmm {
    child: Child,
    dir: PathBuf,
}

impl Drop for Vmm {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Vmm {
    /// A Firecracker whose API thread runs. With `refuse`, its `PR_FUTEX_HASH` calls fail with
    /// that errno.
    fn start(name: &str, refuse: Option<i32>) -> Vmm {
        let dir = std::env::temp_dir().join(format!("fc-futex-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let socket = dir.join("api.sock");
        let log = dir.join("log");
        std::fs::File::create(&log).unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_firecracker"));
        command
            .arg("--api-sock")
            .arg(&socket)
            .arg("--log-path")
            .arg(&log)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Some(errno) = refuse {
            // SAFETY: the closure makes two system calls and allocates nothing.
            unsafe { command.pre_exec(move || refuse_futex_hash(errno)) };
        }
        let mut vmm = Vmm {
            child: command.spawn().unwrap(),
            dir,
        };
        // The API thread binds the socket.
        let deadline = Instant::now() + Duration::from_secs(120);
        while !socket.exists() {
            assert_eq!(vmm.child.try_wait().unwrap(), None, "Firecracker exited");
            assert!(Instant::now() < deadline, "the API socket never appeared");
            std::thread::sleep(Duration::from_millis(10));
        }
        vmm
    }

    fn refusals_logged(&self) -> usize {
        let log = std::fs::read_to_string(self.dir.join("log")).unwrap();
        assert!(log.contains("Running Firecracker"), "no log: {log:?}");
        log.matches(REFUSED).count()
    }
}

/// A seccomp filter on this process that answers `prctl(PR_FUTEX_HASH, ..)` with `errno`.
fn refuse_futex_hash(errno: i32) -> io::Result<()> {
    let load = |offset| (libc::BPF_LD | libc::BPF_W | libc::BPF_ABS, 0, 0, offset);
    let skip_unless = |value, skip| (libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K, 0, skip, value);
    let answer = |action| (libc::BPF_RET | libc::BPF_K, 0, 0, action);
    // struct seccomp_data: the call's number is at 0, the low half of its first argument at 16.
    let program = [
        load(0),
        skip_unless(u32::try_from(libc::SYS_prctl).unwrap(), 3),
        load(16),
        skip_unless(PR_FUTEX_HASH.cast_unsigned(), 1),
        answer(libc::SECCOMP_RET_ERRNO | errno.cast_unsigned()),
        answer(libc::SECCOMP_RET_ALLOW),
    ]
    .map(|(code, jt, jf, k)| libc::sock_filter {
        code: u16::try_from(code).unwrap(),
        jt,
        jf,
        k,
    });
    let filter = libc::sock_fprog {
        len: u16::try_from(program.len()).unwrap(),
        filter: program.as_ptr().cast_mut(),
    };
    // SAFETY: `filter` points to `program`, which outlives the calls.
    let rc = unsafe {
        libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
            | libc::prctl(libc::PR_SET_SECCOMP, libc::SECCOMP_MODE_FILTER, &filter)
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// The address of a system call instruction in the vDSO of `pid`.
fn syscall_instruction(pid: i32) -> u64 {
    #[cfg(target_arch = "x86_64")]
    const SYSCALL: &[u8] = &[0x0f, 0x05];
    #[cfg(target_arch = "aarch64")]
    const SYSCALL: &[u8] = &[0x01, 0x00, 0x00, 0xd4]; // svc #0

    let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).unwrap();
    let vdso = maps.lines().find(|line| line.ends_with("[vdso]")).unwrap();
    let (start, end) = vdso.split_once(' ').unwrap().0.split_once('-').unwrap();
    let start = u64::from_str_radix(start, 16).unwrap();
    let end = u64::from_str_radix(end, 16).unwrap();
    let mut code = vec![0; usize::try_from(end - start).unwrap()];
    let memory = std::fs::File::open(format!("/proc/{pid}/mem")).unwrap();
    memory.read_exact_at(&mut code, start).unwrap();
    let at = code
        .windows(SYSCALL.len())
        .position(|bytes| bytes == SYSCALL)
        .expect("no system call in the vDSO");
    start + u64::try_from(at).unwrap()
}

/// What `prctl(PR_FUTEX_HASH, PR_FUTEX_HASH_GET_SLOTS)` returns in the main thread of `pid`, a
/// child of this process, or a negative errno. The answer covers the calling process only, so
/// the thread is made to call it. It does not get its registers back: kill it afterwards.
fn futex_hash_slots(pid: i32) -> i64 {
    fn ptrace(request: libc::c_uint, pid: i32, addr: usize, data: usize) {
        // SAFETY: `data` is 0, options, or the address of an iovec over live registers.
        let rc = unsafe { libc::ptrace(request, pid, addr, data) };
        assert_eq!(rc, 0, "ptrace {request:#x}: {}", io::Error::last_os_error());
    }
    fn wait_stopped(pid: i32) {
        let mut status = 0;
        // SAFETY: `status` is a live integer.
        let waited = unsafe { libc::waitpid(pid, &mut status, libc::__WALL) };
        assert_eq!(waited, pid, "waitpid: {}", io::Error::last_os_error());
        assert!(libc::WIFSTOPPED(status), "not stopped: {status:#x}");
    }
    // SAFETY: the registers are plain integers.
    let mut regs: libc::user_regs_struct = unsafe { std::mem::zeroed() };
    let mut iov = libc::iovec {
        iov_base: std::ptr::addr_of_mut!(regs).cast(),
        iov_len: std::mem::size_of_val(&regs),
    };
    let iov = std::ptr::addr_of_mut!(iov) as usize;
    let general = usize::try_from(libc::NT_PRSTATUS).unwrap();

    ptrace(libc::PTRACE_SEIZE, pid, 0, 0);
    ptrace(libc::PTRACE_INTERRUPT, pid, 0, 0);
    wait_stopped(pid);
    ptrace(libc::PTRACE_GETREGSET, pid, general, iov);
    let call = u64::try_from(libc::SYS_prctl).unwrap();
    let option = u64::try_from(PR_FUTEX_HASH).unwrap();
    #[cfg(target_arch = "x86_64")]
    {
        regs.rip = syscall_instruction(pid);
        regs.orig_rax = u64::MAX;
        (regs.rax, regs.rdi, regs.rsi) = (call, option, PR_FUTEX_HASH_GET_SLOTS);
        (regs.rdx, regs.r10, regs.r8) = (0, 0, 0);
    }
    #[cfg(target_arch = "aarch64")]
    {
        regs.pc = syscall_instruction(pid);
        regs.regs[8] = call;
        regs.regs[..5].copy_from_slice(&[option, PR_FUTEX_HASH_GET_SLOTS, 0, 0, 0]);
    }
    ptrace(libc::PTRACE_SETREGSET, pid, general, iov);
    // To the entry of the call, then to its return.
    for _ in 0..2 {
        ptrace(libc::PTRACE_SYSCALL, pid, 0, 0);
        wait_stopped(pid);
    }
    ptrace(libc::PTRACE_GETREGSET, pid, general, iov);
    #[cfg(target_arch = "x86_64")]
    return regs.rax.cast_signed();
    #[cfg(target_arch = "aarch64")]
    return regs.regs[0].cast_signed();
}

#[test]
fn the_process_uses_the_global_futex_hash() {
    let vmm = Vmm::start("global", None);
    let pid = i32::try_from(vmm.child.id()).unwrap();
    let threads = std::fs::read_dir(format!("/proc/{pid}/task"))
        .unwrap()
        .count();
    assert!(threads >= 2, "expected the main and the API thread");

    // This process has had a second thread too, so it has a hash of its own wherever the kernel
    // gives one, and gets EINVAL where it does not.
    std::thread::spawn(|| ()).join().unwrap();
    // SAFETY: The call takes integers only.
    let own = unsafe { libc::prctl(PR_FUTEX_HASH, PR_FUTEX_HASH_GET_SLOTS, 0, 0, 0) };
    let expected = if own == -1 {
        let err = io::Error::last_os_error().raw_os_error();
        assert_eq!(err, Some(libc::EINVAL));
        -i64::from(libc::EINVAL)
    } else {
        assert!(own > 0, "this process has {own} slots");
        0
    };
    assert_eq!(futex_hash_slots(pid), expected);
    assert_eq!(vmm.refusals_logged(), 0);
}

#[test]
fn a_kernel_without_the_call_is_not_reported() {
    let vmm = Vmm::start("einval", Some(libc::EINVAL));
    assert_eq!(vmm.refusals_logged(), 0);
}

#[test]
fn another_refusal_is_logged_once() {
    let vmm = Vmm::start("eperm", Some(libc::EPERM));
    assert_eq!(vmm.refusals_logged(), 1);
}
