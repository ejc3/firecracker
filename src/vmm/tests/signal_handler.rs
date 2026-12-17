// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::tests_outside_test_module)]

//! A signal that ends the process does so when the interrupted thread holds a lock the handler
//! could want. The allocator below stands for libc's: it has one lock, and while it is armed its
//! next allocation is interrupted with that lock held. A handler that allocates then waits for
//! its own thread, and the process hangs with nothing in the log.
//!
//! Each case runs in a process of its own, this test binary with [`CASE`] set.

use std::alloc::{GlobalAlloc, Layout, System};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::{Duration, Instant};

use libc::{SIGBUS, SIGHUP, SIGILL, SIGSEGV, SIGSYS, SIGXCPU, SIGXFSZ, c_int};
use vmm::FcExitCode;
use vmm::logger::{LOGGER, LoggerConfig, METRICS, error_unrestricted};
use vmm::signal_handler::register_signal_handlers;
use vmm::vmm_config::metrics::{MetricsConfig, init_metrics};

/// `<where> <signal> <directory>` of the case a child runs.
const CASE: &str = "FC_SIGNAL_HANDLER_CASE";

struct InterruptedAllocator;

static LOCKED: AtomicBool = AtomicBool::new(false);
/// The signal that interrupts the next allocation, or 0.
static ARMED: AtomicI32 = AtomicI32::new(0);

fn lock() {
    while LOCKED.swap(true, Ordering::Acquire) {
        std::thread::yield_now();
    }
}

fn unlock() {
    LOCKED.store(false, Ordering::Release);
}

// SAFETY: every call goes to `System` with the caller's arguments.
unsafe impl GlobalAlloc for InterruptedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        lock();
        let signal = ARMED.swap(0, Ordering::Relaxed);
        if signal != 0 {
            interrupt(signal);
        }
        // SAFETY: the caller's contract.
        let block = unsafe { System.alloc(layout) };
        unlock();
        block
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        lock();
        // SAFETY: the caller's contract.
        unsafe { System.dealloc(block, layout) };
        unlock();
    }
}

#[global_allocator]
static ALLOCATOR: InterruptedAllocator = InterruptedAllocator;

/// Delivers `signal` to this thread, SIGSYS as a call that a seccomp filter refuses.
fn interrupt(signal: c_int) {
    if signal == SIGSYS {
        // SAFETY: the filter of `refuse_calls` stops the call.
        unsafe { libc::syscall(libc::SYS_mprotect, 0, 0, 0) };
    } else {
        // SAFETY: `raise` has no preconditions.
        unsafe { libc::raise(signal) };
    }
}

/// The length of the one property in the metrics. It is longer than the buffers of the metrics
/// writer and of a handler's line, so the writer passes it to `write` as it is.
const PROPERTY: u32 = 5000;

/// Installs a filter that refuses `mprotect` and a `write` of [`PROPERTY`] bytes.
fn refuse_calls() {
    let statement = |code: u32, k: u32, jt, jf| libc::sock_filter {
        code: u16::try_from(code).unwrap(),
        jt,
        jf,
        k,
    };
    let number = |call| u32::try_from(call).unwrap();
    let load = libc::BPF_LD | libc::BPF_W | libc::BPF_ABS;
    let equals = libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K;
    let end = libc::BPF_RET | libc::BPF_K;
    // The number of the call is the first word of `seccomp_data`, and the low word of its third
    // argument is at 32.
    let mut filter = [
        statement(load, 0, 0, 0),
        statement(equals, number(libc::SYS_mprotect), 3, 0),
        statement(equals, number(libc::SYS_write), 0, 3),
        statement(load, 32, 0, 0),
        statement(equals, PROPERTY, 0, 1),
        statement(end, libc::SECCOMP_RET_TRAP, 0, 0),
        statement(end, libc::SECCOMP_RET_ALLOW, 0, 0),
    ];
    let program = libc::sock_fprog {
        len: u16::try_from(filter.len()).unwrap(),
        filter: filter.as_mut_ptr(),
    };
    // SAFETY: `program` describes `filter`, and both live until the calls return.
    unsafe {
        assert_eq!(libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
        assert_eq!(
            libc::prctl(
                libc::PR_SET_SECCOMP,
                libc::SECCOMP_MODE_FILTER,
                &raw const program
            ),
            0
        );
    }
}

/// What the child does. It returns only if no signal ended it.
fn run_case(case: &str) {
    let mut words = case.splitn(3, ' ');
    let place = words.next().unwrap();
    let signal: c_int = words.next().unwrap().parse().unwrap();
    let dir = Path::new(words.next().unwrap());

    LOGGER.init().unwrap();
    LOGGER
        .update(LoggerConfig {
            log_path: Some(dir.join("log")),
            level: None,
            show_level: Some(true),
            show_log_origin: Some(true),
            module: None,
        })
        .unwrap();
    init_metrics(MetricsConfig {
        metrics_path: dir.join("metrics"),
        emit_id: true,
        properties: Some([("k".to_string(), "v".repeat(PROPERTY as usize))].into()),
    })
    .unwrap();
    register_signal_handlers().unwrap();
    if signal == SIGSYS {
        refuse_calls();
    }

    match place {
        "allocator" => {
            ARMED.store(signal, Ordering::Relaxed);
            drop(std::hint::black_box(Box::new(1u64)));
        }
        "log" => {
            ARMED.store(signal, Ordering::Relaxed);
            error_unrestricted!("a line that is interrupted");
        }
        "logger-update" => {
            let _guard = LOGGER.0.write().unwrap();
            interrupt(signal);
        }
        "metrics" => {
            // When the filter refuses the property, the thread holds the lock of the metrics and
            // the file holds the line up to the property.
            METRICS.write().unwrap();
        }
        other => panic!("no case {other}"),
    }
    // Or the panic of the caller would allocate and be interrupted.
    ARMED.store(0, Ordering::Relaxed);
}

/// Runs one case and returns how the child ended, its log and its metrics. A child that has not
/// ended after 10 s is killed, which is the `None`.
fn child(place: &str, signal: c_int) -> (Option<ExitStatus>, String, String) {
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "fc-signal-{}-{place}-{signal}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["log", "metrics"] {
        std::fs::write(dir.join(file), "").unwrap();
    }
    let mut child = Command::new(std::env::current_exe().unwrap());
    child
        .args(["--exact", "a_deadly_signal_ends_the_process", "--nocapture"])
        .env(CASE, format!("{place} {signal} {}", dir.display()))
        .stdin(Stdio::null())
        .stdout(Stdio::null());
    // SAFETY: `prctl` is safe between fork and exec.
    unsafe {
        child.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        })
    };
    let mut child = child.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status);
        }
        if Instant::now() > deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            break None;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let read = |file| std::fs::read_to_string(dir.join(file)).unwrap();
    let (log, metrics) = (read("log"), read("metrics"));
    std::fs::remove_dir_all(&dir).unwrap();
    (status, log, metrics)
}

#[test]
fn a_deadly_signal_ends_the_process() {
    if let Ok(case) = std::env::var(CASE) {
        run_case(&case);
        panic!("the signal did not end the process: {case}");
    }

    let signals = [
        (SIGSYS, FcExitCode::BadSyscall, "num_faults"),
        (SIGBUS, FcExitCode::SIGBUS, "sigbus"),
        (SIGSEGV, FcExitCode::SIGSEGV, "sigsegv"),
        (SIGXFSZ, FcExitCode::SIGXFSZ, "sigxfsz"),
        (SIGXCPU, FcExitCode::SIGXCPU, "sigxcpu"),
        (SIGHUP, FcExitCode::SIGHUP, "sighup"),
        (SIGILL, FcExitCode::SIGILL, "sigill"),
    ];
    let places = ["allocator", "log", "logger-update", "metrics"];
    let mut failed = Vec::new();
    for (signal, code, metric) in signals {
        for place in places {
            // The allocator is where each signal differs; one signal is enough for the others.
            if place != "allocator" && signal != SIGSYS {
                continue;
            }
            let (status, log, metrics) = child(place, signal);
            let case = format!("signal {signal} in {place}");
            let Some(status) = status else {
                failed.push(format!("{case}: still running after 10 s, its log: {log:?}"));
                continue;
            };
            assert_eq!(status.code(), Some(code as i32), "{case}: {log}");
            assert!(
                log.contains(&format!(
                    "Shutting down VM after intercepting signal {signal}, code "
                )),
                "{case}: {log}"
            );
            if signal == SIGSYS {
                let call = if place == "metrics" {
                    libc::SYS_write
                } else {
                    libc::SYS_mprotect
                };
                let named =
                    format!("Shutting down VM after intercepting a bad syscall ({call}).");
                assert!(log.contains(&named), "{case}: {log}");
            }
            let line = metrics.lines().last().expect("a line of metrics");
            let line: serde_json::Value = serde_json::from_str(line).expect(line);
            let object = if signal == SIGSYS {
                "seccomp"
            } else {
                "signals"
            };
            assert_eq!(line[object][metric], 1, "{case}: {line}");
            assert_eq!(line["id"], "anonymous-instance", "{case}: {line}");
            assert_eq!(line["properties"]["k"], "v".repeat(PROPERTY as usize), "{case}: {line}");
            let thread = "Z [anonymous-instance:a_deadly_signal_ends_the_process:ERROR:src/vmm/";
            assert!(log.contains(thread), "{case}: {log}");
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
