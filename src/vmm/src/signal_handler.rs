// Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Handlers of the signals that end the process.
//!
//! A handler runs on the interrupted thread, at any instruction. That thread may be inside
//! `malloc` or hold the lock of the logger or of the metrics, so nothing here allocates or takes
//! a lock: the thread would wait for itself, and every thread that allocates would wait behind
//! it. A handler formats into a buffer on its stack and calls `write`.

use std::fmt::{self, Write};
use std::os::fd::RawFd;

use libc::{
    SIGBUS, SIGHUP, SIGILL, SIGPIPE, SIGSEGV, SIGSYS, SIGXCPU, SIGXFSZ, c_int, c_void, siginfo_t,
};

use crate::FcExitCode;
use crate::logger::{DEFAULT_INSTANCE_ID, INSTANCE_ID, IncMetric, METRICS, SIGNAL_LOG, StoreMetric};
use crate::utils::signal::register_signal_handler;

// The offset of `si_syscall` (offending syscall identifier) within the siginfo structure
// expressed as an `(u)int*`.
// Offset `6` for an `i32` field means that the needed information is located at `6 * sizeof(i32)`.
// See /usr/include/linux/signal.h for the C struct definition.
// See https://github.com/rust-lang/libc/issues/716 for why the offset is different in Rust.
const SI_OFF_SYSCALL: isize = 6;

const SYS_SECCOMP_CODE: i32 = 1;

/// One line of text on the stack. What does not fit is cut off.
struct Line {
    buf: [u8; 1024],
    len: usize,
}

impl Line {
    fn new() -> Self {
        Line {
            buf: [0; 1024],
            len: 0,
        }
    }

    fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// The line, ended by a newline.
    fn end(&mut self) -> &[u8] {
        self.buf[self.len] = b'\n';
        &self.buf[..=self.len]
    }
}

/// Writes `bytes` to `fd`. A descriptor that takes nothing (a full pipe) loses them.
fn write_bytes(fd: RawFd, mut bytes: &[u8]) {
    while !bytes.is_empty() {
        // SAFETY: `bytes` is valid for reads of its length.
        let written = unsafe { libc::write(fd, bytes.as_ptr().cast(), bytes.len()) };
        match usize::try_from(written) {
            Ok(0) => return,
            Ok(written) => bytes = &bytes[written..],
            Err(_) => {
                // SAFETY: `errno` is a location of this thread.
                if unsafe { *libc::__errno_location() } != libc::EINTR {
                    return;
                }
            }
        }
    }
}

impl Write for Line {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        // One byte stays free for the newline.
        let free = self.buf.len() - 1 - self.len;
        let taken = text.floor_char_boundary(free);
        self.buf[self.len..self.len + taken].copy_from_slice(&text.as_bytes()[..taken]);
        self.len += taken;
        Ok(())
    }
}

fn realtime() -> libc::timespec {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `now` is valid for writes.
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut now) };
    now
}

/// Year, month and day of a day counted from 1970-01-01, in UTC. `localtime_r`, which the logger
/// uses, takes a lock and may read the time zone file.
fn civil_date(days: i64) -> (i64, i64, i64) {
    // Counted from 0000-03-01, so that a leap day is the last day of its year.
    let days = days + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month + 2) / 5 + 1;
    let (month, next_year) = if month < 10 {
        (month + 3, 0)
    } else {
        (month - 9, 1)
    };
    (year_of_era + era * 400 + next_year, month, day)
}

/// Writes `message` to the log in the logger's form, with the time in UTC.
fn log_line(message: fmt::Arguments) {
    let Some(fd) = SIGNAL_LOG.fd() else {
        return;
    };
    let now = realtime();
    let (year, month, day) = civil_date(now.tv_sec.div_euclid(86_400));
    let second = now.tv_sec.rem_euclid(86_400);
    let id = INSTANCE_ID.get().map_or(DEFAULT_INSTANCE_ID, String::as_str);
    // This takes a reference to what std keeps for the thread. It would allocate on a thread that
    // std did not start, and Firecracker has none. For the main thread see
    // `register_signal_handlers`.
    let thread = std::thread::current();
    let mut line = Line::new();
    // `Line` takes everything it is given, so the result says nothing.
    let _ = write!(
        line,
        "{year}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:09}Z [{id}:{}{}",
        second / 3600,
        second / 60 % 60,
        second % 60,
        now.tv_nsec,
        thread.name().unwrap_or("-"),
        if SIGNAL_LOG.show_level() {
            ":ERROR"
        } else {
            ""
        },
    );
    if SIGNAL_LOG.show_log_origin() {
        let _ = write!(line, ":{}:{}", file!(), line!());
    }
    let _ = write!(line, "] {message}");
    write_bytes(fd, line.end());
}

/// Writes the counts of the signals as a line of metrics. The other metrics keep the values of
/// their last flush: collecting them takes locks and allocates.
fn write_signal_metrics() {
    let Some(fd) = METRICS.fd() else {
        return;
    };
    let now = realtime();
    let signals = &METRICS.signals;
    let mut line = Line::new();
    if METRICS.is_writing() {
        // The interrupted thread, or another one, may have written a part of its line.
        let _ = line.write_str("\n");
    }
    let _ = write!(
        line,
        "{{\"utc_timestamp_ms\":{},",
        now.tv_sec * 1000 + now.tv_nsec / 1_000_000
    );
    if METRICS.id.enabled() {
        // The characters of an instance id need no escape.
        let id = INSTANCE_ID.get().map_or(DEFAULT_INSTANCE_ID, String::as_str);
        let _ = write!(line, "\"id\":\"{id}\",");
    }
    if let Some(properties) = METRICS.properties.json() {
        // They can be longer than a `Line`.
        let _ = line.write_str("\"properties\":");
        write_bytes(fd, line.bytes());
        write_bytes(fd, properties.as_bytes());
        line = Line::new();
        let _ = line.write_str(",");
    }
    let _ = write!(
        line,
        "\"seccomp\":{{\"num_faults\":{}}},\"signals\":{{\"sigbus\":{},\"sigsegv\":{},\
         \"sigxfsz\":{},\"sigxcpu\":{},\"sigpipe\":{},\"sighup\":{},\"sigill\":{}}}}}",
        METRICS.seccomp.num_faults.fetch(),
        signals.sigbus.fetch(),
        signals.sigsegv.fetch(),
        signals.sigxfsz.fetch(),
        signals.sigxcpu.fetch(),
        signals.sigpipe.fetch_diff(),
        signals.sighup.fetch(),
        signals.sigill.fetch(),
    );
    write_bytes(fd, line.end());
}

fn exit_with_code(exit_code: FcExitCode) -> ! {
    write_signal_metrics();
    // SAFETY: Safe because we're terminating the process anyway.
    unsafe { libc::_exit(exit_code as i32) };
}

macro_rules! generate_handler {
    ($fn_name:ident ,$signal_name:ident, $exit_code:ident, $signal_metric:expr, $body:ident) => {
        #[inline(always)]
        extern "C" fn $fn_name(num: c_int, info: *mut siginfo_t, _unused: *mut c_void) {
            // SAFETY: Safe because we're just reading some fields from a supposedly valid argument.
            let si_signo = unsafe { (*info).si_signo };
            // SAFETY: Safe because we're just reading some fields from a supposedly valid argument.
            let si_code = unsafe { (*info).si_code };

            if num != si_signo || num != $signal_name {
                exit_with_code(FcExitCode::UnexpectedError);
            }
            $signal_metric.store(1);

            log_line(format_args!(
                "Shutting down VM after intercepting signal {si_signo}, code {si_code}."
            ));

            $body(si_code, info);

            exit_with_code(FcExitCode::$exit_code);
        }
    };
}

fn log_sigsys_err(si_code: c_int, info: *mut siginfo_t) {
    if si_code != SYS_SECCOMP_CODE {
        // We received a SIGSYS for a reason other than `bad syscall`.
        exit_with_code(FcExitCode::UnexpectedError);
    }

    // SAFETY: Other signals which might do async unsafe things incompatible with the rest of this
    // function are blocked due to the sa_mask used when registering the signal handler.
    let syscall = unsafe { *(info as *const i32).offset(SI_OFF_SYSCALL) };
    log_line(format_args!(
        "Shutting down VM after intercepting a bad syscall ({syscall})."
    ));
}

fn empty_fn(_si_code: c_int, _info: *mut siginfo_t) {}

generate_handler!(
    sigxfsz_handler,
    SIGXFSZ,
    SIGXFSZ,
    METRICS.signals.sigxfsz,
    empty_fn
);

generate_handler!(
    sigxcpu_handler,
    SIGXCPU,
    SIGXCPU,
    METRICS.signals.sigxcpu,
    empty_fn
);

generate_handler!(
    sigbus_handler,
    SIGBUS,
    SIGBUS,
    METRICS.signals.sigbus,
    empty_fn
);

generate_handler!(
    sigsegv_handler,
    SIGSEGV,
    SIGSEGV,
    METRICS.signals.sigsegv,
    empty_fn
);

generate_handler!(
    sigsys_handler,
    SIGSYS,
    BadSyscall,
    METRICS.seccomp.num_faults,
    log_sigsys_err
);

generate_handler!(
    sighup_handler,
    SIGHUP,
    SIGHUP,
    METRICS.signals.sighup,
    empty_fn
);
generate_handler!(
    sigill_handler,
    SIGILL,
    SIGILL,
    METRICS.signals.sigill,
    empty_fn
);

#[inline(always)]
extern "C" fn sigpipe_handler(num: c_int, info: *mut siginfo_t, _unused: *mut c_void) {
    // Just record the metric and allow the process to continue, the EPIPE error needs
    // to be handled at caller level.

    // SAFETY: Safe because we're just reading some fields from a supposedly valid argument.
    let si_signo = unsafe { (*info).si_signo };

    if num != si_signo || num != SIGPIPE {
        return;
    }

    // Do not log here: the write that raised SIGPIPE is usually a log write.
    METRICS.signals.sigpipe.inc();
}

/// Registers all the required signal handlers.
///
/// Custom handlers are installed for: `SIGBUS`, `SIGSEGV`, `SIGSYS`
/// `SIGXFSZ` `SIGXCPU` `SIGPIPE` `SIGHUP` and `SIGILL`.
pub fn register_signal_handlers() -> vmm_sys_util::errno::Result<()> {
    // The first call may allocate what std keeps for the main thread. A handler must not.
    let _ = std::thread::current();

    // Call to unsafe register_signal_handler which is considered unsafe because it will
    // register a signal handler which will be called in the current thread and will interrupt
    // whatever work is done on the current thread, so we have to keep in mind that the registered
    // signal handler must only do async-signal-safe operations.
    register_signal_handler(SIGSYS, sigsys_handler)?;
    register_signal_handler(SIGBUS, sigbus_handler)?;
    register_signal_handler(SIGSEGV, sigsegv_handler)?;
    register_signal_handler(SIGXFSZ, sigxfsz_handler)?;
    register_signal_handler(SIGXCPU, sigxcpu_handler)?;
    register_signal_handler(SIGPIPE, sigpipe_handler)?;
    register_signal_handler(SIGHUP, sighup_handler)?;
    register_signal_handler(SIGILL, sigill_handler)?;
    Ok(())
}
