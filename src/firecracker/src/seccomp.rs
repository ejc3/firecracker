// Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
use std::fmt::Debug;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use vmm::seccomp::{BpfThreadMap, DeserializationError, deserialize_binary, get_empty_filters};

const ALLOWED_THREAD_CATEGORIES: [&str; 4] = ["vmm", "api", "vcpu", "blk_worker"];
const MANDATORY_THREAD_CATEGORIES: [&str; 3] = ["vmm", "api", "vcpu"];

/// Error retrieving seccomp filters.
#[derive(Debug, thiserror::Error, displaydoc::Display)]
pub enum FilterError {
    /// Filter deserialization failed: {0}
    Deserialization(DeserializationError),
    /// Invalid thread categories: {0}
    ThreadCategories(String),
    /// Missing thread category: {0}
    MissingThreadCategory(String),
    /// Filter file open error: {0}
    FileOpen(std::io::Error),
}

/// Seccomp filter configuration.
#[derive(Debug)]
pub enum SeccompConfig {
    /// Seccomp filtering disabled.
    None,
    /// Default, advanced filters.
    Advanced,
    /// Custom, user-provided filters.
    Custom(File),
}

impl SeccompConfig {
    /// Given the relevant command line args, return the appropriate config type.
    pub fn from_args<T: AsRef<Path> + Debug>(
        no_seccomp: bool,
        seccomp_filter: Option<T>,
    ) -> Result<Self, FilterError> {
        if no_seccomp {
            Ok(SeccompConfig::None)
        } else {
            match seccomp_filter {
                Some(path) => Ok(SeccompConfig::Custom(
                    File::open(path).map_err(FilterError::FileOpen)?,
                )),
                None => Ok(SeccompConfig::Advanced),
            }
        }
    }
}

/// Retrieve the appropriate filters, based on the SeccompConfig.
pub fn get_filters(config: SeccompConfig) -> Result<BpfThreadMap, FilterError> {
    match config {
        SeccompConfig::None => Ok(get_empty_filters()),
        SeccompConfig::Advanced => get_default_filters(),
        SeccompConfig::Custom(reader) => get_custom_filters(reader),
    }
}

/// Retrieve the default filters containing the syscall rules required by `Firecracker`
/// to function. The binary file is generated via the `build.rs` script of this crate.
fn get_default_filters() -> Result<BpfThreadMap, FilterError> {
    // Retrieve, at compile-time, the serialized binary filter generated with seccompiler.
    let bytes: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/seccomp_filter.bpf"));
    let map = deserialize_binary(bytes).map_err(FilterError::Deserialization)?;
    filter_thread_categories(map)
}

/// Retrieve custom seccomp filters.
fn get_custom_filters<R: Read + Debug>(reader: R) -> Result<BpfThreadMap, FilterError> {
    let map = deserialize_binary(BufReader::new(reader)).map_err(FilterError::Deserialization)?;
    filter_thread_categories(map)
}

/// Return an error if the BpfThreadMap contains invalid thread categories or omits a mandatory
/// category.
fn filter_thread_categories(map: BpfThreadMap) -> Result<BpfThreadMap, FilterError> {
    let (filters, invalid_filters): (BpfThreadMap, BpfThreadMap) = map
        .into_iter()
        .partition(|(k, _)| ALLOWED_THREAD_CATEGORIES.contains(&k.as_str()));
    if !invalid_filters.is_empty() {
        // build the error message
        let mut thread_categories_string =
            invalid_filters
                .keys()
                .fold("".to_string(), |mut acc, elem| {
                    acc.push_str(elem);
                    acc.push(',');
                    acc
                });
        thread_categories_string.pop();
        return Err(FilterError::ThreadCategories(thread_categories_string));
    }

    for &category in MANDATORY_THREAD_CATEGORIES.iter() {
        let category_string = category.to_string();
        if !filters.contains_key(&category_string) {
            return Err(FilterError::MissingThreadCategory(category_string));
        }
    }

    Ok(filters)
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsRawFd;
    use std::sync::Arc;

    use vmm::seccomp::BpfThreadMap;
    use vmm_sys_util::tempfile::TempFile;

    use super::*;

    #[test]
    fn test_get_filters() {
        let mut filters = get_empty_filters();
        assert_eq!(filters.len(), 4);
        assert!(filters.remove("vmm").is_some());
        assert!(filters.remove("api").is_some());
        assert!(filters.remove("vcpu").is_some());
        assert!(filters.remove("blk_worker").is_some());

        let mut filters = get_empty_filters();
        assert_eq!(filters.len(), 4);
        assert_eq!(filters.remove("vmm").unwrap().len(), 0);
        assert_eq!(filters.remove("api").unwrap().len(), 0);
        assert_eq!(filters.remove("vcpu").unwrap().len(), 0);
        assert_eq!(filters.remove("blk_worker").unwrap().len(), 0);

        let file = TempFile::new().unwrap().into_file();

        get_filters(SeccompConfig::Custom(file)).unwrap_err();
    }

    #[test]
    fn test_filter_thread_categories() {
        // correct categories
        let mut map = BpfThreadMap::new();
        map.insert("vcpu".to_string(), Arc::new(vec![]));
        map.insert("vmm".to_string(), Arc::new(vec![]));
        map.insert("api".to_string(), Arc::new(vec![]));
        map.insert("blk_worker".to_string(), Arc::new(vec![]));

        assert_eq!(filter_thread_categories(map).unwrap().len(), 4);

        // optional category omitted
        let mut map = BpfThreadMap::new();
        map.insert("vcpu".to_string(), Arc::new(vec![]));
        map.insert("vmm".to_string(), Arc::new(vec![]));
        map.insert("api".to_string(), Arc::new(vec![]));

        assert_eq!(filter_thread_categories(map).unwrap().len(), 3);

        // invalid categories
        let mut map = BpfThreadMap::new();
        map.insert("vcpu".to_string(), Arc::new(vec![]));
        map.insert("vmm".to_string(), Arc::new(vec![]));
        map.insert("thread1".to_string(), Arc::new(vec![]));
        map.insert("thread2".to_string(), Arc::new(vec![]));

        match filter_thread_categories(map).unwrap_err() {
            FilterError::ThreadCategories(err) => {
                assert!(err == "thread2,thread1" || err == "thread1,thread2")
            }
            _ => panic!("Expected ThreadCategories error."),
        }

        // missing category
        let mut map = BpfThreadMap::new();
        map.insert("vcpu".to_string(), Arc::new(vec![]));
        map.insert("vmm".to_string(), Arc::new(vec![]));

        match filter_thread_categories(map).unwrap_err() {
            FilterError::MissingThreadCategory(name) => assert_eq!(name, "api"),
            _ => panic!("Expected MissingThreadCategory error."),
        }
    }

    #[test]
    fn test_seccomp_config() {
        assert!(matches!(
            SeccompConfig::from_args(true, Option::<&str>::None),
            Ok(SeccompConfig::None)
        ));

        assert!(matches!(
            SeccompConfig::from_args(false, Some("/dev/null")),
            Ok(SeccompConfig::Custom(_))
        ));

        assert!(matches!(
            SeccompConfig::from_args(false, Some("invalid_path")),
            Err(FilterError::FileOpen(_))
        ));

        // test the default case, no parametes -> default advanced.
        assert!(matches!(
            SeccompConfig::from_args(false, Option::<&str>::None),
            Ok(SeccompConfig::Advanced)
        ));
    }

    /// The vmm filters shipped for musl let `mbind` through only as the call that ends the NUMA
    /// window, `mbind(addr, len, MPOL_DEFAULT, NULL, 0, 0)`: a thread under the filter cannot
    /// bind memory to another policy or have pages moved.
    #[test]
    fn the_vmm_filter_allows_mbind_only_back_to_the_default_policy() {
        let json_path = |arch: &str| {
            format!(
                "{}/../../resources/seccomp/{arch}-unknown-linux-musl.json",
                env!("CARGO_MANIFEST_DIR")
            )
        };
        // Both architectures' rules say so.
        for arch in ["aarch64", "x86_64"] {
            let json: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(json_path(arch)).unwrap()).unwrap();
            for (thread, filter) in json.as_object().unwrap() {
                let rules: Vec<_> = filter["filter"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|rule| rule["syscall"] == "mbind")
                    .collect();
                if thread != "vmm" {
                    assert!(rules.is_empty(), "{arch} {thread} allows mbind");
                    continue;
                }
                assert_eq!(rules.len(), 1, "{arch} vmm");
                let conditions: Vec<_> = rules[0]["args"]
                    .as_array()
                    .unwrap_or_else(|| panic!("{arch}: mbind is allowed with any arguments"))
                    .iter()
                    .map(|arg| {
                        (
                            arg["index"].as_u64().unwrap(),
                            arg["type"].as_str().unwrap(),
                            arg["op"].as_str().unwrap(),
                            arg["val"].as_u64().unwrap(),
                        )
                    })
                    .collect();
                assert_eq!(
                    conditions,
                    [(2, "dword", "eq", 0), (5, "dword", "eq", 0)],
                    "{arch}"
                );
            }
        }

        // And this architecture's compiled filter enforces it.
        let arch = std::env::consts::ARCH;
        let compiled = TempFile::new().unwrap();
        seccompiler::compile_bpf(
            &json_path(arch),
            arch,
            compiled.as_path().to_str().unwrap(),
            false,
            false,
        )
        .unwrap();
        let filters =
            vmm::seccomp::deserialize_binary(std::fs::File::open(compiled.as_path()).unwrap())
                .unwrap();
        let filter = Arc::clone(&filters["vmm"]);
        let len = 1usize << 16;
        // SAFETY: a new anonymous mapping, valid arguments.
        let addr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(addr, libc::MAP_FAILED);
        // Not in the libc crate: <linux/mempolicy.h>.
        const MPOL_MF_MOVE: libc::c_uint = 1 << 1;
        for (mode, flags, allowed) in [
            (libc::MPOL_DEFAULT, 0, true),
            (libc::MPOL_LOCAL, 0, false),
            (libc::MPOL_DEFAULT, MPOL_MF_MOVE, false),
        ] {
            // SAFETY: the child makes system calls only: it installs the filter, calls mbind
            // and leaves through exit_group, which the filter allows.
            let pid = unsafe { libc::fork() };
            assert!(pid >= 0);
            if pid == 0 {
                if vmm::seccomp::apply_filter(&filter).is_err() {
                    // SAFETY: exit_group takes no pointers.
                    unsafe { libc::_exit(3) };
                }
                // SAFETY: mbind on this process's own mapping with no node mask.
                unsafe {
                    libc::syscall(
                        libc::SYS_mbind,
                        addr,
                        len,
                        mode,
                        std::ptr::null::<libc::c_ulong>(),
                        0 as libc::c_ulong,
                        flags,
                    );
                    libc::_exit(0);
                }
            }
            let mut status = 0;
            // SAFETY: `pid` is this process's child and `status` is writable.
            assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
            if allowed {
                assert!(
                    libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
                    "mbind({mode}, flags {flags}) was not let through: wait status {status:#x}"
                );
            } else {
                assert!(
                    libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGSYS,
                    "mbind({mode}, flags {flags}) was let through: wait status {status:#x}"
                );
            }
        }
    }

    /// The filters of this architecture, compiled from the source tree.
    fn compiled_filters() -> BpfThreadMap {
        let arch = std::env::consts::ARCH;
        let compiled = TempFile::new().unwrap();
        seccompiler::compile_bpf(
            &format!(
                "{}/../../resources/seccomp/{arch}-unknown-linux-musl.json",
                env!("CARGO_MANIFEST_DIR")
            ),
            arch,
            compiled.as_path().to_str().unwrap(),
            false,
            false,
        )
        .unwrap();
        let filters =
            vmm::seccomp::deserialize_binary(std::fs::File::open(compiled.as_path()).unwrap())
                .unwrap();
        assert_eq!(filters.len(), 4);
        filters
    }

    /// How a child process ends that installs `filter` and makes `call`.
    fn status_under(filter: &vmm::seccomp::BpfProgram, call: impl Fn()) -> libc::c_int {
        // SAFETY: the child makes system calls only: it installs the filter, runs `call` and
        // leaves through exit_group, which every filter allows.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            if vmm::seccomp::apply_filter(filter).is_err() {
                // SAFETY: exit_group takes no pointers.
                unsafe { libc::_exit(3) };
            }
            call();
            // SAFETY: as above.
            unsafe { libc::_exit(0) };
        }
        let mut status = 0;
        // SAFETY: `pid` is this process's child and `status` is writable.
        assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
        status
    }

    /// Every thread allocates, so every filter lets musl's malloc go on once `brk` has failed:
    /// it then reserves pages with PROT_NONE and opens them one by one with mprotect, while it
    /// holds its lock. A static-PIE binary gets there early, because its heap can lie right
    /// below another mapping. No filter lets a page become executable.
    #[test]
    fn every_filter_lets_malloc_go_on_without_brk() {
        const PAGE: usize = 4096;
        let filters = compiled_filters();

        // SAFETY: a new anonymous mapping, valid arguments.
        let reserve = || unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                512 * PAGE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        let page = reserve();
        assert_ne!(page, libc::MAP_FAILED);
        let protect = |protection| {
            // SAFETY: a page of this process that nothing else uses.
            unsafe { libc::mprotect(page, PAGE, protection) };
        };
        for (thread, filter) in &filters {
            let status = status_under(filter, || {
                reserve();
                protect(libc::PROT_READ | libc::PROT_WRITE);
            });
            assert!(
                libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
                "{thread}: malloc's calls were not let through: wait status {status:#x}"
            );
            let status = status_under(filter, || protect(libc::PROT_READ | libc::PROT_EXEC));
            assert!(
                libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGSYS,
                "{thread}: a page was made executable: wait status {status:#x}"
            );
        }
    }

    /// Since 1.2.6 musl's `pwrite` and `pwritev` call pwritev2 with RWF_NOAPPEND, and look at the
    /// file's flags when the kernel refuses that. The filter of every thread that writes at an
    /// offset lets both calls through, whichever musl the binary is linked with. No filter lets
    /// pwritev2 through with another flag.
    #[test]
    fn every_filter_that_allows_pwrite_allows_what_musl_calls_for_it() {
        const RWF_NOAPPEND: libc::c_int = 0x20;
        let filters = compiled_filters();
        let file = TempFile::new().unwrap();
        let fd = file.as_file().as_raw_fd();
        let byte = libc::iovec {
            iov_base: std::ptr::from_ref(&0_u8).cast_mut().cast(),
            iov_len: 1,
        };
        let write = |flags: libc::c_int| {
            // SAFETY: one byte is read from `byte`, which outlives the call.
            unsafe { libc::syscall(libc::SYS_pwritev2, fd, &byte, 1, 0, 0, flags) };
        };
        for thread in ["vmm", "vcpu", "blk_worker"] {
            let status = status_under(&filters[thread], || {
                write(RWF_NOAPPEND);
                // SAFETY: the call takes no pointers.
                unsafe { libc::fcntl(fd, libc::F_GETFL) };
            });
            assert!(
                libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
                "{thread}: pwrite's calls were not let through: wait status {status:#x}"
            );
        }
        for (thread, filter) in &filters {
            let status = status_under(filter, || write(RWF_NOAPPEND | libc::RWF_DSYNC));
            assert!(
                libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGSYS,
                "{thread}: pwritev2 was let through with another flag: wait status {status:#x}"
            );
        }
    }
}
