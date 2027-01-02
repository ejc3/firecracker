// Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Say which pages were written, for a caller that copies guest memory itself.
//!
//! Each take writes the pages written or discarded since the one before it to a file, as one bit for
//! each page in the order of a memory file. The caller reads those pages from this process after the
//! take. A page that is written meanwhile may be torn there, and is in a later take, for every
//! writer marks a page after it wrote it. The last take is part of creating the snapshot, after
//! the devices were saved, since that can write to guest memory.
//!
//! What was taken stays here until it is given back, also when the snapshot was created: a microVM
//! that then runs on has all its marks again, for a later snapshot over an older parent.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::PoisonError;

use vm_memory::{GuestMemoryBackend, GuestMemoryRegion};

use crate::arch::host_page_size;
use crate::vstate::copy_ahead::{CopyAheadError, Marks};
use crate::vstate::memory::GuestRegionType;
use crate::vstate::vm::KvmVm;

impl Marks {
    /// The pages of both kinds, a region after the other, as little-endian words of 64 pages.
    fn write(&self, path: &Path) -> io::Result<()> {
        let words = self.dirty.iter().zip(&self.discarded);
        let bytes: Vec<u8> = words
            .flat_map(|(dirty, discarded)| dirty.iter().zip(discarded))
            .flat_map(|(dirty, discarded)| (dirty | discarded).to_le_bytes())
            .collect();
        File::create_new(path)?.write_all(&bytes)
    }
}

impl KvmVm {
    /// Takes the marks of the running microVM and writes them to the new file at `path`.
    pub(crate) fn take_marks_to(&self, path: &Path) -> Result<(), CopyAheadError> {
        let refuse = |why: &str| Err(CopyAheadError::Refused(why.to_string()));
        if self.copies_ahead() {
            return refuse("memory is being copied ahead of a snapshot; cancel that first");
        }
        if !self.tracks_dirty_pages() {
            return refuse("the microVM does not track dirty pages");
        }
        let words = 64 * host_page_size() as u64;
        for region in self.guest_memory().iter() {
            if region.region_type != GuestRegionType::Dram {
                return refuse("the microVM has hotpluggable memory");
            }
            if region.len() % words != 0 {
                return refuse("a region of guest memory ends within a word of the bitmap");
            }
        }
        let (marks, _) = self.take_marks_of_running_vm()?;
        self.keep(marks, path)
    }

    /// Takes the marks of the paused microVM, whose devices are saved.
    pub(crate) fn take_last_marks_to(&self, path: &Path) -> Result<(), CopyAheadError> {
        if self.taken_marks().is_none() {
            return Err(CopyAheadError::Refused(
                "no marks were taken while the microVM ran".to_string(),
            ));
        }
        let marks = self.take_marks()?;
        self.keep(marks, path)
    }

    fn keep(&self, marks: Marks, path: &Path) -> Result<(), CopyAheadError> {
        let written = marks.write(path);
        // Also when the file could not be written: the caller gives them back then.
        match &mut *self.taken_marks() {
            Some(taken) => taken.add(&marks),
            taken => *taken = Some(marks),
        }
        written.map_err(|err| CopyAheadError::File("write the marks", err))
    }

    /// Marks again every page that was taken.
    pub(crate) fn give_marks_back(&self) {
        if let Some(taken) = self.taken_marks().take() {
            taken.put_back(self.guest_memory());
        }
    }

    pub(super) fn has_taken_marks(&self) -> bool {
        self.taken_marks().is_some()
    }

    fn taken_marks(&self) -> std::sync::MutexGuard<'_, Option<Marks>> {
        self.common
            .taken_marks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use vmm_sys_util::tempdir::TempDir;

    use super::*;
    use crate::vmm_config::snapshot::SnapshotType;
    use crate::vstate::copy_ahead::tests::{fill, page, pages, vm};
    use crate::vstate::memory::GuestMemoryExtension;

    /// The pages that the file at `path` names.
    fn named(path: &Path) -> Vec<usize> {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(bytes.len(), pages() / 8);
        (0..pages())
            .filter(|page| bytes[page / 8] >> (page % 8) & 1 == 1)
            .collect()
    }

    #[test]
    fn test_each_take_names_the_pages_written_since_the_one_before() {
        let dir = TempDir::new().unwrap();
        let path = |name: &str| dir.as_path().join(name);
        let vm = vm(true);
        // Pages of both regions, which are apart in guest memory and not in the file.
        let (low, high) = (3, pages() - 2);
        vm.guest_memory().reset_dirty();
        fill(vm.guest_memory(), low, 1);
        fill(vm.guest_memory(), high, 1);
        vm.take_marks_to(&path("0")).unwrap();
        assert_eq!(named(&path("0")), [low, high]);

        fill(vm.guest_memory(), 9, 1);
        vm.guest_memory()
            .discard_range(page(64), crate::arch::host_page_size())
            .unwrap();
        vm.take_marks_to(&path("1")).unwrap();
        assert_eq!(named(&path("1")), [9, 64]);

        vm.take_last_marks_to(&path("2")).unwrap();
        assert!(named(&path("2")).is_empty());
    }

    #[test]
    fn test_given_back_marks_are_all_that_were_taken() {
        let dir = TempDir::new().unwrap();
        let path = |name: &str| dir.as_path().join(name);
        let vm = vm(true);
        vm.guest_memory().reset_dirty();
        fill(vm.guest_memory(), 3, 1);
        vm.take_marks_to(&path("0")).unwrap();
        fill(vm.guest_memory(), 5, 1);
        // The file is there already, so this take fails. Its marks are not lost.
        vm.take_marks_to(&path("0")).unwrap_err();
        fill(vm.guest_memory(), 7, 1);
        vm.take_last_marks_to(&path("1")).unwrap();
        fill(vm.guest_memory(), 9, 1);

        vm.give_marks_back();
        vm.take_marks_to(&path("all")).unwrap();
        assert_eq!(named(&path("all")), [3, 5, 7, 9]);
    }

    #[test]
    fn test_what_a_take_refuses() {
        let dir = TempDir::new().unwrap();
        let path = |name: &str| dir.as_path().join(name);
        let refused = |result: Result<(), CopyAheadError>, why: &str| match result {
            Err(CopyAheadError::Refused(said)) => assert!(said.contains(why), "{said}"),
            other => panic!("{other:?}"),
        };
        refused(vm(false).take_marks_to(&path("0")), "does not track");
        let vm = vm(true);
        refused(vm.take_last_marks_to(&path("0")), "no marks were taken");
        // Two users of the marks would each miss what the other took.
        vm.take_marks_to(&path("0")).unwrap();
        let copy = vm.start_copy_ahead(&path("memory"), SnapshotType::Full);
        refused(copy, "give them back first");
        vm.give_marks_back();
        vm.start_copy_ahead(&path("memory"), SnapshotType::Full)
            .unwrap();
        refused(vm.take_marks_to(&path("1")), "cancel that first");
        vm.cancel_copy_ahead();
        assert!(!path("1").exists());
    }
}
