# Backing Guest Memory by Huge Pages

> [!NOTE]
>
> Huge pages do not apply to a [Nitro Sandbox](nitro-sandboxes/README.md): its
> guest memory is donated by the Nitro Enclaves driver, so `huge_pages` is
> rejected at `InstanceStart`.

Firecracker supports three modes for the `huge_pages` field of `PUT` or `PATCH`
requests to the `/machine-config` endpoint:

- `None` (default): Uses the host's default page size (typically 4K) with no
  huge page behavior.
- `Transparent`: Uses `madvise(MADV_HUGEPAGE)` to request transparent huge pages
  for guest memory. Guest memory size must be a multiple of 2MB.
- `2M`: Backs guest memory by 2MB hugetlbfs pages.

## Transparent Huge Pages (THP)

Setting `huge_pages` to `Transparent` enables transparent huge pages for guest
memory via `madvise(MADV_HUGEPAGE)`. This allows the kernel to opportunistically
back guest memory with huge pages without requiring a pre-allocated hugetlbfs
pool.

Note that while traditional THP uses PMD-sized pages (2MB on x86_64), the actual
THP size depends on the CPU architecture. Modern kernels also support
"multi-size THP" (mTHP), which can allocate pages in various power-of-2 sizes
between the base page size and PMD size (e.g. 16K, 32K, 64K). Firecracker
requires guest memory size to be a multiple of 2MB regardless of the THP size
used by the host kernel.

Limitations:

- When vhost-user-blk devices are in use, or a
  [memory backend](snapshotting/shared-memfd.md) is configured, guest memory is
  memfd-backed (shared memory). THP for shared/shmem memory is controlled
  separately from anonymous memory via
  `/sys/kernel/mm/transparent_hugepage/shmem_enabled` and may not be enabled by
  default. Refer to the [Linux Documentation on shmem THP][thp_shmem_docs] for
  details on how to configure it.
- THP does not integrate with UFFD; no transparent huge pages will be allocated
  during userfault-handling while resuming from a snapshot. With `SharedMemfd`
  on hosts before Linux 6.4, `khugepaged` can also zero pages the handler has
  not populated yet; see
  [the shared memfd document](snapshotting/shared-memfd.md#huge-pages).

Please refer to the [Linux Documentation][thp_docs] for more information.

## Hugetlbfs (2M)

Setting `huge_pages` to `2M` backs guest memory by 2MB hugetlbfs pages. This can
bring performance improvements for specific workloads, due to less TLB
contention and less overhead during virtual->physical address resolution. It can
also help reduce the number of KVM_EXITS required to rebuild extended page
tables post snapshot restore, as well as improve boot times (by up to 50% as
measured by Firecracker's
[boot time performance tests](../tests/integration_tests/performance/test_boottime.py))

Using hugetlbfs requires the host running Firecracker to have a pre-allocated
pool of 2M pages. Should this pool be too small, Firecracker may behave
erratically or receive the `SIGBUS` signal. This is because Firecracker uses the
`MAP_NORESERVE` flag when mapping guest memory. This flag means the kernel will
not try to reserve sufficient hugetlbfs pages at the time of the `mmap` call,
trying to claim them from the pool on-demand. For details on how to manage this
pool, please refer to the [Linux Documentation][hugetlbfs_docs].

A snapshot restore through the `UffdMinor` backend with `2M` pages is the
exception. Firecracker maps the handler's hugetlbfs backing file privately
without `MAP_NORESERVE`, so at restore time the kernel reserves one 2 MiB page
for each 2 MiB of guest memory for copy-on-write, on top of the pages that hold
the handler's file. A pool too small for both makes the restore fail with
`ENOMEM` instead of a running guest receiving `SIGBUS`.

### Huge Pages and Snapshotting

The `huge_pages` field on `PUT /snapshot/load` selects the page configuration
for the restored microVM. `Snapshot` reuses the configuration serialized in the
snapshot and is the default when the field is omitted. `None` uses the host's
default memory-mapping behavior, while `Transparent` and `2M` select their
corresponding huge page configurations.

Explicit `2M` hugetlbfs pages require a page fault handler (`Uffd`,
`SharedMemfd` or `UffdMinor`), so combining `2M` with file-backed restore
returns an error.

A file-backed restore maps the 2MB blocks that are holes in the memory file, which are memory
the guest never used, as fresh memory with transparent huge pages. The guest's first write to
such a block then takes one page fault instead of 512, and up to 2MB of host memory. With
`track_dirty_pages` KVM still maps 4K at a time, which saves less. A load with
`"huge_pages": "None"` keeps them mapped from the file, and so does a file on a filesystem other
than btrfs, ext4, tmpfs and XFS. At most 256 runs of blocks, the longest, are mapped this way.

To look for holes locks the file on some filesystems, so many restores of one file at once wait for
each other: 100 of them took 180 ms on btrfs where one takes 0.2 ms. Look once, when the memory
file is complete, and give the ranges to each load as `mem_backend.free_ranges`.

`Transparent` is accepted with UFFD, although UFFD may limit
the effectiveness of transparent huge pages.

When restoring snapshots via UFFD, Firecracker will send the configured page
size (in bytes) for each memory region as part of the initial handshake, as
described in our documentation on
[UFFD-assisted snapshot-restore](snapshotting/handling-page-faults-on-snapshot-resume.md).

## Prefaulting Guest Memory

A guest's first access to a page of its memory exits to the host, which
allocates and clears the page. With 2MB pages this happens once per 2MB, but
`Transparent` gets 2MB pages only while the host has free blocks of that size. A
host whose memory is full of page cache has few of them, and then the guest
exits once per 4K page.

Setting `prefault_memory` to `true` in `/machine-config` does this work before
the guest starts. One host thread per vCPU allocates guest memory with
`madvise(MADV_POPULATE_WRITE)` and maps it into the guest with
`KVM_PRE_FAULT_MEMORY`. It works with every value of `huge_pages`. The default is
`false`.

- The microVM uses all of its memory on the host from the start.
- `InstanceStart` returns after the memory is prefaulted, so it takes longer the
  larger the guest is.
- `KVM_PRE_FAULT_MEMORY` needs an x86_64 host with Linux 6.11 or later.
  Elsewhere the pages are allocated, and the first access to each still exits.
- With `track_dirty_pages` KVM write-protects the pages it maps, so the first
  write to each still exits.
- It applies to a microVM that boots. A restored microVM ignores it. Memory added
  by virtio-mem is not prefaulted.
- A failure is logged, and the guest then faults in the rest of its memory
  itself.

## Known Limitations

Enabling dirty page tracking for hugepage memory negates the performance
benefits of using huge pages. This is because KVM will unconditionally establish
guest page tables at 4K granularity if dirty page tracking is enabled, even if
the host uses huge mappings.

The traditional balloon cannot free hugetlbfs memory. A huge page can only be
freed whole, but Linux guests inflate the traditional balloon at most 1 MiB at a
time. Firecracker zeroes the inflated pages rather than freeing them. If the
huge page holding an inflated page was not backed yet, zeroing takes it from the
pool, so inflating can increase host memory use. Use free page hinting or free
page reporting instead. Free page reporting needs the guest to report ranges of
at least 2 MiB, which Linux guests do by default. See the
[balloon documentation](ballooning.md#security-disclaimer) for details.

Freeing anonymous hugetlbfs memory needs a host kernel of 5.18 or later. Older
kernels, such as 5.10, reject `MADV_DONTNEED` on hugetlbfs mappings, so
Firecracker cannot free this memory on those hosts. Hugetlbfs memory shared with
vhost-user devices or a [memory backend](snapshotting/shared-memfd.md) is not
affected, because Firecracker frees it with `MADV_REMOVE`.

[hugetlbfs_docs]: https://docs.kernel.org/admin-guide/mm/hugetlbpage.html
[thp_docs]: https://www.kernel.org/doc/html/next/admin-guide/mm/transhuge.html#hugepages-in-tmpfs-shmem
[thp_shmem_docs]: https://www.kernel.org/doc/html/latest/admin-guide/mm/transhuge.html#shmem-internal-tmpfs
