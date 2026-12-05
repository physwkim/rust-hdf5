# Where a contiguous dataset's raw data lands, and what it costs

`perf/run.py contig-write` — create a file, create one 16Mi-element `f64`
contiguous dataset, write it, close, delete — is one `pwrite` of the data,
and its speed depends on where in the file that data starts. This records
which offset is fast, the libhdf5 rule that puts the data there, and why a
read does not mind the same offset.

All numbers below are minima of interleaved runs pinned to one core, on
`/dev/shm` unless a line says ext4.

## The write path spends no measurable CPU

`Dataset::write_raw` hands the caller's `&[T]` to `to_stored_byte_order`,
which returns `Cow::Borrowed` for a native-order type, and the borrowed
slice goes straight to one `pwrite`. There is no staging buffer, no
conversion pass, and no second allocation — `strace` shows three writes per
rep (128 MiB of data at 2048, a 157-byte object header below it, a 48-byte
superblock at 0) against libhdf5's four, and in-process phase timing of the
best rep splits as:

| phase | time |
| --- | --- |
| `H5File::create` | 13.5 µs |
| `new_dataset(...).create()` | 3.3 µs |
| `write_raw` | 33.37 ms |
| `close` | 12.6 µs |
| (probe's own `remove_file`) | 5.44 ms |

The library's own CPU is 30 µs out of a 38.8 ms rep — 0.08%. The rep is one
`pwrite` and one `unlink`.

## The write wants the data at 2048

libhdf5 serves a raw-data request of 2048 bytes or more from the end of the
file, which in a created file is already past the metadata aggregator's
first 2048-byte block (`H5MF__aggr_alloc`, H5MFaggr.c:218-255 at eeba6ab8),
so its data lands at 2048. `FileAllocator::with_meta_block` gives a file
this crate creates the same rule, and the metadata fills the bytes below.
Placed right after the 48-byte superblock instead, the same write is
slower, and the offset is the only difference between the call sequences.
Randomised 20-round comparison of the syscall shapes with no library under
them:

| shape | min |
| --- | --- |
| libhdf5's four writes, data at 2048 | 37.81 ms |
| this crate's three writes, data at 48 | 38.90 ms |
| this crate's three writes, data at **2048** | 37.78 ms |

Pre-extending with `ftruncate`, writing the superblock first, writing the
tail first, splitting the big write at the page boundary, and dropping the
`fsync` all land at 38.82–38.92 ms: none of them matter.

libhdf5 pays the same penalty when its own data block is moved. Forcing the
offset with a userblock (`H5Pset_userblock`), same library, same data:

| userblock | data offset | /dev/shm | ext4 |
| --- | --- | --- | --- |
| none | 2048 | 37.26 ms | 50.94 ms |
| 512 | 2560 | 37.43 ms | 51.26 ms |
| 1024 | 3072 | 37.26 ms | 51.05 ms |
| 2048 | **4096** | **40.04 ms** | **53.89 ms** |
| 4096 | 6144 | 37.23 ms | 50.91 ms |

So this is a property of `copy_from_user` into the page cache on this
machine, not of either library's write path.

## A read wants its buffer faulted in first

The cost depends on the page-offset relationship between the caller's buffer
and the file offset. Bare 128 MiB `pwrite`/`pread`, user buffer at page
offset 16 (what a large `malloc` gives), the read into a buffer it has just
allocated, each offset measured with a freshly written file, randomised,
12 rounds:

| data offset | write | read |
| --- | --- | --- |
| 48 | 33.25 ms | 66.08 ms |
| 256 | 33.39 ms | 65.43 ms |
| 512 | 33.46 ms | 72.03 ms |
| 1024 | 31.94 ms | 71.13 ms |
| 2048 | 31.51 ms | 71.35 ms |
| 3072 | 31.70 ms | 71.55 ms |
| 4048 | 32.73 ms | 71.60 ms |

Writing prefers an in-page offset of 1024 or more; the read prefers 256 or
less only because it takes a page fault per page inside the kernel's copy.
Faulting the buffer in first with one `madvise(MADV_POPULATE_WRITE)` takes
those faults out of the copy: the read gets faster, and at 2048 it is no
slower than at 48 (table below). A positioned read into fresh room of
32 MiB or more does that first, on the thread that reads
(`file_handle::populate`); below that the allocator may hand back pages that
are already present. A parallel decode leaves each worker to fault in the
part of the output it writes, which measured faster than populating it.

## Against libhdf5

A 512 MiB `u16` dataset written to and read back from `/dev/shm`, one core,
median of 6 interleaved rounds (range in brackets), kernel cycles to back
the wall time; libhdf5 1.14.6 puts its data at 2048 and reads into an
unpopulated buffer:

| | data at | write | read | read faults |
| --- | --- | --- | --- | --- |
| this crate, data at 48, no populate | 48 | 155.7 ms (155.0–253.2), 637 M cycles | 258.9 ms (254.1–259.9), 1061 M | 131110 |
| this crate, data at 48 | 48 | 155.6 ms (154.5–167.1), 635 M | 228.3 ms (221.9–229.6), 936 M | 54 |
| this crate | 2048 | 148.4 ms (148.2–278.5), 607 M | 222.8 ms (221.3–224.1), 913 M | 56 |
| libhdf5 | 2048 | 149.1 ms (148.5–158.5), 608 M | 272.6 ms (270.9–275.0), 1115 M | 131344 |
