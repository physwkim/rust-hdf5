# rust-hdf5

Pure Rust HDF5 library — no C dependencies.

Read and write HDF5 files with contiguous, chunked, and compressed datasets, hierarchical groups, attributes, SWMR streaming, and hyperslab I/O.

## Why rust-hdf5?

- **Zero C dependencies** — no `libhdf5`, no `h5cc`, no system packages. Works anywhere Rust compiles.
- **Memory safe** — Rust's type system prevents buffer overflows, use-after-free, and data races. `unsafe` is confined to viewing typed buffers as bytes, decoding into buffers that are not zeroed first, faulting in a large read buffer before the read fills it, the LZ4 decoder's copy loops, and the optional memory map.
- **Simple API** — fluent builder pattern instead of C-style opaque handles (`h5d_*`, `h5g_*`, ...)
- **Batteries included** — every filter codec (deflate, LZ4, Zstandard, BZIP2, Blosc, Blosc2, bitshuffle, SZIP, LZF and the rest) is Rust code in this crate or a Rust dependency. No plugin system needed.
- **Easy cross-compilation** — all dependencies are pure Rust. No cross-compile toolchain for C libraries required.

## Features

- **Read & write** — create new files, open existing files, append datasets
- **Chunked storage** — every chunk index libhdf5 writes: v1 B-tree, v2 B-tree, extensible array, fixed array, single chunk and implicit
- **Compression** — deflate (gzip), shuffle, Fletcher-32, SZIP, N-bit, scale-offset, LZ4, Zstandard, BZIP2, LZF, Blosc, Blosc2, bitshuffle, BitGroom and BitRound; Blosc's BloscLZ, LZ4 and LZ4HC output is byte-identical to hdf5plugin 6.0.0's
- **Parallel compression** — optional `parallel` feature: chunks are compressed and decompressed on a rayon pool
- **SIMD filter kernels** — default `simd` feature: shuffle, bitshuffle and Fletcher-32 dispatch on the CPU level detected at run time (AVX2/AVX-512, NEON) via `fearless_simd`
- **Groups** — hierarchical group structure with nested object headers
- **Attributes** — string, numeric and object-reference attributes on datasets, groups and root; dimension scales (`set_scale` / `attach_scale`) readable by h5py's `dims`
- **SWMR** — Single Writer / Multiple Reader streaming protocol
- **File locking** — OS-level advisory locks (`flock` / `LockFileEx`) honoring `HDF5_USE_FILE_LOCKING`
- **Hyperslab I/O** — `read_slice` / `write_slice` for partial N-dimensional access, on contiguous and chunked (including compressed) datasets
- **Positioned I/O** — reads and writes go straight to their file offsets (`pread`/`pwrite`; `seek_read`/`seek_write` on Windows), and small metadata writes are gathered into one accumulator before they reach the file
- **Memory-mapped I/O** — optional `mmap` feature: a read-only open that holds the shared file lock serves its small reads from a memory map
- **Thread safety** — optional `threadsafe` feature: `Send + Sync` handles (`Arc<RwLock>` instead of `Rc<RefCell>`); reads share the lock, so threads read one file in parallel
- **Legacy format support** — reads v0/v1 superblock and v1 object header files; `H5File::options().libver(LibverBound::Earliest)` writes the v0-superblock, v1-object-header file libhdf5 1.6 reads
- **Variable-length strings** — read and write h5py-compatible vlen string datasets via global heap
- **Compound types** — user-defined struct types and complex numbers (`Complex32`, `Complex64`)
- **References and links** — object and region references, soft and external links, committed (named) datatypes
- **Other storage** — compact and external-file datasets, virtual datasets, fill values, user blocks and shared object header messages

## Quick start

```toml
[dependencies]
rust-hdf5 = "0.8"
```

> Requires Rust 1.89+ (uses `std::fs::File::lock` for cross-platform
> file locking).

### Write

```rust
use rust_hdf5::H5File;

let file = H5File::create("output.h5")?;
let ds = file.new_dataset::<f64>()
    .shape(&[100, 200])
    .create("matrix")?;
ds.write_raw(&vec![0.0f64; 20_000])?;
file.close()?;
```

### Read

```rust
use rust_hdf5::H5File;

let file = H5File::open("output.h5")?;
let ds = file.dataset("matrix")?;
let data = ds.read_raw::<f64>()?;
assert_eq!(data.len(), 20_000);
```

### Chunked + append

```rust
use rust_hdf5::H5File;

let file = H5File::create("stream.h5")?;
let ds = file.new_dataset::<f32>()
    .shape(&[0u64, 256])
    .chunk(&[1, 256])
    .max_shape(&[None, Some(256)])
    .create("sensor")?;

// append() writes chunks and extends the shape automatically
for _ in 0..1000 {
    let frame = vec![0.0f32; 256];
    ds.append(&frame)?;
}
assert_eq!(ds.shape()?, vec![1000, 256]);
file.close()?;
```

### Chunked + compressed (low-level)

```rust
use rust_hdf5::H5File;

let file = H5File::create("compressed.h5")?;
let ds = file.new_dataset::<f32>()
    .shape(&[0u64, 256])
    .chunk(&[1, 256])
    .max_shape(&[None, Some(256)])
    .deflate(6)
    .create("sensor")?;

for frame in 0..1000u64 {
    let vals: Vec<f32> = (0..256).map(|i| (frame * 256 + i) as f32).collect();
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    ds.write_chunk(frame, &raw)?;
}
ds.extend(&[1000, 256])?;
file.close()?;
```

### Groups

```rust
use rust_hdf5::H5File;

let file = H5File::create("groups.h5")?;
let det = file.create_group("detector")?;
let raw = det.create_group("raw")?;

let ds = raw.new_dataset::<u16>()
    .shape(&[64u64, 64])
    .create("image")?;
ds.write_raw(&vec![0u16; 4096])?;
file.close()?;

// Read back
let file = H5File::open("groups.h5")?;
let ds = file.dataset("detector/raw/image")?;
assert_eq!(ds.shape()?, vec![64, 64]);
```

### Hyperslab (slice) I/O

```rust
use rust_hdf5::H5File;

let file = H5File::create("slice.h5")?;
let ds = file.new_dataset::<i32>()
    .shape(&[10u64, 10])
    .create("grid")?;
ds.write_raw(&[0i32; 100])?;

// Overwrite a 2x3 sub-region
ds.write_slice(&[2, 3], &[2, 3], &[1i32, 2, 3, 4, 5, 6])?;
file.close()?;

// Read a sub-region
let file = H5File::open("slice.h5")?;
let ds = file.dataset("grid")?;
let region = ds.read_slice::<i32>(&[2, 3], &[2, 3])?;
assert_eq!(region, vec![1, 2, 3, 4, 5, 6]);
```

`write_slice` also works on chunked datasets, including compressed ones: it
touches only the chunks the selection intersects, reading and rewriting a
chunk in place when the selection covers it only partially. Updating one row
of a large chunked dataset therefore costs one chunk's worth of I/O, not the
whole dataset's. Chunk regions no write has reached read back as the fill
value.

### Attributes

```rust
use rust_hdf5::{H5File, VarLenUnicode};

let file = H5File::create("attrs.h5")?;
let ds = file.new_dataset::<f32>().shape(&[10]).create("data")?;
ds.write_raw(&[0.0f32; 10])?;

let attr = ds.new_attr::<VarLenUnicode>().shape(()).create("units")?;
attr.write_string("kelvin")?;
file.close()?;

// Read back
let file = H5File::open("attrs.h5")?;
let ds = file.dataset("data")?;
let units = ds.attr("units")?;
assert_eq!(units.read_string()?, "kelvin");
```

### Append mode

`open_rw` opens an existing file for writing. Its datasets, groups and
attributes read back, including those written in the same session.

```rust
use rust_hdf5::H5File;

// Add datasets to an existing file
let file = H5File::open_rw("existing.h5")?;
let ds = file.new_dataset::<f64>().shape(&[100]).create("new_data")?;
ds.write_raw(&vec![0.0f64; 100])?;
file.close()?;
```

### SWMR streaming

```rust
use rust_hdf5::swmr::{SwmrFileWriter, SwmrFileReader};

// Writer process
let mut writer = SwmrFileWriter::create("swmr.h5")?;
let ds = writer.create_streaming_dataset::<f32>("frames", &[256, 256])?;
writer.start_swmr()?;
writer.append_frame(ds, &vec![0u8; 256 * 256 * 4])?;
writer.flush()?;
writer.close()?;

// Reader process (concurrent)
let mut reader = SwmrFileReader::open("swmr.h5")?;
reader.refresh()?;
let data = reader.read_dataset::<f32>("frames")?;
```

### File locking

By default the library acquires an OS-level advisory lock matching the
HDF5 C library: an exclusive lock on write opens, a shared lock on read
opens. Multiple readers coexist; a writer blocks any other opener.

```rust
use rust_hdf5::H5File;

// Default — exclusive lock for writers, fails if another holder exists.
let file = H5File::create("data.h5")?;
file.close()?;

// Disable locking entirely (useful on NFS without lock support).
let file = H5File::options()
    .no_locking()
    .open_rw("data.h5")?;
file.close()?;

// Best-effort: try to lock, but don't fail on filesystem rejection.
let file = H5File::options()
    .best_effort_locking()
    .open("data.h5")?;
```

Set `HDF5_USE_FILE_LOCKING=FALSE` (or `BEST_EFFORT`) in the environment
to apply a non-default policy without code changes.

A `SwmrFileWriter` holds an exclusive lock until `start_swmr()` is
called, then releases it so concurrent `SwmrFileReader`s can attach.
The SWMR protocol assumes a single writer; the caller is responsible
for ensuring no second writer attaches during streaming.

## Supported types

| Rust type | HDF5 type |
|-----------|-----------|
| `u8`, `i8` | 8-bit integer |
| `u16`, `i16` | 16-bit integer |
| `u32`, `i32` | 32-bit integer |
| `u64`, `i64` | 64-bit integer |
| `f32` | IEEE 754 single |
| `f64` | IEEE 754 double |
| `HBool` | Boolean (enum over u8) |
| `Complex32` | Compound {re: f32, im: f32} |
| `Complex64` | Compound {re: f64, im: f64} |
| `CompoundType` | User-defined compound |
| `VarLenUnicode` | Variable-length UTF-8 string |

A type of your own implements `H5Type` with `unsafe impl`: the impl vouches
that any `size_of::<Self>()` bytes form a valid value and that every byte
`hdf5_type()` describes is initialized.

## Compression filters

| Filter | Id | Feature flag | Dependency |
|--------|----|-------------|------------|
| Deflate (gzip) | 1 | `deflate` (default) | `flate2`, `zlib-rs` |
| Shuffle | 2 | built-in | — |
| Fletcher-32 | 3 | built-in | — |
| SZIP | 4 | built-in | — |
| N-bit | 5 | built-in | — |
| Scale-offset | 6 | built-in | — |
| BZIP2 | 307 | `bzip2` | `bzip2` |
| LZF | 32000 | built-in | — |
| Blosc | 32001 | `blosc` | `snap` |
| LZ4 | 32004 | `lz4` | — |
| Bitshuffle | 32008 | built-in | — |
| Zstandard | 32015 | `zstd` | `rust-zstd` |
| BitGroom | 32022 | built-in | — |
| BitRound | 32023 | built-in | — |
| Blosc2 | 32026 | `blosc` | — |

Bitshuffle's LZ4 and Zstandard stages need the `lz4` and `zstd` features,
as do Blosc and Blosc2 with their Zlib (`deflate`) and Zstd (`zstd`)
compressors. A dataset whose pipeline needs a codec the build leaves out
fails to create, with an error naming the feature.

```toml
# Enable LZ4 + Zstandard
[dependencies]
rust-hdf5 = { version = "0.8", features = ["lz4", "zstd"] }
```

Filters apply to every chunked layout, whichever chunk index the dataspace
selects: a fixed array (no unlimited dimension), an extensible array (exactly
one), or a v2 B-tree (two or more). Already-filtered bytes can be handed over
verbatim with a per-chunk filter mask — HDF5's direct chunk write — via
`write_chunk_raw` (linear index) or `write_chunk_raw_at` (grid coordinates,
and the form a v2-B-tree dataset uses).

`FilterPipeline` has constructors for the plugin filters that take
arguments, matching what hdf5plugin's `Blosc`, `Blosc2` and `Bitshuffle`
append. With the `blosc` feature:

```rust
use rust_hdf5::{BloscCompressor, BloscShuffle, FilterPipeline, H5File};

let file = H5File::create("blosc.h5")?;
let pipeline = FilterPipeline::blosc(BloscCompressor::Lz4, 5, BloscShuffle::Byte)
    .ok_or("Blosc level past 9")?;
let ds = file.new_dataset::<f32>()
    .shape(&[1024u64, 1024])
    .chunk(&[128, 1024])
    .filter_pipeline(pipeline)
    .create("image")?;
ds.write_raw(&vec![0.0f32; 1024 * 1024])?;
file.close()?;
```

## Feature flags

| Feature | Description |
|---------|-------------|
| `deflate` | Deflate compression (default) |
| `lz4` | LZ4 compression |
| `zstd` | Zstandard compression |
| `bzip2` | BZIP2 compression |
| `blosc` | Blosc and Blosc2 meta-compressors |
| `all_filters` | All compression filters |
| `parallel` | Parallel chunk compression and decompression via rayon |
| `threadsafe` | `Send + Sync` file handles (`Arc<RwLock>`); reads run in parallel |
| `mmap` | Read-only opens that hold the file lock serve reads from a memory map |
| `simd` | Run-time dispatched SIMD kernels for the shuffle, bitshuffle and Fletcher-32 filters (default) |

## HDF5 format support

| Feature | Read | Write |
|---------|------|-------|
| Superblock v0 | Yes | Yes |
| Superblock v1 | Yes | — |
| Superblock v2/v3 | Yes | Yes |
| Object header v1 | Yes | Yes |
| Object header v2 | Yes | Yes |
| Contiguous storage | Yes | Yes |
| Compact storage | Yes | Yes |
| External storage | Yes | Yes |
| Chunked storage (BT1) | Yes | Yes |
| Chunked storage (EA) | Yes | Yes |
| Chunked storage (FA) | Yes | Yes |
| Chunked storage (BT2) | Yes | Yes |
| Chunked storage (single chunk, implicit) | Yes | Yes |
| Compressed chunks | Yes | Yes |
| Virtual datasets | Yes | Yes |
| Hierarchical groups | Yes | Yes |
| Soft and external links | Yes | Yes |
| Attributes | Yes | Yes |
| Object and region references | Yes | Yes |
| Committed datatypes | Yes | Yes |
| Shared object header messages | Yes | Yes |
| SWMR protocol | Yes | Yes |
| Hyperslab selection | Yes | Yes |
| Variable-length strings | Yes | Yes |
| Compound types | Yes | Yes |

## Benchmarks

```sh
cargo bench
```

Benchmarks cover contiguous read/write, chunked write, compressed read/write and SWMR latest-frame reads, using [criterion](https://criterion-rs.github.io/book/index.html).

## Testing

```sh
cargo test --all-features
```

Tests cover format codec, I/O roundtrips, compression, groups, attributes, SWMR, slice I/O, append mode with dataset resize and scalar datasets. Many also check the files against libhdf5 through h5py: set `RUST_HDF5_TEST_PYTHON` to a path list of Python interpreters with h5py (and hdf5plugin, for the plugin filters), and `RUST_HDF5_TEST_BINDIR` to the folder holding `h5dump`, `h5ls` and `h5diff` when they are not beside the interpreter or on `PATH`. Without them those checks are skipped, with a note on stderr. The full-disk tests mount a tmpfs of 1 MiB in a user namespace; where that is not allowed, set `RUST_HDF5_SMALL_DISK` to an empty folder on such a disk.

## License

MIT

This project is a Rust port inspired by the HDF5 C library, which is licensed
under the BSD-3-Clause license. See [LICENSE-HDF5](LICENSE-HDF5) for the
original HDF5 copyright notice and license terms.
