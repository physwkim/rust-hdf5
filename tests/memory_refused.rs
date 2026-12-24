//! Memory a caller's data or a file asks for is asked for: an allocation the
//! system refuses is the call's error, not the end of the process.

pub mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering::SeqCst};
use std::sync::Mutex;

use rust_hdf5::format::messages::filter::{
    Filter, FilterPipeline, FILTER_BITROUND, FILTER_FLETCHER32, FILTER_LZF, FILTER_SZIP,
};
use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::{H5Dataset, H5File, Result};

/// An allocation of at least this many bytes is one the data sized.
const LARGE: usize = 1 << 19;

/// Refuses the large allocation `REFUSE_AT` counts down to, and with `REFUSE_ON`
/// every later one too.
struct Refusing;

static REFUSE_AT: AtomicIsize = AtomicIsize::new(isize::MAX);
static REFUSE_ON: AtomicBool = AtomicBool::new(false);
static REFUSED: AtomicBool = AtomicBool::new(false);

fn refused(size: usize) -> bool {
    if size < LARGE {
        return false;
    }
    let at = REFUSE_AT.fetch_sub(1, SeqCst);
    let refuse = at == 0 || (at < 0 && REFUSE_ON.load(SeqCst));
    if refuse {
        REFUSED.store(true, SeqCst);
    }
    refuse
}

unsafe impl GlobalAlloc for Refusing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refused(layout.size()) {
            return std::ptr::null_mut();
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if refused(layout.size()) {
            return std::ptr::null_mut();
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if size > layout.size() && refused(size) {
            return std::ptr::null_mut();
        }
        System.realloc(ptr, layout, size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Refusing = Refusing;

/// One test at a time: the refusals are the process's.
static ONE: Mutex<()> = Mutex::new(());

/// `f` with each large allocation it makes refused in turn, once alone and once
/// with all that follow, until it makes none more: every refused run fails, and
/// `f` right after it succeeds.
fn each_refused<R>(what: &str, f: impl FnMut() -> Result<R>) -> R {
    in_turn(what, false, f)
}

/// [`each_refused`], where a refused run may succeed too if `spared`.
fn in_turn<R>(what: &str, spared: bool, mut f: impl FnMut() -> Result<R>) -> R {
    for at in 0..200 {
        for on in [false, true] {
            REFUSED.store(false, SeqCst);
            REFUSE_ON.store(on, SeqCst);
            REFUSE_AT.store(at, SeqCst);
            let run = f();
            REFUSE_AT.store(isize::MAX, SeqCst);
            if !REFUSED.load(SeqCst) {
                return run.unwrap_or_else(|e| panic!("{what}: {e}"));
            }
            match run {
                Ok(_) if spared => {}
                Ok(_) => panic!("{what}: allocation {at} was refused and the call succeeded"),
                Err(e) => assert!(e.to_string().contains("allocate"), "{what} at {at}: {e}"),
            }
            f().unwrap_or_else(|e| panic!("{what} after refusal {at}: {e}"));
        }
    }
    panic!("{what}: no end of allocations")
}

fn tmp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_memory_refused_{label}_{}.h5",
        std::process::id()
    ))
}

/// `n` bytes no filter shrinks much.
fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect()
}

/// One stage of the filter `id`.
fn stage(id: u16, cd_values: Vec<u32>) -> FilterPipeline {
    FilterPipeline {
        filters: vec![Filter {
            id,
            flags: 0,
            cd_values,
            name: None,
        }],
    }
}

/// `p` with no filter a chunk may do without: an optional one whose memory is
/// refused is left out, and the call succeeds.
fn mandatory(mut p: FilterPipeline) -> FilterPipeline {
    p.filters.iter_mut().for_each(|f| f.flags = 0);
    p
}

/// Every filter this build has, and whether it gives back what it took.
fn pipelines() -> Vec<(&'static str, FilterPipeline, bool)> {
    use rust_hdf5::ScaleType;
    #[allow(unused_mut)]
    let mut all = vec![
        ("none", FilterPipeline::none(), true),
        ("shuffle", FilterPipeline::shuffle(), true),
        ("fletcher32", stage(FILTER_FLETCHER32, vec![]), true),
        ("lzf", stage(FILTER_LZF, vec![0, 0, 0]), true),
        ("szip", stage(FILTER_SZIP, vec![4 | 128, 32]), true),
        ("nbit", FilterPipeline::nbit(), true),
        (
            "scaleoffset",
            FilterPipeline::scaleoffset(ScaleType::Int, 0).unwrap(),
            true,
        ),
        ("bshuf", FilterPipeline::bshuf(), true),
        ("bitround", stage(FILTER_BITROUND, vec![8]), false),
    ];
    #[cfg(feature = "deflate")]
    all.push(("shuffle, deflate", FilterPipeline::shuffle_deflate(1), true));
    #[cfg(feature = "lz4")]
    all.push(("lz4", FilterPipeline::lz4(), true));
    #[cfg(feature = "lz4")]
    all.push(("bshuf, lz4", FilterPipeline::bshuf_lz4(), true));
    #[cfg(feature = "bzip2")]
    all.push((
        "bzip2",
        stage(rust_hdf5::format::messages::filter::FILTER_BZIP2, vec![1]),
        true,
    ));
    #[cfg(feature = "zstd")]
    all.push(("zstd", FilterPipeline::zstd(1), true));
    #[cfg(feature = "zstd")]
    all.push(("bshuf, zstd", FilterPipeline::bshuf_zstd(1).unwrap(), true));
    #[cfg(feature = "blosc")]
    {
        use rust_hdf5::format::messages::filter::{
            Blosc2Compressor, Blosc2Filter, BloscCompressor, BloscShuffle,
        };
        all.push((
            "blosc",
            FilterPipeline::blosc(BloscCompressor::Lz4, 1, BloscShuffle::Byte).unwrap(),
            true,
        ));
        all.push((
            "blosc2",
            FilterPipeline::blosc2(Blosc2Compressor::Lz4, 1, Blosc2Filter::Shuffle).unwrap(),
            true,
        ));
    }
    all.into_iter()
        .map(|(label, p, lossless)| (label, mandatory(p), lossless))
        .collect()
}

/// The rows and columns of a chunk, 1 MiB of `i32`.
const ROWS: u64 = 256;
const COLS: u64 = 1024;

/// Rows of noise with a tail of zeros, so that every filter finds something to
/// save and still stores more than [`LARGE`].
fn values(n: u64) -> Vec<i32> {
    noise(n as usize * 4, 7)
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .map(|(i, b)| match i as u64 % COLS {
            col if col < COLS * 3 / 4 => i32::from_le_bytes(*b) >> 4,
            _ => 0,
        })
        .collect()
}

fn chunked(file: &H5File, name: &str, rows: u64, p: &FilterPipeline) -> Result<H5Dataset> {
    let b = file
        .new_dataset::<i32>()
        .shape([rows, COLS])
        .max_shape(&[None, Some(COLS)])
        .chunk(&[ROWS, COLS])
        .fill_value(3);
    if p.filters.is_empty() {
        b
    } else {
        b.filter_pipeline(p.clone())
    }
    .create(name)
}

#[test]
fn filters() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let path = tmp("filters");
    let data = values(ROWS * COLS);
    let image: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    for (label, p, lossless) in pipelines() {
        each_refused(&format!("{label}: write_chunk"), || {
            let file = H5File::create(&path)?;
            chunked(&file, "d", ROWS, &p)?.write_chunk(0, &image)?;
            file.try_close()
        });
        let got = each_refused(&format!("{label}: read_raw"), || {
            H5File::open(&path)?.dataset("d")?.read_raw::<i32>()
        });
        assert!(!lossless || got == data, "{label}: read_raw");
        let got = each_refused(&format!("{label}: read_slice"), || {
            H5File::open(&path)?
                .dataset("d")?
                .read_slice::<i32>(&[1, 0], &[1, COLS])
        });
        let row = &data[COLS as usize..2 * COLS as usize];
        assert!(!lossless || got == row, "{label}: read_slice");
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn chunks() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let path = tmp("chunks");
    let data = values(2 * ROWS * COLS);
    for (label, p) in [
        ("none", FilterPipeline::none()),
        ("shuffle", mandatory(FilterPipeline::shuffle())),
    ] {
        let file = H5File::create(&path).unwrap();
        let ds = chunked(&file, "d", 2 * ROWS, &p).unwrap();
        // The cache packs a chunk ahead of its store where memory allows.
        let packs = !p.filters.is_empty();
        in_turn(&format!("{label}: write_raw"), packs, || {
            ds.write_raw(&data)?;
            let got = ds.read_raw::<i32>()?;
            assert!(got == data, "{label}: write_raw");
            Ok(())
        });
        in_turn(&format!("{label}: flush"), packs, || {
            ds.write_raw(&data)?;
            file.flush()?;
            let got = ds.read_raw::<i32>()?;
            assert!(got == data, "{label}: flush");
            Ok(())
        });
        let image: Vec<u8> = data[..(ROWS * COLS) as usize]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        each_refused(&format!("{label}: write_chunk"), || {
            ds.write_chunk(0, &image)
        });
        each_refused(&format!("{label}: write_chunks_batch"), || {
            ds.write_chunks_batch(&[(0, &image), (1, &image)])
        });
        ds.write_raw(&data).unwrap();
        file.close().unwrap();
        // A part of a chunk the file holds.
        each_refused(&format!("{label}: write_slice"), || {
            let file = H5File::open_rw(&path)?;
            let ds = file.dataset("d")?;
            ds.write_slice(&[1, 0], &[1, COLS], &data[COLS as usize..2 * COLS as usize])?;
            file.try_close()
        });
        let kept = (2 * ROWS * COLS) as usize;
        let check = |what: &str, got: &[i32], want: &[i32]| {
            assert!(got == want, "{label}: {what}");
        };
        let from_file = |what: &str, want: &[i32], f: &dyn Fn(&H5Dataset) -> Result<Vec<i32>>| {
            let got = each_refused(&format!("{label}: {what}"), || {
                f(&H5File::open(&path)?.dataset("d")?)
            });
            check(what, &got, want);
        };
        let row = &data[COLS as usize..2 * COLS as usize];
        from_file("read_raw", &data[..kept], &|d| d.read_raw());
        from_file("read_slice", &data[..kept], &|d| {
            d.read_slice(&[0, 0], &[2 * ROWS, COLS])
        });
        from_file("read_slice one row", row, &|d| {
            d.read_slice(&[1, 0], &[1, COLS])
        });
        // Rows into a chunk no write reached.
        each_refused(&format!("{label}: append"), || {
            let file = H5File::open_rw(&path)?;
            let ds = file.dataset("d")?;
            ds.append(&data[..COLS as usize])?;
            file.try_close()
        });
        each_refused(&format!("{label}: set_extent"), || {
            let file = H5File::open_rw(&path)?;
            let ds = file.dataset("d")?;
            ds.set_extent(&[2 * ROWS, COLS])?;
            ds.write_slice(&[1, 0], &[1, COLS], &data[COLS as usize..2 * COLS as usize])?;
            ds.set_extent(&[2 * ROWS - 7, COLS])?;
            file.try_close()
        });
        let kept = ((2 * ROWS - 7) * COLS) as usize;
        // Every block of a hyperslab opens the filtered chunks it crosses.
        let blocks = if packs { 2 } else { 16 };
        let (stride, wide) = (COLS / blocks, COLS / blocks / 2);
        let slab: Vec<i32> = (0..kept)
            .filter(|&i| i as u64 % stride < wide)
            .map(|i| data[i])
            .collect();
        from_file("read_hyperslab", &slab, &|d| {
            d.read_hyperslab(&[0, 0], &[1, stride], &[1, blocks], &[2 * ROWS - 7, wide])
        });
        from_file("read_points", &[data[COLS as usize], data[0]], &|d| {
            d.read_points(&[vec![1, 0], vec![0, 0]])
        });
        let mut out = vec![0i32; kept];
        each_refused(&format!("{label}: read_raw_into"), || {
            H5File::open(&path)?.dataset("d")?.read_raw_into(&mut out)
        });
        check("read_raw_into", &out, &data[..kept]);
        let wide = each_refused(&format!("{label}: read_numeric_as"), || {
            H5File::open(&path)?.dataset("d")?.read_numeric_as::<i64>()
        });
        let part = each_refused(&format!("{label}: read_numeric_slice_as"), || {
            H5File::open(&path)?
                .dataset("d")?
                .read_numeric_slice_as::<i64>(&[0, 0], &[2 * ROWS - 7, COLS])
        });
        let raw = each_refused(&format!("{label}: read_raw_bytes"), || {
            H5File::open(&path)?.dataset("d")?.read_raw_bytes()
        });
        let ints = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b));
        check("read_raw_bytes", &ints.collect::<Vec<_>>(), &data[..kept]);
        for got in [wide, part] {
            let ints = got.iter().map(|&v| v as i32);
            check("read_numeric", &ints.collect::<Vec<_>>(), &data[..kept]);
        }
        each_refused(&format!("{label}: read_chunk_raw_at"), || {
            H5File::open(&path)?
                .dataset("d")?
                .read_chunk_raw_at(&[0, 0])
        });
        // Read by the writer of the file.
        let got = each_refused(&format!("{label}: read while writing"), || {
            H5File::open_rw(&path)?.dataset("d")?.read_raw::<i32>()
        });
        check("read while writing", &got, &data[..kept]);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn layouts() {
    use rust_hdf5::format::messages::datatype::DatatypeMessage;
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let path = tmp("layouts");
    let data = values(ROWS * COLS);
    let be = DatatypeMessage::FixedPoint {
        size: 4,
        byte_order: rust_hdf5::ByteOrder::BigEndian,
        signed: true,
        bit_offset: 0,
        bit_precision: 32,
        lsb_pad: rust_hdf5::BitPad::Zero,
        msb_pad: rust_hdf5::BitPad::Zero,
    };
    let build = |file: &H5File, layout: &str| -> Result<H5Dataset> {
        let b = file.new_dataset::<i32>().shape([ROWS, COLS]);
        match layout {
            "contiguous" => b,
            "big-endian" => b.datatype(be.clone()),
            "big-endian, chunked" => b.datatype(be.clone()).chunk(&[ROWS, COLS]),
            "early" => b.chunk(&[ROWS, COLS]).early_allocation(),
            "filled" => b.fill_value(5),
            "user block" => b,
            _ => unreachable!(),
        }
        .create("d")
    };
    for layout in [
        "contiguous",
        "big-endian",
        "big-endian, chunked",
        "early",
        "filled",
        "user block",
    ] {
        let got = each_refused(layout, || {
            let file = if layout == "user block" {
                H5File::options().userblock(1 << 21).create(&path)?
            } else {
                H5File::create(&path)?
            };
            let ds = build(&file, layout)?;
            ds.write_slice(&[1, 0], &[1, COLS], &data[..COLS as usize])?;
            ds.write_raw(&data)?;
            ds.write_slice(&[0, 0], &[ROWS, COLS], &data)?;
            file.flush()?;
            let back: Vec<i32> = ds.read_raw()?;
            file.try_close()?;
            drop(back);
            let file = H5File::open(&path)?;
            file.dataset("d")?.read_raw::<i32>()
        });
        assert!(got == data, "{layout}");
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn strings() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let path = tmp("strings");
    let long: String = noise(3 << 19, 5)
        .iter()
        .map(|b| (b'a' + b % 26) as char)
        .collect();
    let many: Vec<String> = (0..33_000).map(|i| format!("{i}")).collect();
    let many: Vec<&str> = many.iter().map(|s| s.as_str()).collect();
    let n = many.len();
    let write = |what: &str, spared: bool, f: &dyn Fn(&H5File) -> Result<()>| {
        in_turn(what, spared, || {
            let file = H5File::create(&path)?;
            f(&file)?;
            file.try_close()
        })
    };
    let read = |name: &str| {
        each_refused(&format!("read {name}"), || {
            H5File::open(&path)?.dataset(name)?.read_vlen_strings()
        })
    };
    write("long", false, &|file| {
        file.write_vlen_strings("long", &[&long, "b"])?;
        file.dataset_writer("long")?
            .write_vlen_strings_slice(0, &[&long])
    });
    assert!(read("long") == [long.as_str(), "b"]);
    write("bytes", false, &|file| {
        file.write_vlen_bytes("bytes", &[long.as_bytes()]).map(drop)
    });
    let got = each_refused("read bytes", || {
        H5File::open(&path)?.dataset("bytes")?.read_vlen_bytes()
    });
    assert!(got == [long.as_bytes()]);
    write("many", false, &|file| {
        file.write_vlen_strings("many", &many)?;
        file.dataset_writer("many")?
            .write_vlen_strings_slice(0, &many)
    });
    assert!(read("many") == many);
    write("app", false, &|file| {
        file.create_appendable_vlen_dataset("app", 1 << 16, None)?;
        file.append_vlen_strings("app", &many)?;
        file.append_vlen_strings("app", &[&long])?;
        file.dataset_writer("app")?
            .write_vlen_strings_slice(0, &many)
    });
    let got = read("app");
    assert!(got[..n] == many && got[n..] == [long.as_str()]);
    // Filters of a variable-length dataset are optional ones.
    write("filtered", true, &|file| {
        file.write_vlen_strings_compressed("filtered", &many, n as u64, FilterPipeline::shuffle())
            .map(drop)
    });
    let got = each_refused("read a slice", || {
        H5File::open(&path)?
            .dataset("filtered")?
            .read_strings_slice(&[0], &[n as u64])
    });
    assert!(got == many);
    let _ = std::fs::remove_file(&path);
}

/// An optional filter whose memory is refused is left out of the chunk, as
/// libhdf5 leaves it out, and the chunk's data is whole either way.
#[test]
fn optional_filter() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let path = tmp("optional");
    let data = values(ROWS * COLS);
    in_turn("an optional shuffle", true, || {
        let file = H5File::create(&path)?;
        let ds = chunked(&file, "d", ROWS, &FilterPipeline::shuffle())?;
        ds.write_raw(&data)?;
        file.try_close()?;
        let got = H5File::open(&path)?.dataset("d")?.read_raw::<i32>()?;
        assert!(got == data);
        Ok(())
    });
    let _ = std::fs::remove_file(&path);
}

#[test]
fn swmr() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let path = tmp("swmr");
    let frame: Vec<u8> = values(ROWS * COLS)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dims = [ROWS, COLS];
    let kinds: [(&str, &[u64], &[bool]); 5] = [
        ("one frame", &[1, ROWS, COLS], &[false, true]),
        ("tiles", &[1, ROWS / 2, COLS], &[false, true]),
        ("band", &[2, ROWS, COLS], &[false, true]),
        ("band of tiles", &[2, ROWS, COLS / 2], &[false]),
        ("band of odd tiles", &[2, ROWS - 5, COLS], &[true]),
    ];
    for (kind, chunk, filters) in kinds {
        for &filtered in filters {
            let what = format!("{kind}{}", if filtered { ", filtered" } else { "" });
            let got = each_refused(&what, || {
                let mut w = SwmrFileWriter::create(&path)?;
                let ds = if filtered {
                    w.create_streaming_dataset_chunked_compressed::<i32>(
                        "s",
                        &dims,
                        chunk,
                        mandatory(FilterPipeline::shuffle()),
                    )?
                } else {
                    w.create_streaming_dataset_chunked::<i32>("s", &dims, chunk)?
                };
                w.start_swmr()?;
                for _ in 0..3 {
                    w.append_frame(ds, &frame)?;
                    w.flush()?;
                }
                w.try_close()?;
                let mut r = SwmrFileReader::open(&path)?;
                r.read_dataset_raw("s")
            });
            assert!(got == [&frame[..], &frame, &frame].concat(), "{what}");
        }
    }
    let got = each_refused("grid", || {
        let mut w = SwmrFileWriter::create(&path)?;
        let ds = w.create_grid_dataset::<i32>("g", &[2, ROWS, COLS], &[2, ROWS, COLS])?;
        w.start_swmr()?;
        w.write_slice(ds, &[1, 0, 0], &[1, ROWS, COLS], &frame)?;
        w.flush()?;
        w.write_slice(ds, &[0, 0, 0], &[1, ROWS, COLS], &frame)?;
        w.close()?;
        let mut r = SwmrFileReader::open(&path)?;
        r.read_dataset_raw("g")
    });
    assert!(got == [&frame[..], &frame].concat());
    let _ = std::fs::remove_file(&path);
}
