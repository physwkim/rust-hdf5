//! A write session keeps the chunks it writes and reads decoded in a cache
//! and writes them when they are evicted or flushed, as libhdf5's raw-data
//! chunk cache does (`H5D__chunk_lock`, `H5D__chunk_unlock`,
//! `H5D__chunk_flush_entry`, H5Dchunk.c at eeba6ab8). `fixtures/chunk_cache.h5`
//! is libhdf5's own file for the placement cases (`gen_chunk_cache.py`, which
//! also checks the flush-time error in 1.14.6 and 2.0); everything this
//! crate writes is read back by both.

pub mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::filter::{Filter, FilterPipeline, FILTER_LZF};
use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::{FileLocking, H5File};

const FIXTURE: &str = "tests/fixtures/chunk_cache.h5";
const VLEN_FIXTURE: &str = "tests/fixtures/vlen_string_slab.h5";

fn tmp(label: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rust_hdf5_chunk_cache_{label}_{}_{n}.h5",
        std::process::id()
    ))
}

/// What `script` prints for `path` under each installed libhdf5, one line
/// per interpreter.
fn libhdf5(path: &Path, script: &str) -> Vec<String> {
    common::pythons("the libhdf5 check")
        .iter()
        .map(|py| {
            common::run_python(py, |c| c.args(["-c", script, path.to_str().unwrap()]))
                .trim()
                .to_string()
        })
        .collect()
}

/// Each named dataset's values, `;`-separated, as libhdf5 reads them.
const VALUES: &str = "import h5py, sys\n\
    with h5py.File(sys.argv[1], 'r') as f:\n\
    \x20   print(';'.join(f'{k}={f[k][...].ravel().tolist()}' for k in sorted(f)))\n";

/// Whether chunk (0,4) of each dataset lies below chunk (0,0).
const B_BELOW_A: &str = "import h5py, sys\n\
    with h5py.File(sys.argv[1], 'r') as f:\n\
    \x20   out = []\n\
    \x20   for k in sorted(f):\n\
    \x20       d = f[k]\n\
    \x20       at = {d.id.get_chunk_info(i).chunk_offset: d.id.get_chunk_info(i).byte_offset\n\
    \x20             for i in range(d.id.get_num_chunks())}\n\
    \x20       out.append(f'{k}={at[(0, 4)] < at[(0, 0)]}')\n\
    \x20   print(';'.join(out))\n";

fn ab_values() -> Vec<i32> {
    let mut v = vec![0; 32];
    v[0..4].fill(1);
    v[4..8].fill(2);
    v[8..12].fill(3);
    v
}

/// Chunk A is written in part, then B, then: A again, which moves it one
/// place toward the tail, so B is placed below A; or B whole, which enters
/// the cache as A did, so A is placed below B; or a read of A, which moves
/// it as a write does. Each as libhdf5 places them.
#[test]
fn chunks_are_placed_in_the_order_the_cache_lets_them_go() {
    let path = tmp("order");
    let file = H5File::create(&path).unwrap();
    for prefix in ["", "whole_", "read_"] {
        for (index, max) in [("fa", None), ("ea", Some([None, Some(8)]))] {
            let mut b = file.new_dataset::<i32>().shape([4, 8]).chunk(&[4, 4]);
            if let Some(max) = max {
                b = b.max_shape(&max);
            }
            let ds = b.create(&format!("{prefix}{index}")).unwrap();
            ds.write_slice(&[0, 0], &[1, 4], &[1; 4]).unwrap();
            match prefix {
                "whole_" => ds.write_slice(&[0, 4], &[4, 4], &[2; 16]).unwrap(),
                _ => ds.write_slice(&[0, 4], &[1, 4], &[2; 4]).unwrap(),
            }
            match prefix {
                "" => ds.write_slice(&[1, 0], &[1, 4], &[3; 4]).unwrap(),
                "read_" => assert_eq!(ds.read_slice::<i32>(&[1, 0], &[1, 4]).unwrap(), [0; 4]),
                _ => {}
            }
        }
    }
    file.close().unwrap();

    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("fa").unwrap().read_raw::<i32>().unwrap(),
        ab_values()
    );
    assert_eq!(
        file.dataset("ea").unwrap().read_raw::<i32>().unwrap(),
        ab_values()
    );
    let mut whole = ab_values();
    whole[8..12].fill(0);
    for r in 1..4 {
        whole[r * 8 + 4..r * 8 + 8].fill(2);
    }
    assert_eq!(
        file.dataset("whole_fa").unwrap().read_raw::<i32>().unwrap(),
        whole
    );
    drop(file);
    let want = "ea=True;fa=True;read_ea=True;read_fa=True;whole_ea=False;whole_fa=False";
    for got in libhdf5(Path::new(FIXTURE), B_BELOW_A) {
        assert_eq!(got, want, "libhdf5's own file");
    }
    for got in libhdf5(&path, B_BELOW_A) {
        assert_eq!(got, want);
    }
    std::fs::remove_file(&path).ok();
}

/// An 8x64 u8 dataset `z` in 4x64 chunks under a mandatory LZF stage, which
/// fails on a chunk that does not shrink.
fn lzf_dataset(file: &H5File) -> rust_hdf5::H5Dataset {
    let lzf = FilterPipeline {
        filters: vec![Filter {
            id: FILTER_LZF,
            flags: 0,
            cd_values: vec![0, 0, 0],
            name: None,
        }],
    };
    file.new_dataset::<u8>()
        .shape([8, 64])
        .chunk(&[4, 64])
        .filter_pipeline(lzf)
        .create("z")
        .unwrap()
}

/// 4x63 bytes no compressor shrinks.
fn noise() -> Vec<u8> {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    (0..4 * 63)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

/// libhdf5 writes 1024x3072 i32 into datasets of 64x64 and of 4096-element
/// chunks, one write each, more than the cache holds, and prints whether
/// each dataset of the file in `argv[1]` holds the same elements and places
/// its chunks in the same order as libhdf5's.
const SAME_AS_ONE_WRITE: &str = "import h5py, sys, numpy as np\n\
    a = np.arange(1024 * 3072, dtype='<i4').reshape(1024, 3072)\n\
    with h5py.File(sys.argv[2], 'w', libver='latest') as f:\n\
    \x20   f.create_dataset('big2d', (1024, 3072), '<i4', chunks=(64, 64))[...] = a\n\
    \x20   f.create_dataset('big1d', (1024 * 3072,), '<i4', chunks=(4096,))[...] = a.ravel()\n\
    def order(path):\n\
    \x20   with h5py.File(path, 'r') as f:\n\
    \x20       for k in sorted(f):\n\
    \x20           d = f[k]\n\
    \x20           assert (d[...] == a.reshape(d.shape)).all(), k\n\
    \x20           info = [d.id.get_chunk_info(i) for i in range(d.id.get_num_chunks())]\n\
    \x20           yield k, [c.chunk_offset for c in sorted(info, key=lambda c: c.byte_offset)]\n\
    print(';'.join(f'{k}={o == t}' for (k, o), (_, t) in zip(order(sys.argv[1]), order(sys.argv[2]))))\n";

/// A write larger than the cache lets whole chunks go before it returns:
/// they are stored from the write's own buffer, in one run or gathered,
/// and placed in the order libhdf5 places them.
#[test]
fn a_write_larger_than_the_cache_places_its_chunks_as_libhdf5_does() {
    let path = tmp("one_write");
    let theirs = tmp("one_write_libhdf5");
    let a: Vec<i32> = (0..1024 * 3072).collect();
    let file = H5File::create(&path).unwrap();
    file.new_dataset::<i32>()
        .shape([1024u64, 3072])
        .chunk(&[64, 64])
        .create("big2d")
        .unwrap()
        .write_slice(&[0, 0], &[1024, 3072], &a)
        .unwrap();
    file.new_dataset::<i32>()
        .shape([1024u64 * 3072])
        .chunk(&[4096])
        .create("big1d")
        .unwrap()
        .write_slice(&[0], &[1024 * 3072], &a)
        .unwrap();
    file.close().unwrap();

    for py in common::pythons("the libhdf5 check") {
        let got = common::run_python(&py, |c| {
            c.args(["-c", SAME_AS_ONE_WRITE]).args([&path, &theirs])
        });
        assert_eq!(got.trim(), "big1d=True;big2d=True", "{}", py.display());
    }
    std::fs::remove_file(&path).ok();
    std::fs::remove_file(&theirs).ok();
}

/// One filtered write of twelve 1 MiB chunks into the 8 MiB cache encodes
/// the four it evicts and the eight it leaves cached in one wave; each
/// chunk keeps its own bytes.
#[test]
fn a_filtered_write_larger_than_the_cache_keeps_each_chunks_bytes() {
    let path = tmp("filtered_one_write");
    let a: Vec<i32> = (0..12 * 256 * 1024).map(|i: i32| i ^ (i >> 7)).collect();
    let file = H5File::create(&path).unwrap();
    file.new_dataset::<i32>()
        .shape([12u64, 256 * 1024])
        .chunk(&[1, 256 * 1024])
        .shuffle()
        .create("s")
        .unwrap()
        .write_raw(&a)
        .unwrap();
    file.close().unwrap();
    let got: Vec<i32> = H5File::open(&path)
        .unwrap()
        .dataset("s")
        .unwrap()
        .read_raw()
        .unwrap();
    assert!(got == a);
    std::fs::remove_file(&path).ok();
}

/// A chunk the filter cannot encode is refused when it is flushed, not when
/// the partial write patches it, and its entry stays dirty: a later write
/// that makes it encodable is flushed in its place, as `H5Fflush` fails and
/// then succeeds in libhdf5.
#[test]
fn an_encode_error_waits_for_the_flush_and_the_chunk_stays_dirty() {
    let path = tmp("lzf");
    let file = H5File::create(&path).unwrap();
    let ds = lzf_dataset(&file);
    ds.write_slice(&[0, 0], &[4, 63], &noise()).unwrap();
    let err = file.flush().unwrap_err().to_string();
    assert!(err.contains("LZF"), "{err}");
    ds.write_slice(&[0, 0], &[4, 64], &[0u8; 256]).unwrap();
    file.flush().unwrap();
    file.close().unwrap();

    let got = H5File::open(&path)
        .unwrap()
        .dataset("z")
        .unwrap()
        .read_raw::<u8>()
        .unwrap();
    assert_eq!(got, vec![0u8; 512]);
    for got in libhdf5(&path, VALUES) {
        assert_eq!(got, format!("z={:?}", vec![0; 512]));
    }
    std::fs::remove_file(&path).ok();
}

/// A delete writes the freed dataset's cached chunks first, as its close
/// does (`H5D__chunk_dest`), and one it cannot write fails the delete
/// before the name goes: the dataset stays, whole, and a later delete takes
/// it.
#[test]
fn a_delete_that_cannot_write_a_cached_chunk_changes_nothing() {
    let path = tmp("delete_error");
    let file = H5File::create(&path).unwrap();
    let noise = noise();
    let ds = lzf_dataset(&file);
    ds.write_slice(&[0, 0], &[4, 63], &noise).unwrap();
    let err = file.delete_dataset("z").unwrap_err().to_string();
    assert!(err.contains("LZF"), "{err}");
    let kept = file
        .dataset("z")
        .unwrap()
        .read_slice::<u8>(&[0, 0], &[4, 63]);
    assert_eq!(kept.unwrap(), noise);
    ds.write_slice(&[0, 0], &[4, 64], &[0u8; 256]).unwrap();
    file.delete_dataset("z").unwrap();
    drop(ds);
    file.close().unwrap();

    assert!(H5File::open(&path).unwrap().dataset("z").is_err());
    for got in libhdf5(&path, VALUES) {
        assert_eq!(got, "");
    }
    std::fs::remove_file(&path).ok();
}

/// The last handle's drop stores the chunks it can and drops the one it
/// cannot, as `H5Dclose` evicts every entry (`H5D__chunk_dest`): a later
/// handle's partial write of that chunk starts from the fill value. The
/// failure `H5Dclose` would return is the file's next flush's, once.
#[test]
fn a_chunk_the_last_handle_fails_to_write_is_dropped() {
    let path = tmp("drop_error");
    let file = H5File::create(&path).unwrap();
    let ds = lzf_dataset(&file);
    ds.write_slice(&[0, 0], &[4, 63], &noise()).unwrap();
    ds.write_slice(&[4, 0], &[4, 64], &[1u8; 256]).unwrap();
    drop(ds);
    let ds = file.dataset_writer("z").unwrap();
    ds.write_slice(&[0, 0], &[3, 64], &[2u8; 192]).unwrap();
    let err = file.flush().unwrap_err().to_string();
    assert!(err.contains("LZF"), "{err}");
    file.close().unwrap();
    drop(ds);

    let mut want = vec![2u8; 192];
    want.extend([0u8; 64]);
    want.extend([1u8; 256]);
    let got = H5File::open(&path)
        .unwrap()
        .dataset("z")
        .unwrap()
        .read_raw::<u8>()
        .unwrap();
    assert_eq!(got, want);
    for got in libhdf5(&path, VALUES) {
        assert_eq!(got, format!("z={want:?}"));
    }
    std::fs::remove_file(&path).ok();
}

/// A dirty chunk is what the session's own reads see: a whole read, a
/// slice, and a direct chunk read, which writes it first as
/// `H5D__chunk_direct_read` does.
#[test]
fn a_dirty_chunk_reads_back_in_the_session() {
    let path = tmp("readback");
    let file = H5File::create(&path).unwrap();
    let plain = file
        .new_dataset::<i32>()
        .shape([4, 8])
        .chunk(&[4, 4])
        .max_shape(&[None, Some(8)])
        .create("plain")
        .unwrap();
    plain.write_slice(&[1, 1], &[2, 2], &[5, 6, 7, 8]).unwrap();
    let mut want = vec![0; 32];
    want[9] = 5;
    want[10] = 6;
    want[17] = 7;
    want[18] = 8;
    assert_eq!(plain.read_raw::<i32>().unwrap(), want);
    assert_eq!(
        plain.read_slice::<i32>(&[1, 0], &[2, 4]).unwrap(),
        [0, 5, 6, 0, 0, 7, 8, 0]
    );
    let (raw, mask) = plain.read_chunk_raw_at(&[0, 0]).unwrap();
    let chunk: Vec<i32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect();
    let mut tile = vec![0; 16];
    tile[5] = 5;
    tile[6] = 6;
    tile[9] = 7;
    tile[10] = 8;
    assert_eq!((chunk, mask), (tile, 0));
    // A write after the read patches the chunk again.
    plain.write_slice(&[3, 7], &[1, 1], &[9]).unwrap();
    want[31] = 9;
    assert_eq!(plain.read_raw::<i32>().unwrap(), want);
    file.close().unwrap();

    for got in libhdf5(&path, VALUES) {
        assert_eq!(got, format!("plain={want:?}"));
    }
    std::fs::remove_file(&path).ok();
}

/// A whole chunk written by a direct chunk write supersedes the cached one,
/// which is dropped unwritten, as `H5D__chunk_direct_write` evicts it.
#[cfg(feature = "deflate")]
#[test]
fn a_direct_chunk_write_supersedes_the_cached_chunk() {
    let path = tmp("direct");
    let file = H5File::create(&path).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .shape([4, 8])
        .chunk(&[4, 4])
        .deflate(1)
        .create("d")
        .unwrap();
    ds.write_slice(&[0, 0], &[1, 4], &[1; 4]).unwrap();
    let sevens: Vec<u8> = [7i32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
    ds.write_chunk_at(&[0, 0], &sevens).unwrap();
    // B is cached after the direct write of A and still reaches the file.
    ds.write_slice(&[0, 4], &[1, 4], &[2; 4]).unwrap();
    file.close().unwrap();

    let mut want = vec![0; 32];
    for r in 0..4 {
        want[r * 8..r * 8 + 4].fill(7);
    }
    want[4..8].fill(2);
    for got in libhdf5(&path, VALUES) {
        assert_eq!(got, format!("d={want:?}"));
    }
    std::fs::remove_file(&path).ok();
}

/// Dirty filtered chunks written together, by one batch encode (in
/// parallel under `parallel`), are each stored as the chunk they hold.
#[cfg(feature = "deflate")]
#[test]
fn dirty_filtered_chunks_written_together_keep_their_own_bytes() {
    let path = tmp("batch");
    let file = H5File::create(&path).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .shape([4, 32])
        .chunk(&[4, 4])
        .shuffle_deflate(1)
        .create("d")
        .unwrap();
    for c in 0..8u64 {
        ds.write_slice(&[1, c * 4], &[2, 4], &[c as i32 + 1; 8])
            .unwrap();
    }
    file.close().unwrap();

    let want: Vec<i32> = (0..4 * 32)
        .map(|i| match i / 32 {
            1 | 2 => i % 32 / 4 + 1,
            _ => 0,
        })
        .collect();
    for got in libhdf5(&path, VALUES) {
        assert_eq!(got, format!("d={want:?}"));
    }
    std::fs::remove_file(&path).ok();
}

/// Run `op` on a copy of the vlen fixture after a partial write to its
/// `chunked` dataset, with or without a flush in between, and return the
/// closed file's bytes.
fn vlen_after(op: &str, flush_first: bool) -> Vec<u8> {
    let path = tmp(&format!("vlen_{op}_{flush_first}"));
    std::fs::copy(VLEN_FIXTURE, &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    let ds = file.dataset_writer("chunked").unwrap();
    let long = "x".repeat(300);
    ds.write_vlen_strings_slice_nd(&[2, 0], &[1, 3], &[&long, "b", "c"])
        .unwrap();
    if flush_first {
        file.flush().unwrap();
    }
    match op {
        "shrink" => ds.set_extent(&[2, 6]).unwrap(),
        "delete" => {
            drop(ds);
            file.delete_dataset("chunked").unwrap();
        }
        _ => unreachable!(),
    }
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).ok();
    bytes
}

/// A shrink and a delete find the cached chunks as if they had been
/// written: the chunks past the extent and the heap objects they name are
/// freed with them, so the file is the one a flush first would leave.
#[test]
fn a_shrink_and_a_delete_find_the_cached_chunks_written() {
    for op in ["shrink", "delete"] {
        assert!(
            vlen_after(op, false) == vlen_after(op, true),
            "{op}: the cached chunks were not freed as written ones are"
        );
    }

    // Values: the chunk past the new extent is gone, the one the extent
    // cuts reads fill past it once the extent grows back.
    let path = tmp("shrink_values");
    let file = H5File::create(&path).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .shape([8, 4])
        .chunk(&[2, 4])
        .max_shape(&[None, Some(4)])
        .create("d")
        .unwrap();
    ds.write_slice(&[2, 0], &[2, 2], &[5, 5, 7, 7]).unwrap();
    ds.write_slice(&[6, 0], &[1, 2], &[9, 9]).unwrap();
    ds.set_extent(&[3, 4]).unwrap();
    ds.set_extent(&[8, 4]).unwrap();
    file.close().unwrap();
    let mut want = vec![0; 32];
    want[8] = 5;
    want[9] = 5;
    for got in libhdf5(&path, VALUES) {
        assert_eq!(got, format!("d={want:?}"));
    }
    std::fs::remove_file(&path).ok();
}

/// A SWMR flush writes the cached chunks before it publishes the index.
#[test]
fn a_swmr_flush_publishes_the_cached_chunks() {
    let path = tmp("swmr");
    let mut w = SwmrFileWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
    let g = w.create_grid_dataset::<i32>("g", &[4, 8], &[4, 4]).unwrap();
    w.start_swmr().unwrap();
    let five: Vec<u8> = [5i32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    w.write_slice(g, &[1, 2], &[1, 4], &five).unwrap();
    // Patched where it lies by a second partial write.
    let six: Vec<u8> = 6i32.to_le_bytes().to_vec();
    w.write_slice(g, &[1, 3], &[1, 1], &six).unwrap();
    // The fill value is fixed once the cache holds a written chunk.
    assert!(w.set_dataset_fill_value(g, &1i32).is_err());
    w.flush().unwrap();

    let mut r = SwmrFileReader::open_with_locking(&path, FileLocking::Disabled).unwrap();
    let mut want = vec![0; 32];
    want[10..14].copy_from_slice(&[5, 6, 5, 5]);
    assert_eq!(r.read_dataset::<i32>("g").unwrap(), want);
    drop(r);
    w.close().unwrap();
    std::fs::remove_file(&path).ok();
}

/// A file dropped without `close` still gets its cached chunks.
#[test]
fn a_drop_without_close_writes_the_cached_chunks() {
    let path = tmp("drop");
    {
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([4, 8])
            .chunk(&[4, 4])
            .create("d")
            .unwrap();
        ds.write_slice(&[2, 2], &[1, 4], &[4; 4]).unwrap();
    }
    let mut want = vec![0; 32];
    want[18..22].fill(4);
    for got in libhdf5(&path, VALUES) {
        assert_eq!(got, format!("d={want:?}"));
    }
    std::fs::remove_file(&path).ok();
}
