//! A chunk the cache cannot store is reported and dropped, and the others
//! are stored whatever it did, as `H5D__chunk_flush` and `H5D__chunk_dest`
//! go on past a failed entry and `H5F__flush_phase1` past a failed dataset
//! (H5Dchunk.c:3697-3701, :3803, H5Fint.c:2305-2307 at eeba6ab8): the close
//! returns the failure and the file is still written. A mandatory LZF stage
//! fails every chunk it cannot shrink. `fixtures/chunk_store_failure.h5` is
//! libhdf5's file for the same writes (`gen_chunk_store_failure.py`); 1.14.6
//! and 2.0 agree on it.

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::filter::{Filter, FilterPipeline, FILTER_LZF};
use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/chunk_store_failure.h5";
const READ_FIXTURE: &str = "tests/fixtures/chunk_store_failure_read.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

fn tmp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_chunk_store_failure_{label}_{}.h5",
        std::process::id()
    ))
}

/// What `script` prints for `path` under each installed libhdf5.
fn libhdf5(path: &Path, script: &str) -> Vec<String> {
    PYTHONS
        .iter()
        .filter(|py| Path::new(py).exists())
        .map(|py| {
            let out = std::process::Command::new("timeout")
                .args(["15", py, "-I", "-c", script, path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap().trim().to_string()
        })
        .collect()
}

/// The chunks each dataset stores, in address order.
const STORED: &str = "import h5py, sys\n\
    with h5py.File(sys.argv[1], 'r') as f:\n\
    \x20   for n in sorted(f):\n\
    \x20       d = f[n]\n\
    \x20       c = sorted((i.byte_offset, i.chunk_offset[0] // d.chunks[0]) for i in\n\
    \x20                  map(d.id.get_chunk_info, range(d.id.get_num_chunks())))\n\
    \x20       print(n, [k for _, k in c])\n";

fn lzf() -> FilterPipeline {
    FilterPipeline {
        filters: vec![Filter {
            id: FILTER_LZF,
            flags: 0,
            cd_values: vec![0, 0, 0],
            name: None,
        }],
    }
}

/// `n` values LZF cannot shrink.
fn noise(n: usize, seed: u64) -> Vec<i32> {
    let mut x = 0x2545_f491_4f6c_dd1d ^ seed;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as i32
        })
        .collect()
}

#[test]
fn a_chunk_that_does_not_store_fails_the_close_and_the_file_is_still_written() {
    let path = tmp("close");
    let file = H5File::create(&path).unwrap();
    file.new_dataset::<i32>()
        .shape([16])
        .chunk(&[8])
        .create("good")
        .unwrap()
        .write_raw(&(0..16).collect::<Vec<i32>>())
        .unwrap();
    let bad = file
        .new_dataset::<i32>()
        .shape([32])
        .chunk(&[8])
        .filter_pipeline(lzf())
        .create("bad")
        .unwrap();
    let noise = noise(32, 1);
    let data: Vec<i32> = (0..32)
        .map(|i| if i / 8 % 2 == 0 { noise[i] } else { 7 })
        .collect();
    for start in (0..32).step_by(4) {
        bad.write_slice(&[start as u64], &[4], &data[start..start + 4])
            .unwrap();
    }
    let err = file.close().unwrap_err().to_string();
    assert!(err.contains("LZF"), "{err}");
    drop(bad);

    let want: Vec<i32> = (0..32)
        .map(|i| if i / 8 % 2 == 0 { 0 } else { 7 })
        .collect();
    for path in [path.as_path(), Path::new(FIXTURE)] {
        let file = H5File::open(path).unwrap();
        let good = file.dataset("good").unwrap().read_raw::<i32>().unwrap();
        assert_eq!(good, (0..16).collect::<Vec<_>>());
        assert_eq!(
            file.dataset("bad").unwrap().read_raw::<i32>().unwrap(),
            want
        );
    }
    let fixture = libhdf5(Path::new(FIXTURE), STORED);
    assert_eq!(libhdf5(&path, STORED), fixture);
    for got in fixture {
        assert_eq!(got, "bad [1, 3]\ngood [0, 1]");
    }
    std::fs::remove_file(&path).ok();
}

/// A handle's drop has no caller to fail, so a chunk the drop does not
/// store stays cached, and the file's close returns the failure.
#[test]
fn a_chunk_a_dropped_handle_does_not_store_fails_the_close() {
    let path = tmp("drop");
    let file = H5File::create(&path).unwrap();
    let bad = file
        .new_dataset::<i32>()
        .shape([16])
        .chunk(&[8])
        .filter_pipeline(lzf())
        .create("bad")
        .unwrap();
    let noise = noise(8, 2);
    bad.write_slice(&[0], &[4], &noise[..4]).unwrap();
    bad.write_slice(&[4], &[4], &noise[4..]).unwrap();
    bad.write_slice(&[8], &[4], &[7; 4]).unwrap();
    drop(bad);
    let err = file.close().unwrap_err().to_string();
    assert!(err.contains("LZF"), "{err}");

    let got = H5File::open(&path)
        .unwrap()
        .dataset("bad")
        .unwrap()
        .read_raw::<i32>()
        .unwrap();
    assert_eq!(got, [[0; 8], [7, 7, 7, 7, 0, 0, 0, 0]].concat());
    std::fs::remove_file(&path).ok();
}

/// A chunk that does not store as it leaves the cache fails the write that
/// evicted it and is gone: the next write, whose chunk leaves cleanly, is
/// not refused for it. The default cache holds sixteen 512 KiB chunks, so
/// write `i` evicts chunk `i - 16`; even chunks are sevens and odd ones
/// noise. libhdf5 1.14.6 (given 2.0's cache) and 2.0 fail write 17 and not
/// 16 or 18 alike. Past that they part: libhdf5's failed write leaves its
/// own chunk out of the cache, so its next eviction comes a write later and
/// it fails writes 17, 20, 23 and so on, while the chunk of a write the
/// crate fails as it ends is cached.
#[test]
fn a_chunk_that_does_not_store_as_it_leaves_fails_only_the_write_that_evicts_it() {
    const CHUNK: usize = 131072;
    const N: usize = 40;
    let path = tmp("evict");
    let file = H5File::create(&path).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .shape([(N * CHUNK) as u64])
        .chunk(&[CHUNK as u64])
        .filter_pipeline(lzf())
        .create("evicted")
        .unwrap();
    let failed: Vec<bool> = (0..N)
        .map(|i| {
            let data = if i % 2 == 0 {
                vec![7; CHUNK]
            } else {
                noise(CHUNK, i as u64)
            };
            ds.write_slice(&[(i * CHUNK) as u64], &[CHUNK as u64], &data)
                .is_err()
        })
        .collect();
    let want: Vec<bool> = (0..N).map(|i| i >= 17 && i % 2 == 1).collect();
    assert_eq!(failed, want);
    assert!(file.close().is_err());
    drop(ds);

    let got = H5File::open(&path)
        .unwrap()
        .dataset("evicted")
        .unwrap()
        .read_raw::<i32>()
        .unwrap();
    for (i, chunk) in got.chunks(CHUNK).enumerate() {
        let v = if i % 2 == 0 { 7 } else { 0 };
        assert!(chunk.iter().all(|&x| x == v), "chunk {i}");
    }
    let even: Vec<String> = (0..N).step_by(2).map(|i| i.to_string()).collect();
    for got in libhdf5(&path, STORED) {
        assert_eq!(got, format!("evicted [{}]", even.join(", ")));
    }
    std::fs::remove_file(&path).ok();
}

/// A read that meets a chunk it let go to make room, and whose store then
/// fails, fails, and the chunk is gone: libhdf5 stores each chunk as it
/// leaves (H5Dchunk.c:4405 at eeba6ab8), so the read never sees what was
/// not stored, and the next read of the chunk gives fill.
/// `fixtures/chunk_store_failure_read.h5` is libhdf5's file for the same
/// calls (`gen_chunk_store_failure_read.py`).
#[test]
fn a_read_that_meets_a_chunk_that_does_not_store_fails_and_the_chunk_is_gone() {
    const C: usize = 131072;
    let path = tmp("read");
    let file = H5File::create(&path).unwrap();
    let d = file
        .new_dataset::<i32>()
        .shape([(21 * C) as u64])
        .chunk(&[C as u64])
        .filter_pipeline(lzf())
        .create("d")
        .unwrap();
    for i in 0..16 {
        d.write_slice(&[(i * C) as u64], &[C as u64], &vec![7; C])
            .unwrap();
    }
    file.close().unwrap();
    drop(d);

    let file = H5File::open_rw(&path).unwrap();
    let d = file.dataset("d").unwrap();
    d.write_slice(&[(20 * C) as u64], &[C as u64], &noise(C, 5))
        .unwrap();
    let err = d
        .read_slice::<i32>(&[0], &[(21 * C) as u64])
        .unwrap_err()
        .to_string();
    assert!(err.contains("LZF"), "{err}");
    let chunk_20 = |d: &rust_hdf5::H5Dataset| d.read_slice::<i32>(&[(20 * C) as u64], &[3]);
    assert_eq!(chunk_20(&d).unwrap(), [0, 0, 0]);
    file.close().unwrap();
    drop(d);

    let file = H5File::open(&path).unwrap();
    assert_eq!(chunk_20(&file.dataset("d").unwrap()).unwrap(), [0, 0, 0]);
    let fixture = libhdf5(Path::new(READ_FIXTURE), STORED);
    assert_eq!(libhdf5(&path, STORED), fixture);
    let stored: Vec<String> = (0..16).map(|i| i.to_string()).collect();
    for got in fixture {
        assert_eq!(got, format!("d [{}]", stored.join(", ")));
    }
    std::fs::remove_file(&path).ok();
}
