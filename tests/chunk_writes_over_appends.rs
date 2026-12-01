//! A whole-chunk write over rows an append still buffers replaces them: the
//! buffer must not land on top of it later.

use rust_hdf5::{H5Dataset, H5File};

fn tmp(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rust_hdf5_chunk_over_append_{name}_{}_{n}.h5",
        std::process::id()
    ))
}

const CHUNK: [i32; 6] = [100, 101, 102, 103, 104, 105];
const WANT: [i32; 12] = [0, 1, 2, 3, 4, 5, 100, 101, 102, 103, 104, 105];

fn chunk_bytes() -> Vec<u8> {
    CHUNK.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Rows 0..2 fill chunk 0; row 2 stays buffered, in chunk 1, which `write`
/// then replaces whole.
fn check(name: &str, deflate: bool, write: impl Fn(&H5Dataset)) {
    let path = tmp(name);
    let file = H5File::create(&path).unwrap();
    let mut b = file
        .new_dataset::<i32>()
        .shape([0usize, 3])
        .chunk(&[2, 3])
        .max_shape(&[None, Some(3)]);
    if deflate {
        b = b.deflate(4);
    }
    let ds = b.create("data").unwrap();
    ds.append(&(0..9).collect::<Vec<i32>>()).unwrap();
    write(&ds);
    ds.extend(&[4, 3]).unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), WANT, "{name} in the session");
    drop(ds);
    file.close().unwrap();
    let got = H5File::open(&path)
        .unwrap()
        .dataset("data")
        .unwrap()
        .read_raw::<i32>()
        .unwrap();
    assert_eq!(got, WANT, "{name} after close");
    std::fs::remove_file(&path).ok();
}

#[test]
fn write_chunk() {
    check("linear", false, |ds| {
        ds.write_chunk(1, &chunk_bytes()).unwrap()
    });
}

#[test]
fn write_chunk_at() {
    check("coords", false, |ds| {
        ds.write_chunk_at(&[1, 0], &chunk_bytes()).unwrap()
    });
}

#[test]
fn write_chunks_batch() {
    check("batch", false, |ds| {
        ds.write_chunks_batch(&[(1, &chunk_bytes())]).unwrap()
    });
}

#[test]
#[cfg(feature = "deflate")]
fn write_chunk_raw() {
    check("raw", true, |ds| {
        ds.write_chunk_raw(1, &chunk_bytes(), 1).unwrap()
    });
}

#[test]
#[cfg(feature = "deflate")]
fn write_chunk_raw_at() {
    check("raw_coords", true, |ds| {
        ds.write_chunk_raw_at(&[1, 0], &chunk_bytes(), 1).unwrap()
    });
}
