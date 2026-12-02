//! A fletcher32 chunk is read only when its trailer is the checksum of the
//! bytes before it, as `H5Z__filter_fletcher32` checks: either the sum or,
//! as releases before 1.6.3 stored it, the sum with each 16-bit half
//! byte-swapped.

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::filter::{
    Filter, FilterPipeline, FILTER_FLETCHER32, FLAG_MANDATORY,
};
use rust_hdf5::H5File;

fn tmp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_fletcher32_checksum_{label}_{}.h5",
        std::process::id()
    ))
}

fn fletcher32() -> FilterPipeline {
    FilterPipeline {
        filters: vec![Filter {
            id: FILTER_FLETCHER32,
            flags: FLAG_MANDATORY,
            cd_values: vec![],
            name: None,
        }],
    }
}

fn values() -> Vec<i32> {
    (0..64).collect()
}

/// A file holding `d`, 64 `i32` in four fletcher32 chunks, and the stored
/// bytes of its second chunk.
fn checksummed(label: &str) -> (PathBuf, Vec<u8>) {
    let path = tmp(label);
    let file = H5File::create(&path).unwrap();
    file.new_dataset::<i32>()
        .shape([64])
        .chunk(&[16])
        .filter_pipeline(fletcher32())
        .create("d")
        .unwrap()
        .write_raw(&values())
        .unwrap();
    file.close().unwrap();
    let (stored, mask) = H5File::open(&path)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read_chunk_raw_at(&[1])
        .unwrap();
    assert_eq!((stored.len(), mask), (68, 0));
    (path, stored)
}

/// Replace the second chunk's stored bytes in place.
fn restore_chunk(path: &Path, stored: &[u8], f: impl FnOnce(&mut [u8])) {
    let mut bytes = std::fs::read(path).unwrap();
    let at: Vec<usize> = bytes
        .windows(stored.len())
        .enumerate()
        .filter(|&(_, w)| w == stored)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(at.len(), 1);
    f(&mut bytes[at[0]..at[0] + stored.len()]);
    std::fs::write(path, bytes).unwrap();
}

fn read(path: &Path) -> rust_hdf5::Result<Vec<i32>> {
    H5File::open(path)?.dataset("d")?.read_raw::<i32>()
}

#[test]
fn a_chunk_whose_data_no_longer_matches_its_checksum_is_refused() {
    let (path, stored) = checksummed("flipped");
    restore_chunk(&path, &stored, |chunk| chunk[3] ^= 0x40);
    let err = read(&path).unwrap_err().to_string();
    assert!(err.contains("Fletcher32 checksum"), "{err}");
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_checksum_stored_with_its_halves_byte_swapped_is_accepted() {
    let (path, stored) = checksummed("swapped");
    restore_chunk(&path, &stored, |chunk| {
        let n = chunk.len();
        chunk[n - 4..].swap(0, 1);
        chunk[n - 4..].swap(2, 3);
    });
    assert_eq!(read(&path).unwrap(), values());
    std::fs::remove_file(&path).unwrap();
}
