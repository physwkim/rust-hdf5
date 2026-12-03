//! Fill-value messages of versions 1 and 2 store the value's size signed
//! (`INT32DECODE` in `H5O__fill_new_decode`). A size of -1 is an undefined
//! fill value; any other negative size leaves `H5P_is_fill_value_defined`
//! with no answer, and libhdf5 still opens the dataset and reads its written
//! data, failing only what needs the fill value (develop after cfcd7fe7421).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::{FillValue, H5File, Hyperslab, LibverBound, RegularHyperslab, Selection};

const FILL: i32 = 0x1a2b_3c4d;

fn tmp(label: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "rust_hdf5_fill_value_negative_size_{label}_{}_{}.h5",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ))
}

enum Storage {
    Written,
    Unwritten,
    FirstChunkOnly,
}

/// Put `with` at offset `at` of the one `len`-byte window of `bytes` that
/// `found` accepts.
fn patch_once(bytes: &mut [u8], len: usize, found: impl Fn(&[u8]) -> bool, at: usize, with: &[u8]) {
    let hits: Vec<usize> = (0..=bytes.len() - len)
        .filter(|&i| found(&bytes[i..i + len]))
        .collect();
    assert_eq!(hits.len(), 1);
    bytes[hits[0] + at..hits[0] + at + with.len()].copy_from_slice(with);
}

/// A classic file (version-2 fill-value message) holding one dataset `d` of
/// four `i32` with fill value `FILL`, its fill size rewritten to `size`.
fn file_with_fill_size(label: &str, storage: Storage, size: Option<i32>) -> PathBuf {
    let path = tmp(label);
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&path)
        .unwrap();
    let builder = file.new_dataset::<i32>().shape([4]).fill_value(FILL);
    match storage {
        Storage::Written | Storage::Unwritten => {
            builder.create("d").unwrap().write_raw(&[10, 20, 30, 40])
        }
        Storage::FirstChunkOnly => {
            builder
                .chunk(&[2])
                .create("d")
                .unwrap()
                .write_slice(&[0], &[2], &[10, 20])
        }
    }
    .unwrap();
    file.close().unwrap();

    let mut bytes = std::fs::read(&path).unwrap();
    if let Storage::Unwritten = storage {
        // Contiguous layout (version 3) of 16 bytes: undefine its address,
        // which is how libhdf5 leaves a dataset never written.
        let found = |w: &[u8]| w[..2] == [3, 1] && w[10..] == 16u64.to_le_bytes();
        patch_once(&mut bytes, 18, found, 2, &u64::MAX.to_le_bytes());
    }
    if let Some(size) = size {
        // Defined, size 4, then the value: the version-2 message's tail.
        let mut tail = vec![1u8, 4, 0, 0, 0];
        tail.extend_from_slice(&FILL.to_le_bytes());
        patch_once(
            &mut bytes,
            tail.len(),
            |w| w == tail,
            1,
            &size.to_le_bytes(),
        );
    }
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Patch the one version-2 fill value `FILL` in `path` to size `size`.
fn patch_fill_size(path: &Path, size: i32) {
    let mut bytes = std::fs::read(path).unwrap();
    let mut tail = vec![1u8, 4, 0, 0, 0];
    tail.extend_from_slice(&FILL.to_le_bytes());
    patch_once(
        &mut bytes,
        tail.len(),
        |w| w == tail,
        1,
        &size.to_le_bytes(),
    );
    std::fs::write(path, bytes).unwrap();
}

/// A classic file holding `s`, four written `i32`, and `v`, a virtual
/// dataset of four `i32` with fill value `FILL` whose first `mapped`
/// elements are `s`'s, its fill size rewritten to `size`.
fn virtual_file_with_fill_size(label: &str, mapped: u64, size: i32) -> PathBuf {
    let path = tmp(label);
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&path)
        .unwrap();
    file.new_dataset::<i32>()
        .shape([4])
        .create("s")
        .unwrap()
        .write_raw(&[10, 20, 30, 40])
        .unwrap();
    let head = Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0],
            stride: vec![1],
            count: vec![1],
            block: vec![mapped],
        }),
    };
    file.new_dataset::<i32>()
        .shape([4])
        .fill_value(FILL)
        .virtual_mapping(head.clone(), ".", "s", [4u64], head)
        .create("v")
        .unwrap();
    file.close().unwrap();
    patch_fill_size(&path, size);
    path
}

fn cleanup(path: &Path) {
    let _ = std::fs::remove_file(path);
}

#[test]
fn an_intact_fill_value_fills_what_was_not_written() {
    let path = file_with_fill_size("intact_written", Storage::Written, None);
    let file = H5File::open(&path).unwrap();
    let d = file.dataset("d").unwrap();
    assert_eq!(d.read_raw::<i32>().unwrap(), [10, 20, 30, 40]);
    assert_eq!(
        d.fill_value().unwrap(),
        FillValue::UserDefined(FILL.to_le_bytes().to_vec())
    );
    drop(file);
    cleanup(&path);

    let path = file_with_fill_size("intact_unwritten", Storage::Unwritten, None);
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        [FILL; 4]
    );
    drop(file);
    cleanup(&path);

    let path = file_with_fill_size("intact_partial", Storage::FirstChunkOnly, None);
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        [10, 20, FILL, FILL]
    );
    drop(file);
    cleanup(&path);
}

#[test]
fn a_negative_fill_size_still_reads_written_data() {
    let path = file_with_fill_size("negative_written", Storage::Written, Some(-0x0100_0000));
    let file = H5File::open(&path).unwrap();
    let d = file.dataset("d").unwrap();
    assert_eq!(d.read_raw::<i32>().unwrap(), [10, 20, 30, 40]);
    assert!(d.fill_value().is_err());
    drop(file);
    cleanup(&path);
}

#[test]
fn a_negative_fill_size_refuses_a_read_that_needs_the_fill() {
    let path = file_with_fill_size("negative_unwritten", Storage::Unwritten, Some(-0x0100_0000));
    let file = H5File::open(&path).unwrap();
    assert!(file.dataset("d").unwrap().read_raw::<i32>().is_err());
    drop(file);
    cleanup(&path);

    let path = file_with_fill_size(
        "negative_partial",
        Storage::FirstChunkOnly,
        Some(-0x0100_0000),
    );
    let file = H5File::open(&path).unwrap();
    let d = file.dataset("d").unwrap();
    assert!(d.read_raw::<i32>().is_err());
    assert!(d.read_slice::<i32>(&[2], &[2]).is_err());
    assert_eq!(d.read_slice::<i32>(&[0], &[2]).unwrap(), [10, 20]);
    drop(file);
    cleanup(&path);
}

#[test]
fn a_fill_size_of_minus_one_is_an_undefined_fill_value() {
    let path = file_with_fill_size("minus_one_written", Storage::Written, Some(-1));
    let file = H5File::open(&path).unwrap();
    let d = file.dataset("d").unwrap();
    assert_eq!(d.fill_value().unwrap(), FillValue::Undefined);
    assert_eq!(d.read_raw::<i32>().unwrap(), [10, 20, 30, 40]);
    drop(file);
    cleanup(&path);

    let path = file_with_fill_size("minus_one_partial", Storage::FirstChunkOnly, Some(-1));
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d")
            .unwrap()
            .read_slice::<i32>(&[0], &[2])
            .unwrap(),
        [10, 20]
    );
    drop(file);
    cleanup(&path);
}

#[test]
fn a_negative_fill_size_refuses_only_a_virtual_read_left_partly_unmapped() {
    let path = virtual_file_with_fill_size("virtual_all", 4, -0x0100_0000);
    let file = H5File::open(&path).unwrap();
    let v = file.dataset("v").unwrap();
    assert!(v.fill_value().is_err());
    assert_eq!(v.read_raw::<i32>().unwrap(), [10, 20, 30, 40]);
    drop(file);
    cleanup(&path);

    let path = virtual_file_with_fill_size("virtual_half", 2, -0x0100_0000);
    let file = H5File::open(&path).unwrap();
    let v = file.dataset("v").unwrap();
    assert!(v.read_raw::<i32>().is_err());
    assert!(v.read_slice::<i32>(&[1], &[2]).is_err());
    assert_eq!(v.read_slice::<i32>(&[0], &[2]).unwrap(), [10, 20]);
    drop(file);
    cleanup(&path);
}
