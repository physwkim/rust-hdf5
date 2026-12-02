//! A dataset whose external file list reserves fewer bytes than its extent
//! fills, or whose reservations overflow when summed, is refused as it
//! opens, as `H5D__efl_init` (H5Defl.c:180-218) refuses it.

use rust_hdf5::H5File;
use std::path::{Path, PathBuf};

const UNLIMITED: u64 = u64::MAX;

struct Case {
    dir: PathBuf,
    path: PathBuf,
}

impl Case {
    fn new(label: &str, slots: &[(u64, u64)], sizes: &[u64]) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_external_storage_bounds_{label}_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let payload = dir.join("payload.raw");
        let bytes: Vec<u8> = (0..100i32).flat_map(i32::to_le_bytes).collect();
        std::fs::write(&payload, &bytes).unwrap();
        let path = dir.join("efl.h5");
        let name = payload.to_str().unwrap();
        let files: Vec<(&str, u64, u64)> = slots.iter().map(|&(o, s)| (name, o, s)).collect();
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([100usize])
                .external(&files)
                .create("dset")
                .unwrap()
                .write_raw(&(0..100).collect::<Vec<i32>>())
                .unwrap();
            file.close().unwrap();
        }
        patch_sizes(&path, slots, sizes);
        Self { dir, path }
    }

    fn read(&self) -> Result<Vec<i32>, String> {
        read(&self.path)
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn read(path: &Path) -> Result<Vec<i32>, String> {
    H5File::open(path)
        .and_then(|f| f.dataset("dset")?.read_raw::<i32>())
        .map_err(|e| e.to_string())
}

/// Rewrite each slot's size field, found by its unique (offset, size) pair,
/// and refresh the checksum of the header chunk holding it.
fn patch_sizes(path: &Path, slots: &[(u64, u64)], sizes: &[u64]) {
    let mut bytes = std::fs::read(path).unwrap();
    for (&(offset, size), &new) in slots.iter().zip(sizes) {
        let mut needle = offset.to_le_bytes().to_vec();
        needle.extend_from_slice(&size.to_le_bytes());
        let hits: Vec<usize> = bytes
            .windows(16)
            .enumerate()
            .filter(|(_, w)| *w == needle.as_slice())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(hits.len(), 1, "slot ({offset}, {size}) found at {hits:?}");
        let at = hits[0] + 8;
        bytes[at..at + 8].copy_from_slice(&new.to_le_bytes());
        refresh_ohdr_checksum(&mut bytes, at);
    }
    std::fs::write(path, &bytes).unwrap();
}

fn refresh_ohdr_checksum(bytes: &mut [u8], at: usize) {
    let Some(ohdr) = bytes[..at].windows(4).rposition(|w| w == b"OHDR") else {
        return;
    };
    let flags = bytes[ohdr + 5];
    let mut p = ohdr + 6;
    if flags & 0x20 != 0 {
        p += 16;
    }
    if flags & 0x10 != 0 {
        p += 4;
    }
    let width = 1usize << (flags & 3);
    let mut chunk0 = 0u64;
    for i in 0..width {
        chunk0 |= (bytes[p + i] as u64) << (8 * i);
    }
    let end = p + width + chunk0 as usize;
    assert!(
        at < end,
        "patched bytes are not in the header's first chunk"
    );
    let sum = rust_hdf5::format::checksum::checksum_metadata(&bytes[ohdr..end]);
    bytes[end..end + 4].copy_from_slice(&sum.to_le_bytes());
}

#[test]
fn external_storage_is_refused_where_h5d_efl_init_refuses_it() {
    let one = [(0, 400)];
    let two = [(0, 200), (200, 200)];
    for (label, slots, sizes, want) in [
        (
            "short",
            &one[..],
            &[399][..],
            "dataspace size exceeds external storage size",
        ),
        (
            "overflow",
            &two[..],
            &[1 << 63, 1 << 63][..],
            "total external storage size overflowed",
        ),
        (
            "unlimited_first",
            &two[..],
            &[UNLIMITED, 1][..],
            "total external storage size overflowed",
        ),
    ] {
        let case = Case::new(label, slots, sizes);
        let err = case.read().unwrap_err();
        assert!(err.contains(want), "{label}: {err}");
    }
    let want: Vec<i32> = (0..100).collect();
    for (label, slots, sizes) in [
        ("exact", &one[..], &[400][..]),
        ("unlimited_last", &one[..], &[UNLIMITED][..]),
        ("unlimited_first_then_empty", &two[..], &[UNLIMITED, 0][..]),
    ] {
        let case = Case::new(label, slots, sizes);
        assert_eq!(case.read().unwrap(), want, "{label}");
    }
}

#[test]
fn a_read_write_open_keeps_a_short_external_list_untouched() {
    let case = Case::new("rw_short", &[(0, 400)], &[399]);
    let file = H5File::open_rw(&case.path).unwrap();
    let err = file.dataset_writer("dset").err().unwrap().to_string();
    assert!(
        err.contains("kept exactly as it found it")
            && err.contains("dataspace size exceeds external storage size"),
        "{err}"
    );
    file.close().unwrap();
    let err = case.read().unwrap_err();
    assert!(
        err.contains("dataspace size exceeds external storage size"),
        "{err}"
    );
}

#[test]
fn a_list_whose_reservations_overflow_is_refused_at_create() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_external_storage_bounds_create_{}.h5",
        std::process::id()
    ));
    let file = H5File::create(&path).unwrap();
    for (label, max) in [("fixed", Some(4)), ("unlimited", None)] {
        let err = file
            .new_dataset::<i32>()
            .shape([4usize])
            .max_shape(&[max])
            .external(&[("a.raw", 0, 1 << 63), ("b.raw", 0, 1 << 63)])
            .create(label)
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("total external data size overflowed"),
            "{label}: {err}"
        );
    }
    file.close().unwrap();
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn each_slot_is_checked_as_h5pset_external_adds_it() {
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_external_storage_bounds_set_external_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("set_external.h5");
    let a = dir.join("a.raw");
    let a = a.to_str().unwrap();
    let file = H5File::create(&path).unwrap();
    let create = |label: &str, n: usize, slots: &[(&str, u64, u64)]| {
        file.new_dataset::<u8>()
            .shape([n])
            .external(slots)
            .create(label)
            .map(drop)
            .map_err(|e| e.to_string())
    };
    let overflowed = "total external data size overflowed";
    for (label, n, slots, want) in [
        (
            "empty_then_finite",
            100,
            &[("a", 0, 0), ("b", 0, 100)][..],
            overflowed,
        ),
        (
            "empty_then_empty",
            0,
            &[("a", 0, 0), ("b", 0, 0)][..],
            overflowed,
        ),
        (
            "negative_offset",
            100,
            &[("a", i64::MAX as u64 + 1, 100)][..],
            "negative external file offset",
        ),
    ] {
        let err = create(label, n, slots).unwrap_err();
        assert!(err.contains(want), "{label}: {err}");
    }
    for (label, slots) in [
        ("finite_then_empty", &[("a", 0, 100), ("b", 0, 0)][..]),
        (
            "empty_then_unlimited",
            &[("a", 0, 0), ("b", 0, UNLIMITED)][..],
        ),
        ("largest_offset", &[("a", i64::MAX as u64, 100)][..]),
        (
            "just_short_of_overflow",
            &[("a", 0, 1 << 63), ("b", 0, (1 << 63) - 1)][..],
        ),
    ] {
        create(label, 100, slots).unwrap_or_else(|e| panic!("{label}: {e}"));
    }
    let data: Vec<u8> = (0..100).collect();
    file.new_dataset::<u8>()
        .shape([100usize])
        .external(&[(a, 100, UNLIMITED)])
        .create("unlimited_at_offset")
        .unwrap()
        .write_raw(&data)
        .unwrap();
    file.close().unwrap();
    let back = H5File::open(&path)
        .unwrap()
        .dataset("unlimited_at_offset")
        .unwrap()
        .read_raw::<u8>()
        .unwrap();
    assert_eq!(back, data);
    assert_eq!(std::fs::read(a).unwrap()[100..], data[..]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_external_address_past_off_t_is_refused_as_h5d_efl_read_refuses_it() {
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_external_storage_bounds_address_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("a.raw");
    std::fs::write(&raw, [7u8; 40]).unwrap();
    let path = dir.join("address.h5");
    let offset = (1u64 << 63) - 20;
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<u8>()
            .shape([40usize])
            .external(&[(raw.to_str().unwrap(), offset, 40)])
            .create("e")
            .unwrap();
        file.close().unwrap();
    }
    let overflowed = "external file address overflowed";
    {
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("e").unwrap();
        let err = ds.read_slice::<u8>(&[20], &[1]).unwrap_err().to_string();
        assert!(err.contains(overflowed), "{err}");
        match ds.read_slice::<u8>(&[19], &[1]) {
            Ok(v) => assert_eq!(v, [0]),
            Err(e) => assert!(!e.to_string().contains(overflowed), "{e}"),
        }
    }

    let file = H5File::open_rw(&path).unwrap();
    let err = file
        .dataset_writer("e")
        .unwrap()
        .write_slice::<u8>(&[20], &[1], &[1])
        .unwrap_err()
        .to_string();
    assert!(err.contains(overflowed), "{err}");
    file.close().unwrap();
    assert_eq!(std::fs::read(&raw).unwrap(), [7u8; 40]);
    std::fs::remove_dir_all(&dir).unwrap();
}
