//! A contiguous dataset whose extent overflows, or whose storage wraps the
//! address space or ends past the file's end of allocation, is refused as it
//! opens, as `H5D__contig_check` (H5Dcontig.c:369-416) refuses it.

use rust_hdf5::H5File;
use std::path::PathBuf;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/filespace_1_6.h5"
);

const DIM: usize = 0x418;
const ADDRESS: usize = 0x430;

fn patched(label: &str, at: usize, value: u64) -> PathBuf {
    let mut bytes = std::fs::read(FIXTURE).unwrap();
    assert_eq!(&bytes[0x28..0x30], &2448u64.to_le_bytes());
    assert_eq!(&bytes[DIM..DIM + 8], &100u64.to_le_bytes());
    assert_eq!(&bytes[ADDRESS..ADDRESS + 8], &0x800u64.to_le_bytes());
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_contiguous_storage_bounds_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::write(&path, &bytes).unwrap();
    path
}

fn read(path: &PathBuf) -> Result<Vec<i32>, String> {
    H5File::open(path)
        .and_then(|f| f.dataset("dset")?.read_raw::<i32>())
        .map_err(|e| e.to_string())
}

#[test]
fn contiguous_storage_is_refused_where_h5d_contig_check_refuses_it() {
    for (label, at, value, want) in [
        (
            "addr_past",
            ADDRESS,
            0x801,
            "invalid dataset size, likely file corruption",
        ),
        (
            "dim_past",
            DIM,
            101,
            "invalid dataset size, likely file corruption",
        ),
        (
            "wrap",
            ADDRESS,
            u64::MAX - 0xff,
            "invalid dataset size, likely file corruption",
        ),
        (
            "empty",
            DIM,
            0,
            "invalid dataset size, likely file corruption",
        ),
        (
            "overflow",
            DIM,
            1 << 62,
            "size of dataset's storage overflowed",
        ),
    ] {
        let path = patched(label, at, value);
        let err = read(&path).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(err.contains(want), "{label}: {err}");
    }
    let path = patched("fits_short", DIM, 99);
    let short = read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(short, (0..99).collect::<Vec<i32>>());
}

#[test]
fn a_read_write_open_keeps_refused_storage_untouched() {
    for (label, at, value, refused_after) in [
        ("rw_past", ADDRESS, 0x801, false),
        ("rw_wrap", ADDRESS, u64::MAX - 0xff, true),
    ] {
        let path = patched(label, at, value);
        let before = std::fs::read(&path).unwrap();
        let file = H5File::open_rw(&path).unwrap();
        let err = file.dataset_writer("dset").err().unwrap().to_string();
        assert!(
            err.contains("kept exactly as it found it")
                && err.contains("invalid dataset size, likely file corruption"),
            "{label}: {err}"
        );
        file.close().unwrap();
        let after = std::fs::read(&path).unwrap();
        let reread = read(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(&after[0x3d0..0x4e0], &before[0x3d0..0x4e0], "{label}");
        if refused_after {
            let err = reread.unwrap_err();
            assert!(
                err.contains("invalid dataset size, likely file corruption"),
                "{err}"
            );
        }
    }
}
