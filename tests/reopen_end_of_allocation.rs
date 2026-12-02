//! A file opened for appending is read and allocated as libhdf5 holds it:
//! up to the end of allocation its superblock records (`H5F__super_read`,
//! H5Fsuper.c:635 at eeba6ab8), not the file's last byte. Bytes past that
//! end are dropped by the close, contiguous storage reaching past it is
//! refused (`H5D__contig_check`, H5Dcontig.c:402-410), and so is a file
//! whose recorded end lies before its superblock. Fixtures from
//! `fixtures/gen_reopen_end_of_allocation.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const TAIL: u64 = 4096;

fn tmp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_reopen_eoa_{label}_{}.h5",
        std::process::id()
    ))
}

fn copied(fixture: &str, label: &str) -> PathBuf {
    let path = tmp(label);
    std::fs::copy(format!("tests/fixtures/{fixture}"), &path).unwrap();
    path
}

fn stored_eoa(path: &Path) -> u64 {
    let b = std::fs::read(path).unwrap();
    let at = if b[8] == 0 { 40 } else { 28 };
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// The length and recorded end of `path` after an append session that
/// writes `e` when `write` is set.
fn appended(path: &Path, write: bool) -> (u64, u64) {
    let file = H5File::open_rw(path).unwrap();
    if write {
        file.set_track_times(false).unwrap();
        file.new_dataset::<i64>()
            .shape([50])
            .create("e")
            .unwrap()
            .write_raw(&(0..50).collect::<Vec<i64>>())
            .unwrap();
    }
    file.close().unwrap();
    let file = H5File::open(path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        (0..100).collect::<Vec<i32>>()
    );
    if write {
        assert_eq!(
            file.dataset("e").unwrap().read_raw::<i64>().unwrap(),
            (0..50).collect::<Vec<i64>>()
        );
    }
    (std::fs::metadata(path).unwrap().len(), stored_eoa(path))
}

#[test]
fn bytes_past_the_end_of_allocation_change_nothing_an_append_writes() {
    for v in [0, 2, 3] {
        for write in [false, true] {
            let label = format!("v{v}_{write}");
            let tailed = copied(&format!("eoa_tail_v{v}.h5"), &format!("{label}_tailed"));
            let plain = copied(&format!("eoa_tail_v{v}.h5"), &format!("{label}_plain"));
            let eoa = stored_eoa(&plain);
            assert_eq!(std::fs::metadata(&plain).unwrap().len(), eoa + TAIL);
            std::fs::OpenOptions::new()
                .write(true)
                .open(&plain)
                .unwrap()
                .set_len(eoa)
                .unwrap();

            let (len, end) = appended(&tailed, write);
            assert_eq!(len, end, "{label}: the close ends the file at its EOA");
            assert_eq!((len, end), appended(&plain, write), "{label}");
            if v >= 2 && !write {
                assert_eq!(len, eoa, "{label}: libhdf5 leaves the EOA where it was");
            }
            std::fs::remove_file(&tailed).unwrap();
            std::fs::remove_file(&plain).unwrap();
        }
    }
}

#[test]
fn an_append_refuses_contiguous_storage_past_the_end_of_allocation() {
    let path = copied("eoa_contig_cut.h5", "contig_cut");
    let file = H5File::open_rw(&path).unwrap();
    let err = file
        .dataset("c")
        .and_then(|d| d.read_raw::<i32>())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("invalid dataset size, likely file corruption"),
        "{err}"
    );
    file.close().unwrap();
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn an_append_refuses_an_end_of_allocation_before_the_superblock() {
    let path = copied("eoa_before_base.h5", "before_base");
    let before = std::fs::read(&path).unwrap();
    let err = H5File::open_rw(&path).err().unwrap().to_string();
    assert!(
        err.contains("addr = 608") && err.contains("eoa = 100"),
        "{err}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
    std::fs::remove_file(&path).unwrap();
}
