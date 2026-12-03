//! A delete that fails changes nothing: every read freeing a dataset's storage
//! needs runs before the dataset is marked freed and its link removed.
//! `fixtures/delete_unreadable_storage.h5` (`gen_delete_unreadable_storage.py`)
//! holds an extensible-array dataset whose third data block does not read and
//! a vlen dataset and a vlen attribute whose heap collection does not read.
//! libhdf5 1.14.6 and 2.0 fail the first delete half-way and then fail the
//! close; they delete the vlen dataset and the attribute, as their delete
//! reads no heap object.

mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/delete_unreadable_storage.h5";

fn copy(label: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_delete_unreadable_{label}_{}_{n}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    path
}

fn readable_part(file: &H5File, name: &str) -> Vec<i32> {
    file.dataset(name)
        .unwrap()
        .read_slice::<i32>(&[0], &[36])
        .unwrap()
}

/// The bytes of the one global heap collection, whose signature is broken.
fn broken_collection(path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap();
    let at = bytes.windows(4).position(|w| w == b"GCOX").unwrap();
    let size = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
    bytes[at..at + size as usize].to_vec()
}

/// libhdf5's view of `name`'s readable chunks in the closed file.
fn libhdf5_readable_part(path: &Path, name: &str) -> Option<String> {
    let h5dump = common::h5_tool("h5dump")?;
    let out = std::process::Command::new("timeout")
        .arg("15")
        .arg(h5dump)
        .args(["-y", "-w", "0", "-d", name, "-s", "0", "-c", "36"])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "h5dump {name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let data = text.split("DATA {").nth(1).unwrap();
    Some(data.split('}').next().unwrap().split_whitespace().collect())
}

/// Delete `target` and see it fail, then write a dataset that would take any
/// space the failed delete freed, and read `kept` as it was, in the session,
/// after close, and with libhdf5.
fn delete_fails_and_changes_nothing(target: &str, kept: &str) {
    let path = copy(&target.replace('/', "_"));
    let expected: Vec<i32> = (0..36).collect();
    {
        let file = H5File::open_rw(&path).unwrap();
        let deleted = if target == "g" {
            file.delete_group(target)
        } else {
            file.delete_dataset(target)
        };
        assert!(deleted.is_err(), "deleting '{target}' read every block");
        assert_eq!(readable_part(&file, kept), expected);
        file.new_dataset::<i32>()
            .shape([200])
            .create("new")
            .unwrap()
            .write_raw(&[7; 200])
            .unwrap();
        assert_eq!(readable_part(&file, kept), expected);
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(readable_part(&file, kept), expected);
    assert_eq!(
        file.dataset("new").unwrap().read_raw::<i32>().unwrap(),
        [7; 200]
    );
    drop(file);
    if let Some(dumped) = libhdf5_readable_part(&path, &format!("/{kept}")) {
        let expected: String = expected.iter().map(|v| format!("{v},")).collect();
        assert_eq!(dumped, expected.trim_end_matches(','));
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_dataset_delete_that_cannot_read_its_index_changes_nothing() {
    delete_fails_and_changes_nothing("ea", "ea");
}

#[test]
fn a_dataset_delete_in_a_group_that_cannot_read_its_index_changes_nothing() {
    delete_fails_and_changes_nothing("g/ea", "g/ea");
}

#[test]
fn a_group_delete_that_cannot_read_a_dataset_index_changes_nothing() {
    delete_fails_and_changes_nothing("g", "g/ea");
}

/// The vlen dataset's heap collection does not read. libhdf5's delete reads
/// no heap object and deletes it; its objects stay, as libhdf5 leaves them.
#[test]
fn a_vlen_dataset_whose_heap_does_not_read_is_deleted() {
    let path = copy("s");
    {
        let file = H5File::open_rw(&path).unwrap();
        file.delete_dataset("s").unwrap();
        assert!(file.dataset("s").is_err());
        file.new_dataset::<i32>()
            .shape([200])
            .create("new")
            .unwrap()
            .write_raw(&[7; 200])
            .unwrap();
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert!(file.dataset("s").is_err());
    assert_eq!(readable_part(&file, "ea"), (0..36).collect::<Vec<_>>());
    assert_eq!(
        file.dataset("new").unwrap().read_raw::<i32>().unwrap(),
        [7; 200]
    );
    drop(file);
    assert_eq!(
        broken_collection(&path),
        broken_collection(Path::new(FIXTURE))
    );
    if let Some(dumped) = libhdf5_readable_part(&path, "/ea") {
        let expected: String = (0..36).map(|v| format!("{v},")).collect();
        assert_eq!(dumped, expected.trim_end_matches(','));
    }
    std::fs::remove_file(&path).unwrap();
}

/// Writing the root attribute `t` again deletes the old one first, as
/// h5py's `attrs['t'] = ...` does through `H5Adelete`, which reads no heap
/// object: the write succeeds and the old value's object stays.
#[test]
fn a_vlen_attribute_whose_heap_does_not_read_is_written_again() {
    let path = copy("t");
    {
        let file = H5File::open_rw(&path).unwrap();
        file.set_attr_string("t", "new").unwrap();
        assert_eq!(file.attr_string("t").unwrap(), "new");
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(file.attr_string("t").unwrap(), "new");
    drop(file);
    assert_eq!(
        broken_collection(&path),
        broken_collection(Path::new(FIXTURE))
    );
    if let Some(h5dump) = common::h5_tool("h5dump") {
        let out = std::process::Command::new("timeout")
            .arg("15")
            .arg(h5dump)
            .args(["-a", "/t"])
            .arg(&path)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text.contains("\"new\""), "{text}");
    }
    std::fs::remove_file(&path).unwrap();
}
