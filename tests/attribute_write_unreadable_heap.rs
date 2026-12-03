//! The root attribute `t` of `fixtures/delete_unreadable_storage.h5`
//! (`gen_delete_unreadable_storage.py`) is a vlen string whose global heap
//! collection does not read. Writing a value into it in place frees its old
//! object first, which reads the heap: libhdf5 1.14.6 and 2.0 fail there,
//! in `H5T_convert` (H5Aint.c:904-906 at eeba6ab8), before `H5O__attr_write`
//! (:930) changes the stored value. Replacing it, as h5py's `attrs['t'] = 5`
//! deletes and creates it, reads no heap and succeeds in both.

mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/delete_unreadable_storage.h5";

fn copy(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_attribute_write_unreadable_heap_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    path
}

/// The bytes of the one global heap collection, whose signature is broken.
fn broken_collection(path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap();
    let at = bytes.windows(4).position(|w| w == b"GCOX").unwrap();
    let size = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
    bytes[at..at + size as usize].to_vec()
}

/// `h5dump -a /t` of the closed file: its output, or its error.
fn libhdf5_t(path: &Path) -> Option<Result<String, String>> {
    let h5dump = common::h5_tool("h5dump")?;
    let out = std::process::Command::new("timeout")
        .arg("15")
        .arg(h5dump)
        .args(["-a", "/t"])
        .arg(path)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    Some(if out.status.success() {
        Ok(text)
    } else {
        Err(format!("{text}{}", String::from_utf8_lossy(&out.stderr)))
    })
}

#[test]
fn an_in_place_write_that_cannot_free_the_old_value_changes_nothing() {
    let path = copy("in_place");
    let stored = H5File::open(&path).unwrap().attr("t").unwrap().read_raw();
    let stored = stored.unwrap();
    {
        let file = H5File::open_rw(&path).unwrap();
        let t = file.attr("t").unwrap();
        assert!(t.write_string_array(&["new"]).is_err());
        assert_eq!(file.attr("t").unwrap().read_raw().unwrap(), stored);
        assert!(file.attr_string("t").is_err());
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(file.attr("t").unwrap().read_raw().unwrap(), stored);
    drop(file);
    assert_eq!(
        broken_collection(&path),
        broken_collection(Path::new(FIXTURE))
    );
    // The old reference stays, so libhdf5 cannot print it, as in the
    // fixture.
    if let Some(dumped) = libhdf5_t(&path) {
        let why = dumped.unwrap_err();
        assert!(why.contains("unable to print data"), "{why}");
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_replace_over_a_value_that_cannot_be_freed_takes_the_new_value() {
    let path = copy("replace");
    {
        let file = H5File::open_rw(&path).unwrap();
        file.set_attr_numeric("t", &5i32).unwrap();
        assert_eq!(file.attr("t").unwrap().read_numeric::<i32>().unwrap(), 5);
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(file.attr("t").unwrap().read_numeric::<i32>().unwrap(), 5);
    drop(file);
    assert_eq!(
        broken_collection(&path),
        broken_collection(Path::new(FIXTURE))
    );
    if let Some(dumped) = libhdf5_t(&path) {
        let text = dumped.unwrap();
        assert!(text.contains("(0): 5"), "{text}");
    }
    std::fs::remove_file(&path).unwrap();
}
