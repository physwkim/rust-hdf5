//! An external file list name is the local heap's bytes, UTF-8 or not:
//! `H5O__efl_decode` copies them as they are (H5Oefl.c:155-159 at
//! eeba6ab8) and `H5D__efl_read` opens the file by them, so libhdf5 1.14.6
//! and 2.0 both read `external_name_bytes.h5`, whose one name is
//! `b"ext_\xff.raw"`. Only a caller that asks for the name as a `String`
//! is refused.

// APFS and HFS+ refuse a file name that is not UTF-8 (EILSEQ).
#![cfg(all(unix, not(target_vendor = "apple")))]

use rust_hdf5::{DatasetAccess, H5File};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;

const FIXTURE: &[u8] = include_bytes!("fixtures/external_name_bytes.h5");
const NAME: &[u8] = b"ext_\xff.raw";

struct Case {
    dir: PathBuf,
    path: PathBuf,
}

impl Case {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_external_name_bytes_{label}_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("external_name_bytes.h5");
        std::fs::write(&path, FIXTURE).unwrap();
        std::fs::write(dir.join(std::ffi::OsStr::from_bytes(NAME)), [1u8, 2, 3, 4]).unwrap();
        Self { dir, path }
    }

    fn raw(&self) -> Vec<u8> {
        std::fs::read(self.dir.join(std::ffi::OsStr::from_bytes(NAME))).unwrap()
    }

    fn access(&self) -> DatasetAccess {
        DatasetAccess::new().efile_prefix(self.dir.display().to_string())
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn a_name_that_is_not_utf8_is_read_by_its_bytes() {
    let case = Case::new("read");
    let file = H5File::open(&case.path).unwrap();
    let ds = file.dataset_with("e", case.access()).unwrap();
    assert_eq!(ds.read_raw::<u8>().unwrap(), [1, 2, 3, 4]);
    let err = ds.external_files().unwrap_err().to_string();
    assert!(
        err.contains(r"ext_\xff.raw") && err.contains("UTF-8"),
        "{err}"
    );
}

#[test]
fn a_name_that_is_not_utf8_is_written_by_its_bytes() {
    let case = Case::new("write");
    let file = H5File::open_rw(&case.path).unwrap();
    let ds = file.dataset_writer_with("e", case.access()).unwrap();
    ds.write_raw(&[5u8, 6, 7, 8]).unwrap();
    drop(ds);
    file.close().unwrap();
    assert_eq!(case.raw(), [5, 6, 7, 8]);

    let file = H5File::open(&case.path).unwrap();
    let ds = file.dataset_with("e", case.access()).unwrap();
    assert_eq!(ds.read_raw::<u8>().unwrap(), [5, 6, 7, 8]);
}
