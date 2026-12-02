//! A variable-length write reads the references it replaces first, and
//! libhdf5 reads them from the external file like any other read
//! (`H5D__efl_read`), so a missing file refuses the write. Deleting the
//! dataset reads nothing, so no state of the file stops it.

use rust_hdf5::{DatasetAccess, H5File};
use std::path::PathBuf;

const FIXTURE: &[u8] = include_bytes!("fixtures/external_vlen.h5");

struct Case {
    dir: PathBuf,
    path: PathBuf,
}

impl Case {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_external_vlen_{label}_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("external_vlen.h5");
        std::fs::write(&path, FIXTURE).unwrap();
        Self { dir, path }
    }

    fn raw(&self) -> PathBuf {
        self.dir.join("vl.bin")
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
fn a_vlen_write_over_a_missing_external_file_is_refused() {
    let case = Case::new("missing");
    let file = H5File::open_rw(&case.path).unwrap();
    let ds = file.dataset_writer_with("e", case.access()).unwrap();
    let err = ds
        .write_vlen_strings_slice(1, &["hi"])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("unable to open external raw data file"),
        "{err}"
    );
    drop(ds);
    file.close().unwrap();
    assert!(!case.raw().exists());
}

#[test]
fn a_vlen_write_over_an_empty_external_file_reads_nil_references() {
    let case = Case::new("empty");
    std::fs::write(case.raw(), []).unwrap();
    let file = H5File::open_rw(&case.path).unwrap();
    let ds = file.dataset_writer_with("e", case.access()).unwrap();
    ds.write_vlen_strings_slice(1, &["hi"]).unwrap();
    drop(ds);
    file.close().unwrap();
    assert_eq!(std::fs::metadata(case.raw()).unwrap().len(), 32);
    let file = H5File::open(&case.path).unwrap();
    let ds = file.dataset_with("e", case.access()).unwrap();
    assert_eq!(ds.read_vlen_strings().unwrap(), ["", "hi", "", ""]);
}

#[test]
fn deleting_a_vlen_dataset_reads_no_external_file() {
    for (label, unreadable) in [("delete_missing", false), ("delete_unreadable", true)] {
        let case = Case::new(label);
        if unreadable {
            std::fs::create_dir(case.raw()).unwrap();
        }
        let file = H5File::open_rw(&case.path).unwrap();
        let ds = file.dataset_writer_with("e", case.access()).unwrap();
        file.delete_dataset("e")
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        drop(ds);
        file.close().unwrap();
        assert!(H5File::open(&case.path).unwrap().dataset("e").is_err());
    }
}
