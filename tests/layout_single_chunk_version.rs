//! A single-chunk layout is written at the version its dataset was created
//! with: libhdf5 2.0 at libver latest prefers version 5 for a filtered index
//! (`H5D__chunk_construct`, H5Dchunk.c:1008) and keeps an unfiltered one at
//! version 4. Twin from `fixtures/gen_layout_single_chunk_version.py`; the
//! layout messages are read by `fixtures/layout_messages.py`.

#![cfg(feature = "deflate")]

pub mod common;

use rust_hdf5::{H5File, LibverBound};

const TWIN: &str = "tests/fixtures/layout_single_chunk_v200.h5";
const LAYOUTS: &str = "tests/fixtures/layout_messages.py";
const NAMES: [&str; 2] = ["single", "single_n"];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "rust_hdf5_single_chunk_version_{label}_{}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn create(path: &std::path::Path, data: Option<&[i32]>) {
    let file = H5File::create(path).unwrap();
    file.set_libver_bound(LibverBound::V200).unwrap();
    let filtered = file
        .new_dataset::<i32>()
        .shape([4, 3])
        .chunk(&[4, 3])
        .deflate(6)
        .create("single")
        .unwrap();
    let plain = file
        .new_dataset::<i32>()
        .shape([4, 3])
        .chunk(&[4, 3])
        .create("single_n")
        .unwrap();
    if let Some(data) = data {
        filtered.write_raw(data).unwrap();
        plain.write_raw(data).unwrap();
    }
    file.close().unwrap();
}

fn python(py: &std::path::Path, args: &[&str]) -> String {
    common::run_python(py, |c| c.args(args))
}

/// The first test interpreter on libhdf5 2.0: the only libhdf5 that reads a
/// version-5 layout.
fn h5py_2_0() -> Option<std::path::PathBuf> {
    let found = common::pythons("the libhdf5 2.0 read-back")
        .into_iter()
        .find(|py| common::libhdf5_version(py).starts_with("2."));
    if found.is_none() {
        eprintln!("skipping: no libhdf5 2.0 python present");
    }
    found
}

#[test]
fn a_single_chunk_layout_is_written_at_its_created_version() {
    let Some(py) = common::pythons("the single-chunk layout comparison")
        .into_iter()
        .next()
    else {
        return;
    };
    let copy = Scratch::new("layout");
    create(&copy.0, None);
    let mut ours = vec![LAYOUTS, copy.0.to_str().unwrap()];
    ours.extend(NAMES);
    let mut twin = vec![LAYOUTS, TWIN];
    twin.extend(NAMES);
    assert_eq!(python(&py, &ours), python(&py, &twin));
}

#[test]
fn libhdf5_2_0_reads_the_written_single_chunks() {
    let Some(h5py_2_0) = h5py_2_0() else {
        return;
    };
    let copy = Scratch::new("read");
    let data: Vec<i32> = (0..12).collect();
    create(&copy.0, Some(&data));
    let check = r#"
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    for name in ("single", "single_n"):
        assert f[name][...].ravel().tolist() == list(range(12)), name
"#;
    python(&h5py_2_0, &["-c", check, copy.0.to_str().unwrap()]);
}
