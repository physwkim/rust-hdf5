//! A chunked dataset the crate adds to a file libhdf5 made at the earliest
//! format (a version-0 superblock) takes the index and layout version
//! libhdf5 gives it there: the version-1 B-tree at layout version 3, for an
//! appendable string dataset as for any other (`H5D__chunk_construct`,
//! H5Dchunk.c:936 at eeba6ab8). It stores the layout and dataspace messages
//! of `fixtures/gen_reopened_chunk_index.py`'s, and libhdf5 1.14.6 and 2.0
//! read it as they read that file.

#![cfg(feature = "deflate")]

use rust_hdf5::{FilterPipeline, H5File};

const BASE: &str = "tests/fixtures/reopened_chunk_index_base.h5";
const FIXTURE: &str = "tests/fixtures/reopened_chunk_index.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const NAMES: [&str; 5] = ["q", "qz", "c1", "c2", "cf"];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Each dataset's layout message with its index address zeroed, its
/// dataspace message, and what libhdf5 reads of it.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages

buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        m = dict(messages(buf, f.id.links.get_info(name.encode()).u))
        layout = bytearray(m[0x08])
        assert layout[0] == 3 and layout[1] == 2, layout.hex()
        layout[3:11] = bytes(8)
        print(name, layout.hex(), m[0x01].hex(), f[name][()].tolist())
"#;

fn describe(py: &str, path: &str) -> String {
    let out = std::process::Command::new(py)
        .args(["-I", "-c", DESCRIBE, path])
        .args(NAMES)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py} {path}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn chunked_datasets_added_to_an_earliest_file_take_the_v1_btree() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_reopened_chunk_index_{}.h5",
        std::process::id()
    )));
    std::fs::copy(BASE, &ours.0).unwrap();
    let file = H5File::open_rw(&ours.0).unwrap();
    for (name, pipeline) in [("q", None), ("qz", Some(FilterPipeline::deflate(6)))] {
        file.create_appendable_vlen_dataset(name, 4, pipeline)
            .unwrap();
        file.append_vlen_strings(name, &["x", "yy"]).unwrap();
    }
    file.new_dataset::<i32>()
        .shape([4])
        .chunk(&[2])
        .max_shape(&[None])
        .create("c1")
        .unwrap()
        .write_raw(&[0, 1, 2, 3])
        .unwrap();
    file.new_dataset::<i32>()
        .shape([2, 2])
        .chunk(&[1, 2])
        .max_shape(&[None, None])
        .create("c2")
        .unwrap()
        .write_raw(&[0, 1, 2, 3])
        .unwrap();
    file.new_dataset::<i32>()
        .shape([4])
        .chunk(&[2])
        .create("cf")
        .unwrap()
        .write_raw(&[0, 1, 2, 3])
        .unwrap();
    file.close().unwrap();

    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        assert_eq!(
            describe(py, ours.0.to_str().unwrap()),
            describe(py, FIXTURE),
            "{py}"
        );
    }
}
