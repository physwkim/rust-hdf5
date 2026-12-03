//! libhdf5 1.14.6 and 2.0 set aside the optional filters of a dataset of a
//! variable-length type (`H5Z_ignore_filters`), and then skip `H5Z_set_local`
//! (H5Dint.c:1218-1225 at hdf5_1.14.6), so a chunked one stores shuffle with
//! no element size. Shuffle refuses that (H5Zshuffle.c:126-127 at eeba6ab8)
//! and, being optional, is skipped on every chunk with its mask bit set. The
//! datasets of `fixtures/gen_set_aside_shuffle.py` are read by the crate and
//! made again by the builder, and compared as both libhdf5 versions read them
//! and as their pipelines are stored.

#![cfg(feature = "deflate")]

use rust_hdf5::format::messages::datatype::DatatypeMessage;
use rust_hdf5::{H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/set_aside_shuffle.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const NAMES: [&str; 4] = ["vstr", "vstr_deflate", "vbytes", "i4"];
const STRINGS: [&str; 4] = ["a", "bb", "ccc", "dddd"];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Per dataset: its stored filter pipeline message, as hex, then each
/// chunk's filter mask and what libhdf5 reads.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        d = f[name]
        pline = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x0B]
        masks = [d.id.get_chunk_info(i).filter_mask for i in range(d.id.get_num_chunks())]
        print(name, pline.hex(), masks, [x.tolist() if hasattr(x, "tolist") else x for x in d[()]])
"#;

fn describe(py: &str, path: &str) -> String {
    let out = std::process::Command::new(py)
        .args(["-I", "-c", DESCRIBE, path])
        .args(NAMES)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py} on {path}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn the_crate_reads_chunks_whose_shuffle_was_skipped() {
    let file = H5File::open(FIXTURE).unwrap();
    for name in ["vstr", "vstr_deflate"] {
        let got = file.dataset(name).unwrap().read_vlen_strings().unwrap();
        assert_eq!(got, STRINGS, "{name}");
    }
    let got = file.dataset("i4").unwrap().read_raw::<i32>().unwrap();
    assert_eq!(got, [1, 2, 3, 4]);
}

#[test]
fn a_set_aside_shuffle_is_stored_as_libhdf5_stores_it() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_set_aside_shuffle_{}.h5",
        std::process::id()
    )));
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&ours.0)
        .unwrap();
    for name in NAMES {
        let b = file.new_dataset::<i32>().shape([4]).chunk(&[2]).shuffle();
        let b = match name {
            "vstr" => b.datatype(DatatypeMessage::vlen_string_utf8()),
            "vstr_deflate" => b.datatype(DatatypeMessage::vlen_string_utf8()).deflate(6),
            "vbytes" => b.datatype(DatatypeMessage::vlen_bytes()),
            _ => b,
        };
        let d = b.create(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        match name {
            "vstr" | "vstr_deflate" => d.write_vlen_strings_slice(0, &STRINGS).unwrap(),
            "i4" => d.write_raw(&[1, 2, 3, 4]).unwrap(),
            _ => {}
        }
    }
    file.close().unwrap();

    let file = H5File::open(&ours.0).unwrap();
    for name in ["vstr", "vstr_deflate"] {
        let got = file.dataset(name).unwrap().read_vlen_strings().unwrap();
        assert_eq!(got, STRINGS, "{name}");
    }
    drop(file);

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
