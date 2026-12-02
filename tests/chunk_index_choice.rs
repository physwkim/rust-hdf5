//! A new chunked dataset takes the chunk index and layout version libhdf5
//! gives it (`H5D__chunk_construct`, H5Dchunk.c:936-1046 at eeba6ab8;
//! `H5D__layout_set_latest_indexing`, H5Dlayout.c:316 at hdf5_1.14.6),
//! whichever creator made it: compressed strings of a fixed shape take a
//! fixed array or a single chunk, never the extensible array libhdf5 refuses
//! without an unlimited dimension, and a version-1 B-tree below the v1.10
//! bound. Each file the crate writes stores the layout and dataspace
//! messages of `fixtures/gen_chunk_index_choice.py`'s, and libhdf5 1.14.6 and
//! 2.0 read it as they read that file.

#![cfg(feature = "deflate")]

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::{FileLocking, FilterPipeline, H5File, LibverBound};

const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const STRINGS: [&str; 5] = ["a", "bb", "c", "dd", "e"];
const NAMES: [&str; 5] = ["five", "one", "empty", "app", "app_z"];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_chunk_index_choice_{tag}_{}.h5",
            std::process::id()
        )))
    }

    fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Each dataset's layout message with its addresses (and a filtered single
/// chunk's stored size, which is the codec's) zeroed, then its dataspace
/// message; a dataset the running libhdf5 cannot open is still described.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages

def shape(b):
    b = bytearray(b)
    if b[0] == 3:
        b[3:11] = bytes(8)
        return b.hex()
    p = 5 + b[3] * b[4]
    if b[p] == 1 and b[2] & 2:
        b[p + 1:p + 9] = bytes(8)
    b[-8:] = bytes(8)
    return b.hex()

buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        m = dict(messages(buf, f.id.links.get_info(name.encode()).u))
        print(name, shape(m[0x08]), m[0x01].hex())
"#;

/// What libhdf5 reads of each dataset, or the error it gives.
const READ: &str = r#"
import sys, h5py
for name in sys.argv[2:]:
    try:
        with h5py.File(sys.argv[1], "r") as f:
            print(name, f[name][()].tolist())
    except Exception as e:
        print(name, type(e).__name__, e)
"#;

fn python(py: &str, script: &str, path: &str, names: &[&str]) -> String {
    let out = std::process::Command::new(py)
        .args(["-I", "-c", script, path])
        .args(names)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py} {path}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// `ours` stores what `fixture` stores and every present libhdf5 reads the
/// two alike.
fn assert_twins(ours: &str, fixture: &str, names: &[&str]) {
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        assert_eq!(
            python(py, DESCRIBE, ours, names),
            python(py, DESCRIBE, fixture, names),
            "{py} on {fixture}"
        );
        assert_eq!(
            python(py, READ, ours, names).replace(ours, fixture),
            python(py, READ, fixture, names),
            "{py} on {fixture}"
        );
    }
}

#[test]
fn compressed_strings_take_the_index_libhdf5_gives_them() {
    for (bound, libver) in [
        ("v110", None),
        ("earliest", Some(LibverBound::Earliest)),
        ("v108", Some(LibverBound::V18)),
        ("v200", Some(LibverBound::V200)),
    ] {
        let ours = Scratch::new(bound);
        let file = match libver {
            None => H5File::create(&ours.0),
            Some(l) => H5File::options().libver(l).create(&ours.0),
        }
        .unwrap();
        for (name, n) in [("five", 5), ("one", 2), ("empty", 0)] {
            file.write_vlen_strings_compressed(name, &STRINGS[..n], 2, FilterPipeline::deflate(6))
                .unwrap_or_else(|e| panic!("{bound} {name}: {e}"));
        }
        for (name, pipeline) in [("app", None), ("app_z", Some(FilterPipeline::deflate(6)))] {
            file.create_appendable_vlen_dataset(name, 2, pipeline)
                .unwrap();
            file.append_vlen_strings(name, &STRINGS[..3]).unwrap();
            file.append_vlen_strings(name, &STRINGS[3..]).unwrap();
        }
        file.close().unwrap();

        let back = H5File::open(&ours.0).unwrap();
        for (name, n) in [
            ("five", 5),
            ("one", 2),
            ("empty", 0),
            ("app", 5),
            ("app_z", 5),
        ] {
            let read = back.dataset(name).unwrap().read_vlen_strings().unwrap();
            assert_eq!(read, &STRINGS[..n], "{bound} {name}");
        }
        assert_twins(
            ours.path(),
            &format!("tests/fixtures/chunk_index_choice_{bound}.h5"),
            &NAMES,
        );
    }
}

#[test]
fn an_swmr_grid_of_one_chunk_takes_the_single_chunk_index() {
    let ours = Scratch::new("grid");
    let mut w = SwmrFileWriter::create_with_locking(&ours.0, FileLocking::Disabled).unwrap();
    let grid: Vec<u8> = (0..6i32).flat_map(|x| x.to_le_bytes()).collect();
    let ds = w
        .create_grid_dataset::<i32>("grid", &[2, 3], &[2, 3])
        .unwrap();
    w.write_chunk_at(ds, &[0, 0], &grid).unwrap();
    let ds = w
        .create_grid_dataset_compressed::<i32>(
            "grid_z",
            &[2, 3],
            &[2, 3],
            FilterPipeline::deflate(6),
        )
        .unwrap();
    w.write_chunk_at(ds, &[0, 0], &grid).unwrap();
    w.close().unwrap();

    let back = H5File::open(&ours.0).unwrap();
    for name in ["grid", "grid_z"] {
        let read = back.dataset(name).unwrap().read_raw::<i32>().unwrap();
        assert_eq!(read, [0, 1, 2, 3, 4, 5], "{name}");
    }
    assert_twins(
        ours.path(),
        "tests/fixtures/chunk_index_choice_v110.h5",
        &["grid", "grid_z"],
    );
}
