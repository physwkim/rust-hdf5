//! A region reference takes any selection a dataspace can hold, whatever its
//! target's extent — one past the end, of another rank, unlimited — as
//! `H5Rcreate` does, and libhdf5 fails only where it dereferences or reads
//! through it. Each selection, and a virtual dataset's mappings, is encoded
//! at the version and width libhdf5 picks for the file's low bound; a
//! `H5R_DATASET_REGION2` blob keeps the size `H5Rcreate_region` gives it
//! under the default bound. The files the crate writes hold the bytes
//! `fixtures/gen_region_selection_bounds.py`'s hold, and libhdf5 1.14.6 and
//! 2.0 dereference them alike.

use rust_hdf5::{
    H5File, Hyperslab, LibverBound, PointSelection, Reference, RegularHyperslab, Selection,
};

const UNLIMITED: u64 = u64::MAX;

const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn regular(start: &[u64], stride: &[u64], count: &[u64], block: &[u64]) -> Selection {
    Selection::Hyperslab {
        rank: start.len(),
        form: Hyperslab::Regular(RegularHyperslab {
            start: start.to_vec(),
            stride: stride.to_vec(),
            count: count.to_vec(),
            block: block.to_vec(),
        }),
    }
}

fn points(points: &[u64]) -> Selection {
    Selection::Points(PointSelection {
        rank: 1,
        points: points.iter().map(|&p| vec![p]).collect(),
    })
}

/// The generator's `CASES`, in order.
fn cases() -> Vec<Selection> {
    vec![
        regular(&[6], &[1], &[1], &[4]),
        regular(&[0], &[1], &[1 << 40], &[1]),
        regular(&[1, 1], &[2, 1], &[2, 1], &[1, 3]),
        regular(&[1], &[3], &[UNLIMITED], &[2]),
        regular(&[0], &[2], &[4], &[1]),
        points(&[9, 2]),
        points(&[1 << 33]),
        regular(&[0], &[1], &[0], &[1]),
    ]
}

/// Per element: the selection's bytes as stored (an `H5R_DATASET_REGION2`
/// blob's token-size byte and encoded region, then its stored size), and what
/// libhdf5 makes of dereferencing and reading through it; then the virtual
/// dataset's mapping block. Reading through the rank-2 `H5R_DATASET_REGION2`
/// selection gives elements libhdf5 does not define, so only its success is
/// kept.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
from region_refs import blobs, dereference, vds_block
path = sys.argv[1]
for ds in ["r1", "r2"]:
    for i, (blob, (stage, seen)) in enumerate(zip(blobs(path, ds), dereference(path, "t", ds))):
        b = bytes.fromhex(blob)
        if ds == "r1":
            body = b[8:].hex()
        else:
            size = int.from_bytes(b[9:13], "little")
            body = (b[:1] + b[9:17 + size]).hex() + f" of {len(b)}"
        if ds == "r2" and i == 2 and isinstance(seen, list):
            seen = "read"
        print(ds, i, body, stage, seen)
print("v", vds_block(path, "v"))
"#;

fn describe(py: &str, path: &str) -> String {
    let out = std::process::Command::new(py)
        .args(["-I", "-c", DESCRIBE, path])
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
fn region_selections_are_stored_as_libhdf5_stores_them() {
    for (bound, libver) in [
        ("earliest", LibverBound::Earliest),
        ("v110", LibverBound::V110),
        ("v112", LibverBound::V112),
    ] {
        let ours = Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_region_selection_bounds_{bound}_{}.h5",
            std::process::id()
        )));
        let file = H5File::options().libver(libver).create(&ours.0).unwrap();
        file.new_dataset::<i32>()
            .shape([8])
            .create("t")
            .unwrap()
            .write_raw(&(0..8).collect::<Vec<i32>>())
            .unwrap();
        let targets: Vec<(&str, Selection)> = cases().into_iter().map(|s| ("/t", s)).collect();
        file.new_dataset::<u64>()
            .region_references()
            .shape([targets.len() as u64])
            .create("r1")
            .unwrap()
            .write_region_references(&targets)
            .unwrap_or_else(|e| panic!("{bound} r1: {e}"));
        file.new_dataset::<u64>()
            .std_region_references()
            .shape([targets.len() as u64])
            .create("r2")
            .unwrap()
            .write_std_region_references(&targets)
            .unwrap_or_else(|e| panic!("{bound} r2: {e}"));
        file.new_dataset::<i32>()
            .shape([8])
            .virtual_mapping(
                regular(&[0], &[2], &[4], &[1]),
                "src.h5",
                "/s",
                [4u64],
                Selection::All,
            )
            .create("v")
            .unwrap();
        file.close().unwrap();

        let back = H5File::open(&ours.0).unwrap();
        for name in ["r1", "r2"] {
            let refs = back.dataset(name).unwrap().read_references().unwrap();
            assert_eq!(refs.len(), 8, "{bound} {name}");
            assert!(
                refs.iter().all(|r| matches!(r, Reference::Region { .. })),
                "{bound} {name}: {refs:?}"
            );
            assert_eq!(refs[7].selection(), Some(&Selection::None), "{bound}");
        }
        drop(back);

        let fixture = format!("tests/fixtures/region_selection_bounds_{bound}.h5");
        for py in PYTHONS {
            if !std::path::Path::new(py).exists() {
                eprintln!("skipping {py}: not present");
                continue;
            }
            assert_eq!(
                describe(py, ours.0.to_str().unwrap()),
                describe(py, &fixture),
                "{py} {bound}"
            );
        }
    }
}
