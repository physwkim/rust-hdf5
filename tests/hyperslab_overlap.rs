//! libhdf5 refuses a regular hyperslab whose blocks overlap — more than one
//! block, each wider than the stride — wherever one is built: from a caller's
//! arguments and from a selection a file stores, both through
//! `H5S_select_hyperslab` (H5Shyper.c:10036-10038 at eeba6ab8). A stride
//! equal to the block, or a single block, is no overlap. The crate refuses
//! the caller's as a bad request and the file's
//! (`fixtures/gen_hyperslab_overlap.py`) as invalid data.

use rust_hdf5::{H5File, Hdf5Error, Hyperslab, RegularHyperslab, Selection};

const FIXTURE: &str = "tests/fixtures/hyperslab_overlap.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const OVERLAP: &str = "hyperslab blocks overlap";

/// `(stride, count, block)` over a start of 0: an overlap, then a stride
/// equal to the block, then one block wider than its stride.
const CASES: [(u64, u64, u64); 3] = [(1, 2, 2), (2, 2, 2), (1, 1, 2)];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn regular(stride: u64, count: u64, block: u64) -> Selection {
    Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0],
            stride: vec![stride],
            count: vec![count],
            block: vec![block],
        }),
    }
}

/// What a libhdf5 reads of "t" for each case, then of the stored region.
const LIBHDF5: &str = r#"
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    d = f["t"]
    for stride, count, block in [(1, 2, 2), (2, 2, 2), (1, 1, 2)]:
        s = d.id.get_space()
        try:
            s.select_hyperslab((0,), (count,), stride=(stride,), block=(block,))
            out = np.zeros(count * block, "<i4")
            d.id.read(h5py.h5s.create_simple(out.shape), s, out)
            print(out.tolist())
        except Exception as e:
            print(e)
    try:
        print(d[f["r"][0]].tolist())
    except Exception as e:
        print(e)
"#;

fn ours(stride: u64, count: u64, block: u64) -> String {
    let d = H5File::open(FIXTURE).unwrap().dataset("t").unwrap();
    match d.read_hyperslab::<i32>(&[0], &[stride], &[count], &[block]) {
        Ok(v) => format!("{v:?}"),
        Err(Hdf5Error::InvalidState(e)) => e,
        Err(e) => panic!("({stride}, {count}, {block}) is no bad request: {e:?}"),
    }
}

#[test]
fn a_hyperslab_read_refuses_overlapping_blocks_as_libhdf5_does() {
    let got: Vec<String> = CASES.iter().map(|&(s, c, b)| ours(s, c, b)).collect();
    assert!(got[0].contains(OVERLAP), "{}", got[0]);
    assert_eq!(got[1..], ["[0, 1, 2, 3]", "[0, 1]"]);
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args(["-I", "-c", LIBHDF5, FIXTURE])
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let seen = String::from_utf8(out.stdout).unwrap();
        let seen: Vec<&str> = seen.lines().collect();
        assert!(seen[0].contains(OVERLAP), "{py}: {}", seen[0]);
        assert_eq!(seen[1..3], got[1..], "{py}");
        assert!(seen[3].contains(OVERLAP), "{py}: {}", seen[3]);
    }
}

#[test]
fn a_stored_overlapping_region_is_invalid_data() {
    let file = H5File::open(FIXTURE).unwrap();
    match file.dataset("r").unwrap().read_references() {
        Err(Hdf5Error::Format(e)) => assert!(e.to_string().contains(OVERLAP), "{e}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_caller_selection_with_overlapping_blocks_is_refused() {
    let path = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_hyperslab_overlap_{}.h5",
        std::process::id()
    )));
    let file = H5File::create(&path.0).unwrap();
    file.new_dataset::<i32>().shape([8]).create("t").unwrap();
    let regions = file
        .new_dataset::<u64>()
        .region_references()
        .shape([1])
        .create("r")
        .unwrap();
    let revised = file
        .new_dataset::<u64>()
        .std_object_references()
        .shape([1])
        .create("rv")
        .unwrap();
    let refused = |r: rust_hdf5::Result<()>, what: &str| match r {
        Err(Hdf5Error::InvalidState(e)) => assert!(e.contains(OVERLAP), "{what}: {e}"),
        other => panic!("{what}: {other:?}"),
    };
    refused(
        regions.write_region_references(&[("/t", regular(1, 2, 2))]),
        "region reference",
    );
    refused(
        revised.write_std_region_references(&[("/t", regular(1, 2, 2))]),
        "revised region reference",
    );
    for (virtual_sel, source_sel) in [
        (regular(1, 2, 2), regular(2, 2, 2)),
        (regular(2, 2, 2), regular(1, 2, 2)),
    ] {
        refused(
            file.new_dataset::<i32>()
                .shape([4])
                .virtual_mapping(virtual_sel, "src.h5", "/s", [4u64], source_sel)
                .create("v")
                .map(|_| ()),
            "virtual mapping",
        );
    }
    regions
        .write_region_references(&[("/t", regular(2, 2, 2))])
        .unwrap();
    file.close().unwrap();
}
