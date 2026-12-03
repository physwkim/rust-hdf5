//! libhdf5 refuses a point selection of no points from a caller
//! (`H5Sselect_elements`, H5Spoint.c:2472-2473 at eeba6ab8), and refuses to
//! make a region reference of one; it decodes a stored one and reads it as
//! empty (`fixtures/gen_point_selection_empty.py`). The crate refuses the
//! caller's as a bad request and reads the stored one as libhdf5 does.

use rust_hdf5::{H5File, Hdf5Error, PointSelection, Selection};

const FIXTURE: &str = "tests/fixtures/point_selection_empty.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const REFUSAL: &str = "elements not specified";

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn points(points: Vec<Vec<u64>>) -> Selection {
    Selection::Points(PointSelection { rank: 1, points })
}

/// What a libhdf5 reads of "t" at no points, then at point 3; then of the
/// stored region; then whether it makes a reference of that region.
const LIBHDF5: &str = r#"
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    d = f["t"]
    for pts in [np.zeros((0, 1), "u8"), np.array([[3]], "u8")]:
        s = d.id.get_space()
        try:
            s.select_elements(pts)
            out = np.zeros(len(pts), "<i4")
            d.id.read(h5py.h5s.create_simple(out.shape), s, out)
            print(out.tolist())
        except Exception as e:
            print(e)
    print(d[f["r"][0]].tolist())
    try:
        h5py.h5r.create(d.id, b".", h5py.h5r.DATASET_REGION, h5py.h5r.get_region(f["r"][0], d.id))
        print("made")
    except Exception as e:
        print(e)
"#;

#[test]
fn a_point_read_of_no_points_is_refused_as_libhdf5_does() {
    let d = H5File::open(FIXTURE).unwrap().dataset("t").unwrap();
    match d.read_points::<i32>(&[]) {
        Err(Hdf5Error::InvalidState(e)) => assert!(e.contains(REFUSAL), "{e}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(d.read_points::<i32>(&[vec![3]]).unwrap(), [3]);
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
        assert!(
            seen[0].to_lowercase().contains(REFUSAL),
            "{py}: {}",
            seen[0]
        );
        assert_eq!(seen[1..3], ["[3]", "[]"], "{py}");
        assert_ne!(seen[3], "made", "{py}");
    }
}

#[test]
fn a_stored_region_of_no_points_reads_as_empty() {
    let file = H5File::open(FIXTURE).unwrap();
    let refs = file.dataset("r").unwrap().read_references().unwrap();
    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].selection(), Some(&points(vec![])));
}

#[test]
fn a_region_reference_of_no_points_is_refused() {
    let path = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_point_selection_empty_{}.h5",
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
        Err(Hdf5Error::InvalidState(e)) => assert!(e.contains(REFUSAL), "{what}: {e}"),
        other => panic!("{what}: {other:?}"),
    };
    refused(
        regions.write_region_references(&[("/t", points(vec![]))]),
        "region reference",
    );
    refused(
        revised.write_std_region_references(&[("/t", points(vec![]))]),
        "revised region reference",
    );
    regions
        .write_region_references(&[("/t", points(vec![vec![3]]))])
        .unwrap();
    file.close().unwrap();
}
