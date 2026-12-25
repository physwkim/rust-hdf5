//! An extent with a zero-length axis holds no elements however far the
//! product of its other axes runs past u64, as `H5S_set_extent_simple`
//! (H5S.c:1285-1289 at eeba6ab8) and `H5S_get_npoints_max` (H5S.c:807-820)
//! count it, and its chunk grid holds no chunks, as
//! `H5D__chunk_set_info_real` (H5Dchunk.c:745-746) counts them. A hyperslab
//! of it reads as empty, its external storage reserves no bytes, and its
//! chunk grid is created, reopened, shrunk and appended to, as libhdf5 1.14.6
//! and 2.0 both have it. Fixtures from `fixtures/gen_zero_axis_extent.py`;
//! the h5py read-backs skip without an interpreter.

pub mod common;

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/zero_axis_extent.h5";
const FIXTURE_LATEST: &str = "tests/fixtures/zero_axis_extent_latest.h5";
const FIXTURE_EARLY: &str = "tests/fixtures/zero_axis_extent_early.h5";
const G: u64 = 1 << 32;

fn scratch(test: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_zero_axis_extent_{test}_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Every interpreter reads each `(name, shape)` of `path` as holding no
/// elements.
fn h5py_reads_empty(path: &std::path::Path, datasets: &[(&str, &[u64])]) {
    let expected: Vec<String> = datasets
        .iter()
        .map(|(n, s)| {
            let dims: Vec<String> = s.iter().map(|d| d.to_string()).collect();
            format!("('{n}', ({},))", dims.join(", "))
        })
        .collect();
    for py in common::pythons("the h5py zero-axis read-back") {
        let script = format!(
            "import h5py, numpy as np\n\
             with h5py.File(r'{}', 'r') as f:\n\
             \x20   for n, shape in [{}]:\n\
             \x20       d = f[n].id; s = d.get_space()\n\
             \x20       assert s.shape == shape, (n, s.shape)\n\
             \x20       assert s.get_simple_extent_npoints() == 0, n\n\
             \x20       d.read(h5py.h5s.create_simple(s.shape), s, np.empty(0, '<i4'))\n",
            path.display(),
            expected.join(", ")
        );
        common::run_python(&py, |c| c.args(["-c", &script]));
    }
}

#[test]
fn a_hyperslab_of_a_zero_axis_extent_reads_as_empty() {
    let f = H5File::open(FIXTURE).unwrap();
    for name in ["first", "mid", "last", "chunked_first"] {
        let d = f.dataset(name).unwrap();
        let shape = d.shape().unwrap();
        let zero = vec![0; shape.len()];
        let one = vec![1; shape.len()];
        let read = d.read_hyperslab::<i32>(&zero, &one, &shape, &one);
        assert_eq!(read.unwrap(), Vec::<i32>::new(), "{name}");
    }
}

#[test]
fn an_external_dataset_with_a_zero_axis_reserves_no_bytes() {
    let dir = scratch("external");
    let path = dir.join("external.h5");
    let shapes = [("last", [G, G, 0]), ("first", [0, G, G])];
    let f = H5File::create(&path).unwrap();
    for (name, shape) in shapes {
        let bin = dir.join(format!("{name}.bin"));
        f.new_dataset::<i32>()
            .shape(shape)
            .external(&[(bin.to_str().unwrap(), 0, 0)])
            .create(name)
            .unwrap();
    }
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    for (name, shape) in shapes {
        let d = f.dataset(name).unwrap();
        assert_eq!(d.shape().unwrap(), shape, "{name}");
        assert_eq!(d.read_raw::<i32>().unwrap(), Vec::<i32>::new(), "{name}");
    }
    drop(f);

    h5py_reads_empty(&path, &[("last", &[G, G, 0]), ("first", &[0, G, G])]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_chunk_grid_with_a_zero_axis_is_created_and_shrunk() {
    let dir = scratch("grid");
    let path = dir.join("grid.h5");
    let f = H5File::create(&path).unwrap();
    f.new_dataset::<i32>()
        .shape([G, G, 0])
        .chunk(&[1, 1, 1])
        .create("fa")
        .unwrap();
    let implicit = f
        .new_dataset::<i32>()
        .shape([G, G, 0])
        .chunk(&[1, 1, 1])
        .early_allocation()
        .create("implicit")
        .unwrap();
    implicit.set_extent(&[1, G, 0]).unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    for (name, shape) in [("fa", [G, G, 0]), ("implicit", [1, G, 0])] {
        let d = f.dataset(name).unwrap();
        assert_eq!(d.shape().unwrap(), shape, "{name}");
        assert_eq!(d.read_raw::<i32>().unwrap(), Vec::<i32>::new(), "{name}");
    }
    drop(f);

    h5py_reads_empty(&path, &[("fa", &[G, G, 0]), ("implicit", &[1, G, 0])]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_libhdf5_implicit_grid_with_a_zero_axis_reopens_writable() {
    let dir = scratch("reopen");
    let path = dir.join("latest.h5");
    std::fs::copy(FIXTURE_LATEST, &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    let d = f.dataset("implicit").unwrap();
    d.write_raw::<i32>(&[]).unwrap();
    d.set_extent(&[1, G, 0]).unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert_eq!(f.dataset("implicit").unwrap().shape().unwrap(), [1, G, 0]);
    drop(f);

    h5py_reads_empty(&path, &[("implicit", &[1, G, 0])]);
    std::fs::remove_dir_all(&dir).ok();
}

/// The grid has the size of its maximum extent, but no address: a delete has
/// no block to give back for the next dataset to be put in.
#[test]
fn deleting_an_early_dataset_with_no_elements_frees_nothing() {
    let dir = scratch("delete");
    let path = dir.join("early.h5");
    std::fs::copy(FIXTURE_EARLY, &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    f.delete_dataset("early").unwrap();
    let data: Vec<i32> = (0..8).collect();
    f.new_dataset::<i32>()
        .shape([8])
        .chunk(&[4])
        .create("d")
        .unwrap()
        .write_raw(&data)
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert_eq!(f.dataset("d").unwrap().read_raw::<i32>().unwrap(), data);
    drop(f);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_empty_frame_appends_to_a_zero_axis_stream() {
    let dir = scratch("swmr");
    let path = dir.join("stream.h5");
    let f = H5File::create(&path).unwrap();
    f.new_dataset::<i32>()
        .shape([0, G, G, 0])
        .max_shape(&[None, Some(G), Some(G), Some(0)])
        .chunk(&[1, 1, 1, 1])
        .create("d")
        .unwrap();
    f.close().unwrap();

    let mut w = SwmrFileWriter::open_append(&path).unwrap();
    let i = w.dataset_index("d").unwrap().unwrap();
    w.append_frame(i, &[]).unwrap();
    w.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert_eq!(f.dataset("d").unwrap().shape().unwrap(), [1, G, G, 0]);
    drop(f);

    h5py_reads_empty(&path, &[("d", &[1, G, G, 0])]);
    std::fs::remove_dir_all(&dir).ok();
}
