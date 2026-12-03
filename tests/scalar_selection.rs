//! A scalar dataspace takes the all and none selections only:
//! `H5Sselect_elements` and `H5Sselect_hyperslab` refuse it (H5Spoint.c:2468-2469,
//! H5Shyper.c:10355-10356 at eeba6ab8), in libhdf5 1.14.6 and 2.0 alike, as
//! `fixtures/gen_scalar_selection.py` checks. Every public point, hyperslab
//! and slice read and write refuses the scalar of that fixture, and of a file
//! the crate writes, while a whole read still gives its element. The refusal
//! is the caller's bad request (`H5E_ARGS`), as is a selection outside the
//! extent: [`Hdf5Error::InvalidState`], never the damaged-file class.

use rust_hdf5::swmr::SwmrFileReader;
use rust_hdf5::{H5Dataset, H5File, Hdf5Error};

const FIXTURE: &str = "tests/fixtures/scalar_selection.h5";

/// `mapped`: `d` is of a file opened for reading, which a mapped view
/// needs before it weighs the selection.
fn every_selection_is_refused(d: &H5Dataset, mapped: bool) {
    assert_eq!(d.read_raw::<i32>().unwrap(), [7]);
    let refused = [
        ("read_points", d.read_points::<i32>(&[vec![]]).err()),
        (
            "read_hyperslab",
            d.read_hyperslab::<i32>(&[], &[], &[], &[]).err(),
        ),
        ("read_slice", d.read_slice::<i32>(&[], &[]).err()),
        (
            "read_slice_into",
            d.read_slice_into::<i32>(&mut [0], &[], &[]).err(),
        ),
        (
            "read_numeric_slice_as",
            d.read_numeric_slice_as::<i64>(&[], &[]).err(),
        ),
        #[cfg(feature = "mmap")]
        (
            "read_mapped_slice",
            d.read_mapped_slice::<i32>(&[], &[]).err(),
        ),
    ];
    for (entry, err) in refused {
        if entry == "read_mapped_slice" && !mapped {
            continue;
        }
        let err = err.unwrap_or_else(|| panic!("{entry} selected from a scalar"));
        assert!(err.to_string().contains("scalar"), "{entry}: {err}");
        assert!(
            matches!(err, Hdf5Error::InvalidState(_)),
            "{entry}: {err:?}"
        );
    }
}

#[test]
fn a_scalar_takes_no_point_or_hyperslab_selection() {
    let file = H5File::open(FIXTURE).unwrap();
    every_selection_is_refused(&file.dataset("s").unwrap(), true);

    let mut swmr = SwmrFileReader::open(FIXTURE).unwrap();
    assert_eq!(swmr.read_dataset::<i32>("s").unwrap(), [7]);
    assert!(swmr.read_slice_raw("s", &[], &[]).is_err());
    assert!(swmr.read_slice::<i32>("s", &[], &[]).is_err());
}

#[test]
fn a_scalar_the_crate_writes_takes_none_either() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_scalar_selection_{}.h5",
        std::process::id()
    ));
    let file = H5File::create(&path).unwrap();
    let d = file.new_dataset::<i32>().scalar().create("s").unwrap();
    d.write_raw(&[7]).unwrap();
    let err = d
        .write_slice(&[], &[], &[8i32])
        .expect_err("write_slice of a scalar");
    assert!(err.to_string().contains("scalar"), "{err}");
    assert!(matches!(err, Hdf5Error::InvalidState(_)), "{err:?}");
    every_selection_is_refused(&d, false);
    file.close().unwrap();

    let file = H5File::open(&path).unwrap();
    every_selection_is_refused(&file.dataset("s").unwrap(), true);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_selection_outside_the_extent_is_a_bad_request() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_selection_outside_{}.h5",
        std::process::id()
    ));
    let file = H5File::create(&path).unwrap();
    let d = file.new_dataset::<i32>().shape([4]).create("a").unwrap();
    d.write_raw(&[1, 2, 3, 4]).unwrap();
    let written = d.write_slice(&[3], &[2], &[8i32, 9]).err();
    file.close().unwrap();

    let file = H5File::open(&path).unwrap();
    let d = file.dataset("a").unwrap();
    let refused = [
        ("write_slice", written),
        ("read_points", d.read_points::<i32>(&[vec![4]]).err()),
        (
            "read_points rank",
            d.read_points::<i32>(&[vec![0, 0]]).err(),
        ),
        (
            "read_hyperslab",
            d.read_hyperslab::<i32>(&[0], &[2], &[3], &[1]).err(),
        ),
        ("read_slice", d.read_slice::<i32>(&[3], &[2]).err()),
        #[cfg(feature = "mmap")]
        (
            "read_mapped_slice",
            d.read_mapped_slice::<i32>(&[3], &[2]).err(),
        ),
    ];
    for (entry, err) in refused {
        let err = err.unwrap_or_else(|| panic!("{entry} took a selection outside [4]"));
        assert!(
            matches!(err, Hdf5Error::InvalidState(_)),
            "{entry}: {err:?}"
        );
    }
    // A zero count or block selects nothing, wherever it starts.
    assert!(d
        .read_hyperslab::<i32>(&[9], &[1], &[2], &[0])
        .unwrap()
        .is_empty());
    let _ = std::fs::remove_file(&path);
}
