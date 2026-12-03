//! A virtual dataset's resolved extent holds every bounded dimension of every
//! mapping, the bounded dimensions of an unlimited mapping included:
//! `H5D_virtual_update_min_dims` skips only a selection's unlimited dimension
//! (H5Dvirtual.c:363-374 at eeba6ab8), and `H5D__virtual_set_extent_unlim`
//! raises a resolved dimension to that minimum (:2215-2216). Fixture and the
//! answers of libhdf5 1.14.6 and 2.0.0 (alike) from
//! `fixtures/gen_virtual_min_dims_read.py`.

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/virtual_min_dims_read.h5";

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn reads_as_libhdf5_does(file: &H5File, how: &str) {
    for (name, shape, data) in [
        (
            "cols",
            [2u64, 6],
            vec![100, 101, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        ),
        (
            "rows",
            [3, 6],
            [vec![0; 12], vec![100, 101, 0, 0, 0, 0]].concat(),
        ),
    ] {
        let ds = file.dataset(name).unwrap();
        assert_eq!(ds.shape().unwrap(), shape, "{how} {name}");
        assert_eq!(ds.read_raw::<i32>().unwrap(), data, "{how} {name}");
    }
}

#[test]
fn an_unlimited_mapping_holds_its_bounded_dimensions_in_the_extent() {
    reads_as_libhdf5_does(&H5File::open(FIXTURE).unwrap(), "read-only");

    let copy = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_virtual_min_dims_read_{}.h5",
        std::process::id()
    )));
    std::fs::copy(FIXTURE, &copy.0).unwrap();
    let file = H5File::open_rw(&copy.0).unwrap();
    reads_as_libhdf5_does(&file, "read-write");
    file.close().unwrap();
}
