//! An attribute's data is its extent's element count times its datatype's
//! size (`H5O__attr_decode`, H5Oattr.c:268-276 at eeba6ab8), the count
//! `H5O__sdspace_decode` stores: none for a NULL extent, otherwise the
//! product of the dimensions, wrapping past 64 bits (H5Osdspace.c:211-216 at
//! eeba6ab8). An empty attribute and one whose product wraps to 0 both hold
//! no data and decode, and the attributes beside them read, as libhdf5 1.14.6
//! and 2.0 read them. Fixtures from `fixtures/gen_attribute_extent_count.py`;
//! the h5py read-back skips without an interpreter.

use rust_hdf5::H5File;

const FIXTURES: [&str; 2] = [
    "tests/fixtures/attribute_extent_count_v1.h5",
    "tests/fixtures/attribute_extent_count_v2.h5",
];

const TEST_PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

fn sorted(mut names: Vec<String>) -> Vec<String> {
    names.sort();
    names
}

#[test]
fn an_empty_attribute_holds_no_data() {
    for fixture in FIXTURES {
        let f = H5File::open(fixture).unwrap();
        assert_eq!(sorted(f.attr_names().unwrap()), ["n", "z"], "{fixture}");
        assert_eq!(f.attr("n").unwrap().read_raw().unwrap(), [0u8; 0]);
        assert_eq!(f.attr("z").unwrap().read_numeric::<i32>().unwrap(), 3);
        let d = f.dataset("d").unwrap();
        assert_eq!(sorted(d.attr_names().unwrap()), ["n", "z"], "{fixture}");
        assert_eq!(d.attr("n").unwrap().read_raw().unwrap(), [0u8; 0]);
        assert_eq!(d.attr("z").unwrap().read_numeric::<i32>().unwrap(), 3);
    }
}

#[test]
fn an_extent_whose_count_wraps_holds_no_data() {
    for fixture in FIXTURES {
        let f = H5File::open(fixture).unwrap();
        let w = f.dataset("w").unwrap();
        assert_eq!(sorted(w.attr_names().unwrap()), ["good", "wrapped"]);
        assert_eq!(w.attr("wrapped").unwrap().read_raw().unwrap(), [0u8; 0]);
        assert_eq!(w.attr("good").unwrap().read_numeric::<i32>().unwrap(), 7);
    }
}

const LIBHDF5_READS: &str = r#"
import sys, h5py
for p in sys.argv[1:]:
    with h5py.File(p, "r") as f:
        for o in (f, f["d"]):
            assert sorted(o.attrs) == ["n", "z"], p
            assert isinstance(o.attrs["n"], h5py.Empty) and o.attrs["z"] == 3, p
        w = f["w"]
        assert sorted(w.attrs) == ["good", "wrapped"] and w.attrs["good"] == 7, p
        assert h5py.h5a.open(w.id, b"wrapped").shape == (1 << 32, 1 << 32), p
"#;

#[test]
fn libhdf5_reads_the_same_attributes() {
    for py in TEST_PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args(["-I", "-c", LIBHDF5_READS])
            .args(FIXTURES)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
