//! A version-2 dataspace whose class byte libhdf5 has no case for decodes at
//! rank 0 (H5Osdspace.c:149-152 at eeba6ab8): its dataset does not open,
//! because `H5S_extent_get_dims` refuses the class (H5S.c:977-980 at
//! eeba6ab8), while its attribute is listed and reads its one element, and
//! the attributes beside it read. At rank 1 the class is refused at decode,
//! and with it every attribute of that object. libhdf5 1.14.6 and 2.0 read
//! the fixture, from `fixtures/gen_dataspace_unknown_class.py`, the same way,
//! and again after a read-write session; the h5py read-back skips without an
//! interpreter.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, Hdf5Error};

const FIXTURE: &str = "tests/fixtures/dataspace_unknown_class.h5";

const TEST_PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

fn sorted(mut names: Vec<String>) -> Vec<String> {
    names.sort();
    names
}

fn assert_reads(f: &H5File) {
    match f.dataset("space_unknown") {
        Err(Hdf5Error::Unsupported(why)) => {
            assert!(why.contains("dataspace class 3 is unknown"), "{why}")
        }
        other => panic!("space_unknown opened: {:?}", other.map(|d| d.shape())),
    }
    let known = f.dataset("space_known").unwrap();
    assert_eq!(known.read_raw::<i32>().unwrap(), [6]);
    assert_eq!(
        sorted(f.attr_names().unwrap()),
        ["attr_after", "attr_unknown"]
    );
    assert_eq!(
        f.attr("attr_unknown").unwrap().read_raw().unwrap(),
        1i32.to_le_bytes()
    );
    assert_eq!(
        f.attr("attr_after").unwrap().read_numeric::<i32>().unwrap(),
        3
    );
    let ranked = f.dataset("space_ranked").unwrap();
    assert_eq!(ranked.read_raw::<i32>().unwrap(), [0, 1, 2, 3]);
    assert!(ranked.attr_names().is_err());
    assert!(ranked.attr("attr_good").is_err());
}

#[test]
fn an_unknown_class_blocks_its_dataset_and_reads_as_one_element_in_an_attribute() {
    assert_reads(&H5File::open(FIXTURE).unwrap());
}

const LIBHDF5_READS: &str = r#"
import ctypes, sys, h5py, numpy as np
lib = ctypes.CDLL(next(l.split()[-1] for l in open("/proc/self/maps")
                       if "libhdf5" in l and "libhdf5_hl" not in l))
with h5py.File(sys.argv[1], "r") as f:
    try:
        f["space_unknown"]
    except KeyError as e:
        assert "unknown dataspace class" in str(e), e
    else:
        raise SystemExit("space_unknown opened")
    assert f["space_known"][()] == 6
    want = sorted(["attr_after", "attr_unknown"] + sys.argv[2:])
    assert sorted(f.attrs) == want, sorted(f.attrs)
    a = h5py.h5a.open(f.id, b"attr_unknown")
    assert a.get_space().get_simple_extent_type() == 255
    buf = np.zeros(1, np.int32)
    assert lib.H5Aread(ctypes.c_int64(a.id), ctypes.c_int64(h5py.h5t.NATIVE_INT32.id),
                       buf.ctypes.data_as(ctypes.c_void_p)) >= 0
    assert buf[0] == 1 and f.attrs["attr_after"] == 3
    for n in sys.argv[2:]:
        assert f.attrs[n] == 9, n
    assert f["space_ranked"][()].tolist() == [0, 1, 2, 3]
    try:
        list(f["space_ranked"].attrs)
    except RuntimeError as e:
        assert "invalid rank for scalar or NULL dataspace" in str(e), e
    else:
        raise SystemExit("space_ranked listed its attributes")
"#;

fn libhdf5_reads(path: &Path, added: &[&str]) {
    for py in TEST_PYTHONS {
        if !Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args(["-I", "-c", LIBHDF5_READS])
            .arg(path)
            .args(added)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn libhdf5_reads_the_fixture_the_same_way() {
    libhdf5_reads(Path::new(FIXTURE), &[]);
}

/// A read-write session keeps the unknown class of the attribute it does not
/// touch, so libhdf5 reads it as before beside a new one.
#[test]
fn a_write_session_keeps_the_unknown_class() {
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "rust_hdf5_dataspace_unknown_class_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("rw.h5");
    std::fs::copy(FIXTURE, &p).unwrap();
    let f = H5File::open_rw(&p).unwrap();
    assert!(f.dataset("space_unknown").is_err());
    assert_eq!(
        f.attr("attr_unknown").unwrap().read_raw().unwrap(),
        1i32.to_le_bytes()
    );
    f.set_attr_numeric("added", &9i32).unwrap();
    f.close().unwrap();
    let f = H5File::open(&p).unwrap();
    assert_eq!(
        sorted(f.attr_names().unwrap()),
        ["added", "attr_after", "attr_unknown"]
    );
    drop(f);
    libhdf5_reads(&p, &["added"]);
    std::fs::remove_file(&p).ok();
}
