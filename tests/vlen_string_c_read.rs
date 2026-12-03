//! A vlen string the crate writes, or writes back, reads through libhdf5's
//! C API (`H5Dread` / `H5Aread` into `char *`) in 1.14.6 and 2.0: its parent
//! is `H5T_NATIVE_UCHAR`, as libhdf5 makes it
//! (`tests/fixtures/gen_vlen_string_c_read.py`).

use std::path::{Path, PathBuf};

use rust_hdf5::types::VarLenUnicode;
use rust_hdf5::{DatatypeMessage, H5File};

const FIXTURE: &str = "tests/fixtures/vlen_string_c_read.h5";

const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

const STRINGS: [&str; 4] = ["alpha", "beta", "", "gamma delta"];

fn scratch(what: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "vlen_string_c_read_{what}_{}.h5",
        std::process::id()
    ))
}

fn read_through_the_c_api(made: &Path) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for python in PYTHONS {
        if !Path::new(python).exists() {
            eprintln!("skipping {python}: not present");
            continue;
        }
        let out = std::process::Command::new("timeout")
            .args(["60", python, "-I", "gen_vlen_string_c_read.py", "check"])
            .arg(made)
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{python}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn vlen_strings_the_crate_writes_read_through_the_c_api() {
    let path = scratch("made");
    let f = H5File::create(&path).unwrap();
    f.write_vlen_strings("strs", &STRINGS).unwrap();
    f.set_attr_string("note", "hello").unwrap();
    let d = f.dataset("strs").unwrap();
    d.new_attr::<VarLenUnicode>()
        .shape(())
        .create("unit")
        .unwrap()
        .write_scalar(&VarLenUnicode("m".into()))
        .unwrap();
    f.close().unwrap();
    read_through_the_c_api(&path);
    std::fs::remove_file(&path).unwrap();
}

/// Adding an attribute to each dataset rewrites its header, its datatype
/// and its attribute's encoded again from what the crate decoded.
#[test]
fn libhdf5_vlen_strings_read_through_the_c_api_after_a_rewrite() {
    let path = scratch("rewritten");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    std::fs::copy(fixture, &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    for name in ["ascii", "utf8"] {
        let d = f.dataset(name).unwrap();
        assert_eq!(d.read_vlen_strings().unwrap(), STRINGS, "{name}");
        d.set_attr_typed(
            "touched",
            DatatypeMessage::i32_type(),
            1i32.to_le_bytes().to_vec(),
        )
        .unwrap();
    }
    f.close().unwrap();
    read_through_the_c_api(&path);
    std::fs::remove_file(&path).unwrap();
}
