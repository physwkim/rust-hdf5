//! A reopened object header keeps the version it has when the writer
//! rewrites it, as libhdf5 1.14.6 and 2.0 keep it: `H5O__set_version` fixes
//! it at creation (H5Oint.c at eeba6ab8). A version-2 header in a file with a
//! version-0 superblock was re-encoded as version 1, which its chunk-0 block
//! could not hold, so it moved and the symbol table entry naming it went on
//! naming the old one: the session's links and attributes on it were lost.
//! Fixture from `fixtures/gen_kept_header_version.py`, whose report this
//! reads.

use std::path::Path;

use rust_hdf5::H5File;

/// libhdf5 1.14.6, then 2.0; one that is absent is skipped.
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

#[test]
fn a_version_2_header_in_a_classic_file_keeps_its_version_and_its_changes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let work = std::env::temp_dir().join(format!(
        "rust_hdf5_kept_header_version_{}.h5",
        std::process::id()
    ));
    std::fs::copy(root.join("tests/fixtures/kept_header_version.h5"), &work).unwrap();
    let f = H5File::open_rw(&work).unwrap();
    f.new_dataset::<i64>()
        .shape([4u64])
        .create("g/x")
        .unwrap()
        .write_raw(&[0i64, 1, 2, 3])
        .unwrap();
    f.root_group()
        .group("g")
        .unwrap()
        .set_attr_numeric("b", &2i32)
        .unwrap();
    f.dataset("g/e")
        .unwrap()
        .new_attr::<i32>()
        .create("c")
        .unwrap()
        .write_numeric(&3)
        .unwrap();
    f.close().unwrap();
    let script = root.join("tests/fixtures/gen_kept_header_version.py");
    for py in PYTHONS {
        if !Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I"])
            .arg(&script)
            .arg(&work)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            "g v2 0x30 [True, True, True, True] (6, 4) ['e', 'x'] [('a', 1), ('b', 2)]\n\
             g/e v2 0x21 [True, True, True, True] (8, 6) - [('c', 3)]\n",
            "{py}"
        );
    }
    std::fs::remove_file(&work).ok();
}
