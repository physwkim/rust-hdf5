//! An attribute created on an object the reopen kept by its bytes goes where
//! libhdf5 1.14.6 and 2.0 put it: a version-2 header with no Attribute Info
//! message counts its set as none, and the create that adds the message
//! starts the count there (H5Oattribute.c:225-236 at eeba6ab8), so eight
//! attributes plus one stay compact. Fixture from
//! `fixtures/gen_kept_attr_form.py`, whose report this reads.

use std::path::Path;

use rust_hdf5::H5File;

/// libhdf5 1.14.6, then 2.0; one that is absent is skipped.
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

#[test]
fn a_kept_set_its_header_does_not_count_stays_compact_past_max_compact() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let work = std::env::temp_dir().join(format!(
        "rust_hdf5_kept_attr_form_{}.h5",
        std::process::id()
    ));
    std::fs::copy(root.join("tests/fixtures/kept_attr_form.h5"), &work).unwrap();
    let f = H5File::open_rw(&work).unwrap();
    let n = f.dataset("k/n8").unwrap();
    n.new_attr::<i32>()
        .create("new")
        .unwrap()
        .write_numeric(&9)
        .unwrap();
    drop(n);
    f.close().unwrap();
    let script = root.join("tests/fixtures/gen_kept_attr_form.py");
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
            "k/n8 9 compact [('a0', 0), ('a1', 1), ('a2', 2), ('a3', 3), ('a4', 4), \
             ('a5', 5), ('a6', 6), ('a7', 7), ('new', 9)]\n",
            "{py}"
        );
    }
    std::fs::remove_file(&work).unwrap();
}
