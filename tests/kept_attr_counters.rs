//! An attribute written to an object the reopen kept by its bytes takes the
//! counters that object's header records, as libhdf5 1.14.6 and 2.0 take
//! them: a creation index from `max_crt_idx`, not from the attributes left
//! (H5Oattribute.c:291 at eeba6ab8), and no Attribute Info message where the
//! write creates no attribute (H5Oattribute.c:299). Fixture from
//! `fixtures/gen_kept_attr_counters.py`, whose report this reads.

use std::path::Path;

use rust_hdf5::H5File;

/// libhdf5 1.14.6, then 2.0; one that is absent is skipped.
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

#[test]
fn an_attribute_on_a_kept_object_takes_the_counters_its_header_records() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let work = std::env::temp_dir().join(format!(
        "rust_hdf5_kept_attr_counters_{}.h5",
        std::process::id()
    ));
    std::fs::copy(root.join("tests/fixtures/kept_attr_counters.h5"), &work).unwrap();
    let f = H5File::open_rw(&work).unwrap();
    let o = f.dataset("k/o").unwrap();
    o.new_attr::<i32>()
        .create("new")
        .unwrap()
        .write_numeric(&7)
        .unwrap();
    let n = f.dataset("k/n").unwrap();
    n.new_attr::<i32>()
        .create("x")
        .unwrap()
        .write_numeric(&5)
        .unwrap();
    drop((o, n));
    f.close().unwrap();
    let script = root.join("tests/fixtures/gen_kept_attr_counters.py");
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
            "k/o [(0, 'a0'), (2, 'a2'), (3, 'new')]\nk/n 0 [('x', 5), ('y', 2)]\n",
            "{py}"
        );
    }
    std::fs::remove_file(&work).ok();
}
