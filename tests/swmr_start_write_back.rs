//! Starting SWMR writing rewrites only the headers libhdf5 1.14.6 and 2.0
//! write: `H5Fstart_swmr_write` flushes what is dirty and what a load changed
//! (H5Fint.c:3837 at eeba6ab8), so a dataset the session opened gets the
//! changes its load made, and one it did not open keeps its bytes. Fixture
//! from `fixtures/gen_swmr_start_write_back.py`.

use std::path::Path;

use rust_hdf5::swmr::SwmrFileWriter;

const E: [(usize, usize); 1] = [(310, 268)];
const UNOPENED: [(&str, usize, usize); 2] = [("u", 948, 268), ("g/d", 1586, 268)];

#[test]
fn starting_swmr_writes_back_the_dataset_it_opened_and_leaves_the_rest() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_swmr_start_write_back_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixtures.join("swmr_start_write_back.h5"), &path).unwrap();
    let mut w = SwmrFileWriter::open_append(&path).unwrap();
    w.dataset_index("e").unwrap();
    w.start_swmr().unwrap();
    w.close().unwrap();

    let ours = std::fs::read(&path).unwrap();
    let before = std::fs::read(fixtures.join("swmr_start_write_back.h5")).unwrap();
    let libhdf5 = std::fs::read(fixtures.join("swmr_start_write_back_libhdf5.h5")).unwrap();
    for (at, len) in E {
        assert_ne!(before[at..at + len], libhdf5[at..at + len], "e @{at}");
        assert_eq!(ours[at..at + len], libhdf5[at..at + len], "e @{at}");
    }
    for (name, at, len) in UNOPENED {
        assert_eq!(ours[at..at + len], before[at..at + len], "{name} @{at}");
    }
    std::fs::remove_file(&path).unwrap();
}

/// libhdf5 1.14.6, then 2.0; one that is absent is skipped.
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

/// A dataset left in place at the start goes on growing in its own header.
#[test]
fn a_dataset_the_start_left_in_place_takes_appends() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_swmr_start_write_back_append_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixtures.join("swmr_start_write_back.h5"), &path).unwrap();
    let mut w = SwmrFileWriter::open_append(&path).unwrap();
    let u = w.dataset_index("u").unwrap().unwrap();
    w.start_swmr().unwrap();
    w.append_frame(u, &5i32.to_le_bytes()).unwrap();
    w.flush().unwrap();
    w.append_frame(u, &6i32.to_le_bytes()).unwrap();
    w.close().unwrap();

    for py in PYTHONS {
        if !Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I", "-c"])
            .arg(
                "import h5py, sys\n\
                 with h5py.File(sys.argv[1], 'r') as f:\n\
                 \x20   print([f[n][:].tolist() for n in ['e', 'u', 'g/d']])",
            )
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            "[[0, 1, 2, 3], [0, 1, 2, 3, 5, 6], [0, 1, 2, 3]]\n",
            "{py}"
        );
    }
    std::fs::remove_file(&path).unwrap();
}
