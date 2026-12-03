//! A classic file's root header is written back at the close of every
//! read-write session, as libhdf5 1.14.6 and 2.0 write it back: `H5G_mkroot`
//! loads it at open when the superblock caches its symbol table
//! (H5Groot.c:213-217 at eeba6ab8), and the load's changes go back at close
//! (H5Ocache.c:1541-1549). A version-2 superblock caches nothing, so there the
//! open loads nothing. Fixture from `fixtures/gen_root_load_at_open.py`.

use std::path::Path;

use rust_hdf5::H5File;

const ROOT: [(usize, usize); 2] = [(96, 40), (800, 280)];
const D: [(usize, usize); 1] = [(1080, 272)];

#[test]
fn a_classic_root_is_written_back_after_a_session_that_reads_nothing() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_root_load_at_open_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixtures.join("root_load_at_open.h5"), &path).unwrap();
    H5File::open_rw(&path).unwrap().close().unwrap();

    let ours = std::fs::read(&path).unwrap();
    let before = std::fs::read(fixtures.join("root_load_at_open.h5")).unwrap();
    let libhdf5 = std::fs::read(fixtures.join("root_load_at_open_libhdf5.h5")).unwrap();
    assert!(ROOT
        .iter()
        .any(|&(at, len)| before[at..at + len] != libhdf5[at..at + len]));
    for (at, len) in ROOT {
        assert_eq!(ours[at..at + len], libhdf5[at..at + len], "/ @{at}");
    }
    for (at, len) in D {
        assert_eq!(ours[at..at + len], before[at..at + len], "d @{at}");
    }
    std::fs::remove_file(&path).unwrap();
}
