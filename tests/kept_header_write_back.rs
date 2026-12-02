//! A header the reopen kept by its bytes that a write session opened is
//! written back where loading it for writing changed it, as libhdf5 writes
//! back every header it loads (H5Ocache.c:1541-1549 at eeba6ab8): the
//! dataset opened and each kept group on its path. Each fixture comes with
//! the file libhdf5's own session left; from
//! `fixtures/gen_kept_header_write_back.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

type Blocks = &'static [(usize, usize)];

const V1: [(&str, Blocks); 4] = [
    ("ks", &[(800, 272)]),
    ("kg", &[(1776, 40), (4640, 280)]),
    ("kg/d", &[(4920, 272)]),
    ("untouched", &[(1400, 376)]),
];

const V2: [(&str, Blocks); 4] = [
    ("ks", &[(179, 327)]),
    ("kg", &[(833, 288)]),
    ("kg/d", &[(1121, 287)]),
    ("untouched", &[(506, 327)]),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

fn session(stem: &str) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_kept_header_write_back_{stem}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(stem), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    for name in ["ks", "kg/d"] {
        assert_eq!(
            f.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            [0, 1, 2, 3]
        );
    }
    f.close().unwrap();
    // A version-1 header's count reads back only once it is written back.
    let after = H5File::open(&path).unwrap();
    for name in ["ks", "kg/d"] {
        assert_eq!(
            after.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            [0, 1, 2, 3]
        );
    }
    drop(after);
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    bytes
}

#[test]
fn a_kept_header_a_session_opened_is_written_back_as_libhdf5_writes_it() {
    for (stem, table) in [
        ("kept_header_write_back_v1", V1),
        ("kept_header_write_back_v2", V2),
    ] {
        let before = std::fs::read(fixture(stem)).unwrap();
        let libhdf5 = std::fs::read(fixture(&format!("{stem}_libhdf5"))).unwrap();
        let ours = session(stem);
        for (name, blocks) in table {
            for &(at, len) in blocks {
                let block = at..at + len;
                assert_eq!(
                    ours[block.clone()],
                    libhdf5[block.clone()],
                    "{stem} {name} @{at}"
                );
                if name == "untouched" {
                    assert_eq!(ours[block.clone()], before[block], "{stem} {name} @{at}");
                }
            }
        }
    }
}
