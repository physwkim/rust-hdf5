//! A header the reopen kept by its bytes that a write session loaded is
//! written back where loading it for writing changed it, as libhdf5 writes
//! back every header it loads (H5Ocache.c:1541-1549 at eeba6ab8): the
//! dataset or group opened, each kept group on its path, and each object a
//! listing by kind tells the kind of. Each fixture comes with the files
//! libhdf5's own sessions left; from `fixtures/gen_kept_header_write_back.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

type Blocks = &'static [(usize, usize)];

const V1: [(&str, Blocks); 6] = [
    ("ks", &[(800, 272)]),
    ("kg", &[(1776, 40), (4640, 280)]),
    ("kg/d", &[(4920, 272)]),
    ("kg2", &[(1936, 96), (6184, 280)]),
    ("kg2/e", &[(6464, 272)]),
    ("untouched", &[(1400, 376)]),
];

const V2: [(&str, Blocks); 6] = [
    ("ks", &[(179, 327)]),
    ("kg", &[(833, 288)]),
    ("kg/d", &[(1121, 287)]),
    ("kg2", &[(1408, 326)]),
    ("kg2/e", &[(1734, 287)]),
    ("untouched", &[(506, 327)]),
];

const STEMS: [(&str, [(&str, Blocks); 6]); 2] = [
    ("kept_header_write_back_v1", V1),
    ("kept_header_write_back_v2", V2),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

/// The file `stem` after a write session that ran `work` and closed; what
/// it opened reads back in a read-only open.
fn session(stem: &str, tag: &str, work: impl FnOnce(&H5File)) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_kept_header_write_back_{stem}_{tag}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(stem), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    work(&f);
    f.close().unwrap();
    // A version-1 header's count reads back only once it is written back.
    let after = H5File::open(&path).unwrap();
    for name in ["ks", "kg/d", "kg2/e"] {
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

fn assert_blocks(stem: &str, ours: &[u8], libhdf5: &str, table: [(&str, Blocks); 6]) {
    let libhdf5 = std::fs::read(fixture(&format!("{stem}_{libhdf5}"))).unwrap();
    for (name, blocks) in table {
        for &(at, len) in blocks {
            let block = at..at + len;
            assert_eq!(ours[block.clone()], libhdf5[block], "{stem} {name} @{at}");
        }
    }
}

#[test]
fn a_kept_header_a_session_opened_is_written_back_as_libhdf5_writes_it() {
    for (stem, table) in STEMS {
        let ours = session(stem, "open", |f| {
            for name in ["ks", "kg/d"] {
                assert_eq!(
                    f.dataset(name).unwrap().read_raw::<i32>().unwrap(),
                    [0, 1, 2, 3]
                );
            }
            let kg2 = f.root_group().group("kg2").unwrap();
            assert_eq!(kg2.dataset_names().unwrap(), ["e"]);
        });
        assert_blocks(stem, &ours, "libhdf5", table);
        let before = std::fs::read(fixture(stem)).unwrap();
        let untouched = table.iter().find(|(n, _)| *n == "untouched").unwrap().1;
        for &(at, len) in untouched {
            assert_eq!(ours[at..at + len], before[at..at + len], "{stem} @{at}");
        }
    }
}

/// Listing every dataset of the file tells the kind of every object, as
/// `H5Ovisit` does, so every header is loaded, those inside kept groups too.
#[test]
fn a_session_listing_the_file_writes_back_every_kept_header_as_libhdf5_does() {
    for (stem, table) in STEMS {
        let ours = session(stem, "visit", |f| {
            let mut names = f.dataset_names().unwrap();
            names.sort();
            assert_eq!(names, ["kg/d", "kg2/e", "ks", "untouched"]);
        });
        assert_blocks(stem, &ours, "libhdf5_visit", table);
    }
}
