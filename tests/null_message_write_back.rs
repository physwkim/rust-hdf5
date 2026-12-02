//! Loading an object header with the file open for writing changes it — two
//! adjacent null messages merge, an unknown message flagged mark-if-unknown
//! is marked — and libhdf5 writes each changed chunk back when the file
//! closes (H5Ocache.c:1541-1549 at eeba6ab8), for the headers the session
//! opened. Each fixture comes with the file libhdf5's own session left.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

type Blocks = &'static [(usize, usize)];

const V1: [(&str, Blocks); 5] = [
    ("chunk0", &[(1400, 272)]),
    ("cont", &[(800, 272), (4368, 3504)]),
    ("unknown", &[(1672, 272)]),
    ("type", &[(1944, 40), (7872, 128)]),
    ("untouched", &[(4096, 272)]),
];

const V2: [(&str, Blocks); 5] = [
    ("chunk0", &[(447, 268)]),
    ("cont", &[(179, 268), (1348, 576), (4096, 2848)]),
    ("unknown", &[(715, 268)]),
    ("type", &[(1251, 49), (1924, 46), (6944, 117)]),
    ("untouched", &[(983, 268)]),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

fn session(stem: &str) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_null_message_write_back_{stem}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(stem), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    for name in ["chunk0", "cont", "unknown"] {
        assert_eq!(
            f.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            [0, 1, 2, 3]
        );
    }
    f.named_datatype("type").unwrap();
    f.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    bytes
}

#[test]
fn an_opened_header_is_written_back_as_libhdf5_writes_it() {
    for (stem, table) in [
        ("null_message_write_back_v1", V1),
        ("null_message_write_back_v2", V2),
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
