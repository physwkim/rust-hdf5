//! With the file open for writing, libhdf5 merges adjacent null messages of a
//! header chunk as it loads it, before counting the chunk's messages against
//! a version-1 prefix; read-only, it merges none (H5Ocache.c:1313-1323, :305).

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const COUNT: &str = "bad object header message count";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/null_message_merge.h5")
}

fn read(f: &H5File, name: &str) -> Result<Vec<i32>, String> {
    f.dataset(name)
        .and_then(|d| d.read_raw::<i32>())
        .map_err(|e| e.to_string())
}

#[test]
fn adjacent_nulls_merge_only_with_the_file_open_for_writing() {
    let cases = [
        ("merged", Err(COUNT), Ok(())),
        ("over", Err(COUNT), Err(COUNT)),
        (
            "shareable",
            Err("message of unshareable class flagged as shareable"),
            Ok(()),
        ),
        (
            "dontshare",
            Err("bad flag combination for message"),
            Err("bad flag combination for message"),
        ),
    ];

    let ro = H5File::open(fixture()).unwrap();
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_null_message_merge_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(), &path).unwrap();
    let rw = H5File::open_rw(&path).unwrap();

    for (name, read_only, read_write) in cases {
        for (mode, f, want) in [("ro", &ro, read_only), ("rw", &rw, read_write)] {
            match (read(f, name), want) {
                (Ok(v), Ok(())) => assert_eq!(v, [0, 1, 2, 3], "{name} {mode}"),
                (Err(e), Err(w)) => assert!(e.contains(w), "{name} {mode}: {e}"),
                (got, _) => panic!("{name} {mode}: want {want:?}, got {got:?}"),
            }
        }
    }
    rw.close().unwrap();
    std::fs::remove_file(&path).unwrap();
}
