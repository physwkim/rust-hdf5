//! Freeing a committed datatype releases what its attributes hold, as
//! freeing a dataset or group does: `H5O__delete_mesg` (H5Omessage.c:1914 at
//! eeba6ab8) lets go of each type an attribute shares (`H5O__attr_delete`,
//! H5Oattr.c:568) and of dense storage (`H5O__ainfo_delete`, H5Oainfo.c:327),
//! so one type's free can free the next. libhdf5 1.14.6 and 2.0 leave "t"
//! with 2 links. Fixtures from `fixtures/gen_type_free.py`.

pub mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const FIXTURES: [&str; 2] = [
    "tests/fixtures/type_free.h5",
    "tests/fixtures/type_free_v1.h5",
];

fn copy(fixture: &str, label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_type_free_{label}_{}_{}",
        std::process::id(),
        fixture.rsplit('/').next().unwrap()
    ));
    std::fs::copy(fixture, &path).unwrap();
    path
}

/// The link count libhdf5's h5ls reads for `name`.
fn links(path: &Path, name: &str) -> Option<String> {
    let h5ls = common::h5_tool("h5ls")?;
    let out = std::process::Command::new(h5ls)
        .arg("-v")
        .arg(format!("{}/{name}", path.display()))
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{name}: {text}");
    let count = text.lines().find_map(|l| l.trim().strip_prefix("Links:"));
    let count = count.unwrap_or_else(|| panic!("{name}: {text}"));
    Some(count.trim().to_string())
}

/// A session on a copy of `fixture` deleting `names`: the copy, the free
/// space it tracks and its length.
fn delete(fixture: &str, label: &str, names: &[&str]) -> (PathBuf, u64, u64) {
    let path = copy(fixture, label);
    let f = H5File::open_rw(&path).unwrap();
    for name in names {
        f.delete_link(name).unwrap();
    }
    f.close().unwrap();
    let free = H5File::open(&path).unwrap().tracked_free_space().unwrap();
    let len = std::fs::metadata(&path).unwrap().len();
    (path, free, len)
}

#[test]
fn freeing_a_type_lets_go_of_what_its_attributes_share() {
    for fixture in FIXTURES {
        let (path, ..) = delete(fixture, "rc", &["tt", "tv"]);
        let f = H5File::open(&path).unwrap();
        assert!(f.named_datatype("tt").is_err(), "{fixture}");
        assert_eq!(
            f.named_datatype("t")
                .unwrap()
                .attr("a")
                .unwrap()
                .read_numeric::<i32>()
                .unwrap(),
            3
        );
        assert_eq!(f.dataset("d").unwrap().read_raw::<i32>().unwrap(), [1, 2]);
        drop(f);
        if let Some(count) = links(&path, "t") {
            assert_eq!(count, "2", "{fixture}");
        }
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn freeing_a_type_frees_its_heap_strings_and_dense_storage() {
    let fixture = FIXTURES[0];
    let (kept, free_kept, len_kept) = delete(fixture, "keep", &[]);
    let (gone, free_gone, len_gone) = delete(fixture, "free", &["tt", "tv"]);
    // What the delete gives back, tracked as free or cut off the end of the
    // file, covers "s"'s 4096-byte global heap collection and "tv"'s dense
    // storage: heap header (146), direct block (1024), name index header (38)
    // and leaf (512).
    let released = (free_gone - free_kept) + (len_kept - len_gone);
    assert!(released >= 4096 + 146 + 1024 + 38 + 512, "{released}");
    std::fs::remove_file(&kept).unwrap();
    std::fs::remove_file(&gone).unwrap();
}
