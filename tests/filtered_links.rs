//! Groups libhdf5 created with a filter pipeline in their gcpl keep their dense
//! links in a filtered fractal heap (`H5G__dense_create`): direct blocks and
//! huge objects are stored deflated, with their stored sizes and filter masks
//! in the parent block or the heap header (`tests/fixtures/gen_filtered_links.c`).
#![cfg(feature = "deflate")]

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::{H5File, LinkClass};

const FIXTURE: &[u8] = include_bytes!("fixtures/filtered_links.h5");

const TEST_PYTHONS: [&str; 2] = [
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
];

fn python() -> Option<String> {
    match std::env::var("RUST_HDF5_TEST_PYTHON") {
        Ok(p) => Some(p),
        Err(_) => TEST_PYTHONS
            .iter()
            .find(|p| Path::new(p).exists())
            .map(|p| p.to_string()),
    }
}

fn fixture_copy(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_filtered_links_{label}_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("f.h5");
    std::fs::write(&path, FIXTURE).unwrap();
    path
}

fn items(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("item_{i:03}")).collect()
}

fn long_target() -> String {
    format!("/{}", "a".repeat(4999))
}

fn assert_fixture_links(f: &H5File, rows: &[String]) {
    let root = f.root_group();
    assert_eq!(
        root.group("one_block").unwrap().link_names().unwrap(),
        items(9)
    );
    assert_eq!(&root.group("rows").unwrap().link_names().unwrap(), rows);
    for (path, value) in [("one_block/item_004", 4), ("rows/item_039", 39)] {
        assert_eq!(f.dataset(path).unwrap().read_raw::<i32>().unwrap(), [value]);
    }
    let huge = root.group("huge").unwrap();
    assert_eq!(huge.link_names().unwrap().len(), 9);
    assert_eq!(
        huge.link_class("long").unwrap(),
        LinkClass::Soft {
            path: long_target()
        }
    );
}

#[test]
fn links_in_filtered_dense_storage_read() {
    let path = fixture_copy("read");
    assert_fixture_links(&H5File::open(&path).unwrap(), &items(40));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn a_read_write_session_keeps_filtered_groups_readable() {
    let path = fixture_copy("rw");
    {
        let f = H5File::open_rw(&path).unwrap();
        f.root_group()
            .group("rows")
            .unwrap()
            .new_dataset::<i32>()
            .shape([1])
            .create("item_040")
            .unwrap()
            .write_raw(&[40])
            .unwrap();
        f.close().unwrap();
    }
    assert_fixture_links(&H5File::open(&path).unwrap(), &items(41));

    if let Some(py) = python() {
        if let Some(h5dump) = common::h5_tool(&py, "h5dump") {
            let out = std::process::Command::new(h5dump)
                .args(["-H", path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let script = format!(
            "import h5py\nf = h5py.File(r'{}', 'r')\n\
             assert sorted(f['rows']) == ['item_%03d' % i for i in range(41)]\n\
             assert f['rows/item_040'][0] == 40\n\
             assert f['huge'].get('long', getlink=True).path == '/' + 'a' * 4999\n",
            path.display()
        );
        let out = std::process::Command::new(&py)
            .args(["-c", &script])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
