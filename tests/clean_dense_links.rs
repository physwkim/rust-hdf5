//! An append session leaves the dense link storage of a group whose links it
//! did not change where the file has it: libhdf5 writes back only the cache
//! entries a change dirtied (`H5C__flush_single_entry`, H5Centry.c:478-481
//! at eeba6ab8), and a group's fractal heap and name index are touched only
//! by `H5G__dense_insert` and `H5G__dense_remove` (H5Gdense.c:344, :1285).
//! Fixture from `fixtures/gen_clean_dense_links.py`, whose expectations it
//! checks against libhdf5 1.14.6 and 2.0.

mod common;

use std::path::PathBuf;

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/clean_dense_links.h5";

fn changed(label: &str, change: impl FnOnce(&H5File)) -> (PathBuf, Vec<u8>) {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_clean_dense_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    change(&file);
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    (path, bytes)
}

/// libhdf5's h5dump reads `path` whole.
fn dumps(path: &PathBuf) {
    if let Some(h5dump) = common::h5_tool("", "h5dump") {
        let out = std::process::Command::new(h5dump)
            .arg(path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn word(b: &[u8], at: usize, n: usize) -> u64 {
    let mut v = [0u8; 8];
    v[..n].copy_from_slice(&b[at..at + n]);
    u64::from_le_bytes(v)
}

/// The heap, name index and creation-order index the Link Info message of
/// the version-2 header at `addr` names.
fn link_info(b: &[u8], addr: usize) -> (u64, u64, Option<u64>) {
    assert_eq!(&b[addr..addr + 4], b"OHDR");
    let flags = b[addr + 5];
    let mut p = addr + 6;
    if flags & 0x20 != 0 {
        p += 16;
    }
    if flags & 0x10 != 0 {
        p += 4;
    }
    let width = 1usize << (flags & 3);
    let end = p + width + word(b, p, width) as usize;
    p += width;
    while p + 4 <= end - 4 {
        let (kind, size) = (b[p], word(b, p + 1, 2) as usize);
        let q = p + 4 + if flags & 0x04 != 0 { 2 } else { 0 };
        if kind == 0x02 {
            let fl = b[q + 1];
            let r = q + 2 + if fl & 1 != 0 { 8 } else { 0 };
            let corder = (fl & 2 != 0).then(|| word(b, r + 16, 8));
            return (word(b, r, 8), word(b, r + 8, 8), corder);
        }
        p = q + size;
    }
    panic!("no link info message at {addr}")
}

fn names(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{prefix}{i:02}")).collect()
}

#[test]
fn a_session_that_changes_nothing_leaves_dense_links_where_they_are() {
    let (path, after) = changed("same", |_| {});
    assert!(after == std::fs::read(FIXTURE).unwrap());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_link_made_elsewhere_leaves_every_dense_group_as_it_was() {
    let before = std::fs::read(FIXTURE).unwrap();
    let (path, after) = changed("elsewhere", |f| {
        f.new_dataset::<i64>()
            .shape([3])
            .create("c/new")
            .unwrap()
            .write_raw(&[0i64, 1, 2])
            .unwrap();
    });
    assert!(
        after[48..14852] == before[48..14852],
        "the root, g or t, or their dense storage"
    );
    dumps(&path);
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("c/new").unwrap().read_raw::<i64>().unwrap(),
        [0, 1, 2]
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn an_attribute_on_a_dense_group_leaves_its_link_storage() {
    let before = std::fs::read(FIXTURE).unwrap();
    let (path, after) = changed("attr", |f| {
        f.root_group()
            .group("g")
            .unwrap()
            .set_attr_numeric("q", &5i64)
            .unwrap();
    });
    assert_eq!(link_info(&after, 5800), (8343, 8489, None));
    assert!(after[8343..9925] == before[8343..9925], "g's dense storage");
    dumps(&path);
    let file = H5File::open(&path).unwrap();
    let g = file.root_group().group("g").unwrap();
    assert_eq!(g.attr_names().unwrap(), ["q"]);
    assert_eq!(g.link_names().unwrap(), names("x", 12));
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_link_into_a_dense_group_reads_back_with_the_rest() {
    let (path, _) = changed("into", |f| {
        f.new_dataset::<i64>()
            .shape([3])
            .create("g/new")
            .unwrap()
            .write_raw(&[0i64, 1, 2])
            .unwrap();
    });
    dumps(&path);
    let file = H5File::open(&path).unwrap();
    let mut expect = vec!["new".to_string()];
    expect.extend(names("x", 12));
    assert_eq!(
        file.root_group().group("g").unwrap().link_names().unwrap(),
        expect
    );
    assert_eq!(
        file.dataset("g/new").unwrap().read_raw::<i64>().unwrap(),
        [0, 1, 2]
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_link_out_of_a_dense_group_leaves_the_rest_in_creation_order() {
    let (path, _) = changed("out", |f| {
        f.delete_dataset("t/y05").unwrap();
    });
    dumps(&path);
    let file = H5File::open(&path).unwrap();
    let mut expect = names("y", 12);
    expect.remove(5);
    assert_eq!(
        file.root_group().group("t").unwrap().link_names().unwrap(),
        expect
    );
    std::fs::remove_file(&path).unwrap();
}

/// A SWMR close finalizes a second time over the headers `start_swmr`
/// published: a link made in between must reach the dense storage the
/// closing header names.
#[test]
fn a_link_into_a_dense_group_after_swmr_starts_is_kept() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_clean_dense_swmr_{}.h5",
        std::process::id()
    ));
    let mut w = rust_hdf5::swmr::SwmrFileWriter::create(&path).unwrap();
    w.create_group("/", "g").unwrap();
    for i in 0..10 {
        w.create_group("/g", &format!("c{i}")).unwrap();
    }
    w.start_swmr().unwrap();
    w.create_hard_link("/g", "alias", "/g/c0").unwrap();
    w.close().unwrap();
    dumps(&path);
    let file = H5File::open(&path).unwrap();
    let mut expect = vec!["alias".to_string()];
    expect.extend((0..10).map(|i| format!("c{i}")));
    assert_eq!(
        file.root_group().group("g").unwrap().link_names().unwrap(),
        expect
    );
    std::fs::remove_file(&path).unwrap();
}
