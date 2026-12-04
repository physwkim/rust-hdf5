//! An append session leaves the dense attribute storage of an object whose
//! attributes it did not change where the file has it: libhdf5 writes back
//! only the cache entries a change dirtied (`H5C__flush_single_entry`,
//! H5Centry.c:478-481 at eeba6ab8), and an object's attribute heap and
//! indexes are touched only by `H5A__dense_insert` and its kin
//! (H5Adense.c). Fixture from `fixtures/gen_clean_dense_attrs.py`, whose
//! expectations it checks against libhdf5 1.14.6 and 2.0.

pub mod common;

use std::path::PathBuf;

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/clean_dense_attrs.h5";

/// An Attribute Info message's heap, name index and creation-order index.
type Storage = (u64, u64, Option<u64>);

/// The header of each dense object and the storage it names.
const STORAGE: [(usize, Storage); 4] = [
    (48, (430, 576, None)),
    (1208, (4419, 1980, None)),
    (4096, (1778, 1924, Some(5159))),
    (6303, (1607, 6797, None)),
];

fn changed(label: &str, change: impl FnOnce(&H5File)) -> (PathBuf, Vec<u8>) {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_clean_dense_attrs_{label}_{}.h5",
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
    if let Some(h5dump) = common::h5_tool("h5dump") {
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

/// The heap, name index and creation-order index the Attribute Info message
/// of the version-2 header at `addr` names, looked for in chunk 0.
fn attr_info(b: &[u8], addr: usize) -> Storage {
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
        if kind == 0x15 {
            let fl = b[q + 1];
            let r = q + 2 + if fl & 1 != 0 { 2 } else { 0 };
            let corder = (fl & 2 != 0).then(|| word(b, r + 16, 8));
            return (word(b, r, 8), word(b, r + 8, 8), corder);
        }
        p = q + size;
    }
    panic!("no attribute info message at {addr}")
}

fn keeps_every_storage(after: &[u8]) {
    for (header, storage) in STORAGE {
        assert_eq!(attr_info(after, header), storage, "header {header}");
    }
}

#[test]
fn a_session_that_changes_nothing_leaves_dense_attributes_where_they_are() {
    let (path, after) = changed("same", |_| {});
    assert!(after == std::fs::read(FIXTURE).unwrap());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn an_attribute_made_elsewhere_leaves_every_dense_object_as_it_was() {
    let before = std::fs::read(FIXTURE).unwrap();
    let (path, after) = changed("elsewhere", |f| {
        f.root_group()
            .group("c")
            .unwrap()
            .set_attr_numeric("more", &2i64)
            .unwrap();
    });
    assert!(
        after[48..7429] == before[48..7429],
        "a dense object or its storage"
    );
    dumps(&path);
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.root_group().group("c").unwrap().attr_names().unwrap(),
        ["more", "only"]
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_link_into_a_dense_object_leaves_its_attribute_storage() {
    let before = std::fs::read(FIXTURE).unwrap();
    let (path, after) = changed("link", |f| {
        f.new_dataset::<i64>()
            .shape([2])
            .create("g/y")
            .unwrap()
            .write_raw(&[0i64, 1])
            .unwrap();
    });
    keeps_every_storage(&after);
    assert!(
        after[1339..before.len()] == before[1339..],
        "anything past g's header chunk"
    );
    dumps(&path);
    let file = H5File::open(&path).unwrap();
    let g = file.root_group().group("g").unwrap();
    assert_eq!(g.attr_names().unwrap().len(), 10);
    assert_eq!(g.link_names().unwrap(), ["x", "y"]);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn an_attribute_on_a_dense_object_reads_back_with_the_rest() {
    let (path, _) = changed("attrs", |f| {
        f.root_group()
            .group("g")
            .unwrap()
            .set_attr_numeric("zz", &5i64)
            .unwrap();
        f.root_group()
            .group("t")
            .unwrap()
            .set_attr_numeric("bnew", &1i64)
            .unwrap();
        f.dataset("d")
            .unwrap()
            .new_attr::<f64>()
            .shape(())
            .create("c10")
            .unwrap()
            .write_numeric(&10.0)
            .unwrap();
    });
    dumps(&path);
    let file = H5File::open(&path).unwrap();
    let g = file.root_group().group("g").unwrap();
    assert_eq!(g.attr_names().unwrap().len(), 11);
    assert_eq!(g.attr("zz").unwrap().read_numeric::<i64>().unwrap(), 5);
    let t = file.root_group().group("t").unwrap();
    let mut expect: Vec<String> = (0..10).map(|i| format!("b{i:02}")).collect();
    expect.push("bnew".into());
    assert_eq!(t.attr_names().unwrap(), expect);
    let d = file.dataset("d").unwrap();
    assert_eq!(d.attr("c10").unwrap().read_numeric::<f64>().unwrap(), 10.0);
    assert_eq!(d.attr("c03").unwrap().read_numeric::<f64>().unwrap(), 3.0);
    std::fs::remove_file(&path).unwrap();
}
