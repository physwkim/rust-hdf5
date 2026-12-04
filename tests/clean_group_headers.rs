//! An append session leaves a group header and a symbol table it did not
//! change where the file has them: libhdf5 writes back only the cache entries
//! a change dirtied (`H5C__flush_single_entry`, H5Centry.c:478-481 at
//! eeba6ab8) and changes a table only through `H5G__stab_insert` and
//! `H5G__stab_remove` (H5Gstab.c:278, :310). Fixtures from
//! `fixtures/gen_clean_group_headers.py`, whose expectations it checks
//! against libhdf5 1.14.6 and 2.0.

pub mod common;

use std::path::PathBuf;

use rust_hdf5::H5File;

fn copied(fixture: &str, label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_clean_group_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(format!("tests/fixtures/{fixture}"), &path).unwrap();
    path
}

fn changed(fixture: &str, label: &str, change: impl FnOnce(&H5File)) -> (PathBuf, Vec<u8>) {
    let path = copied(fixture, label);
    let file = H5File::open_rw(&path).unwrap();
    change(&file);
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    (path, bytes)
}

/// libhdf5's h5dump reads `path` whole, or the objects `args` names.
fn dumps(path: &PathBuf, args: &[&str]) {
    if let Some(h5dump) = common::h5_tool("h5dump") {
        let out = std::process::Command::new(h5dump)
            .args(args)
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

/// A symbol table entry's scratch pad: cache type, cached B-tree, cached heap.
type Cache = (u64, u64, u64);

/// The root's symbol table as the superblock names it, and each entry of
/// its one SNOD by name.
fn root_entries(b: &[u8]) -> ((u64, u64), Vec<(String, Cache)>) {
    let (btree, heap) = (word(b, 80, 8) as usize, word(b, 88, 8) as usize);
    let data = word(b, heap + 24, 8) as usize;
    assert_eq!(&b[btree..btree + 4], b"TREE");
    assert_eq!(word(b, btree + 6, 2), 1);
    let snod = word(b, btree + 32, 8) as usize;
    let entries = (0..word(b, snod + 6, 2) as usize)
        .map(|i| {
            let e = snod + 8 + 40 * i;
            let name = &b[data + word(b, e, 8) as usize..];
            let name = &name[..name.iter().position(|&c| c == 0).unwrap()];
            (
                String::from_utf8(name.to_vec()).unwrap(),
                (word(b, e + 16, 4), word(b, e + 24, 8), word(b, e + 32, 8)),
            )
        })
        .collect();
    ((btree as u64, heap as u64), entries)
}

fn entry(b: &[u8], name: &str) -> Cache {
    root_entries(b)
        .1
        .into_iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no root entry '{name}'"))
        .1
}

#[test]
fn a_session_that_changes_nothing_leaves_every_group_where_it_was() {
    for name in [
        "clean_groups.h5",
        "clean_attrs.h5",
        "clean_deleted.h5",
        "clean_ctype.h5",
        "clean_torder.h5",
        "stab_kept_child.h5",
        "unread_links_stab.h5",
    ] {
        let (path, bytes) = changed(name, &format!("same_{name}"), |_| {});
        assert!(
            bytes == std::fs::read(format!("tests/fixtures/{name}")).unwrap(),
            "{name}"
        );
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn a_link_made_below_a_group_leaves_the_tables_above_it() {
    let before = std::fs::read("tests/fixtures/stab_groups.h5").unwrap();
    let (path, after) = changed("stab_groups.h5", "below", |f| {
        f.new_dataset::<i64>()
            .shape([50])
            .create("g/e")
            .unwrap()
            .write_raw(&(0..50).collect::<Vec<i64>>())
            .unwrap();
    });
    assert_eq!(root_entries(&after).0, (136, 680));
    assert!(
        after[96..840] == before[96..840],
        "root header, table or g's header"
    );
    assert_eq!(entry(&after, "g"), (1, 840, 1384));
    dumps(&path, &[]);
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("g/e").unwrap().read_raw::<i64>().unwrap(),
        (0..50).collect::<Vec<i64>>()
    );
    assert_eq!(
        file.root_group().group("g").unwrap().link_names().unwrap(),
        ["e", "x"]
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn converting_a_group_to_link_messages_leaves_its_parent_table() {
    let before = std::fs::read("tests/fixtures/stab_groups.h5").unwrap();
    let (path, after) = changed("stab_groups.h5", "converted", |f| {
        f.root_group()
            .group("g")
            .unwrap()
            .create_external_link("e", "stab_plain.h5", "/d")
            .unwrap();
    });
    assert_eq!(after.len(), 5568);
    assert!(after[96..800] == before[96..800], "root header or table");
    assert_eq!(entry(&after, "g"), (1, 840, 1384));
    dumps(&path, &["-g", "/g"]);
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.root_group().group("g").unwrap().link_names().unwrap(),
        ["e", "x"]
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn deleting_a_group_rewrites_its_parent_table_over_its_own_blocks() {
    let (path, after) = changed("stab_groups.h5", "deleted", |f| {
        f.delete_group("h").unwrap();
    });
    assert_eq!(after.len(), 5456);
    let (stab, entries) = root_entries(&after);
    assert_eq!(stab, (136, 680));
    assert_eq!(
        entries.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        ["d", "g"]
    );
    assert_eq!(entry(&after, "g"), (1, 840, 1384));
    dumps(&path, &[]);
    let file = H5File::open(&path).unwrap();
    assert_eq!(file.root_group().link_names().unwrap(), ["d", "g"]);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_link_beside_a_kept_group_leaves_the_table_its_entry_caches() {
    let (path, after) = changed("stab_kept_child.h5", "beside_kept", |f| {
        f.new_dataset::<i64>()
            .shape([50])
            .create("e")
            .unwrap()
            .write_raw(&(0..50).collect::<Vec<i64>>())
            .unwrap();
    });
    assert_eq!(entry(&after, "k"), (1, 1440, 4096));
    assert_eq!(root_entries(&after).0, (136, 680));
    dumps(&path, &["-d", "/e"]);
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("e").unwrap().read_raw::<i64>().unwrap(),
        (0..50).collect::<Vec<i64>>()
    );
    std::fs::remove_file(&path).unwrap();
}
