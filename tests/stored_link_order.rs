//! A group whose header close rewrites keeps its links in the order the file
//! stores them, with new links after them: libhdf5's native iteration walks a
//! compact group's link messages in header order (`H5G__compact_build_table`
//! does not sort for `H5_ITER_NATIVE`, H5Glink.c:466-481 at eeba6ab8), and
//! `H5G_get_name_by_addr` names an object by the first path that walk meets.
//! Fixture from `fixtures/gen_stored_link_order.py`, whose expectations it
//! checks against libhdf5 1.14.6 and 2.0.

pub mod common;

use std::collections::VecDeque;
use std::path::PathBuf;

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/stored_link_order.h5";

fn changed(label: &str, change: impl FnOnce(&H5File)) -> (PathBuf, Vec<u8>) {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_stored_order_{label}_{}.h5",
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

/// A link message's name, creation order and, for a hard link, target.
struct Link {
    name: String,
    corder: Option<u64>,
    target: Option<u64>,
}

/// The link messages of the version-2 header at `addr`, in the order
/// libhdf5 loads them: chunk 0, then each continuation chunk as found.
fn links(b: &[u8], addr: usize) -> Vec<Link> {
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
    let size = word(b, p, width) as usize;
    p += width;
    let mut chunks = VecDeque::from([(p, p + size)]);
    let mut out = Vec::new();
    while let Some((mut p, end)) = chunks.pop_front() {
        while p + 4 <= end {
            let (kind, len) = (b[p], word(b, p + 1, 2) as usize);
            let q = p + 4 + if flags & 0x04 != 0 { 2 } else { 0 };
            match kind {
                0x10 => {
                    let (at, n) = (word(b, q, 8) as usize, word(b, q + 8, 8) as usize);
                    assert_eq!(&b[at..at + 4], b"OCHK");
                    chunks.push_back((at + 4, at + n - 4));
                }
                0x06 => {
                    let fl = b[q + 1];
                    let mut r = q + 2;
                    let class = if fl & 0x08 != 0 {
                        r += 1;
                        b[r - 1]
                    } else {
                        0
                    };
                    let corder = (fl & 0x04 != 0).then(|| {
                        r += 8;
                        word(b, r - 8, 8)
                    });
                    if fl & 0x10 != 0 {
                        r += 1;
                    }
                    let nw = 1usize << (fl & 3);
                    let n = word(b, r, nw) as usize;
                    r += nw;
                    let name = String::from_utf8(b[r..r + n].to_vec()).unwrap();
                    let target = (class == 0).then(|| word(b, r + n, 8));
                    out.push(Link {
                        name,
                        corder,
                        target,
                    });
                }
                _ => {}
            }
            p = q + len;
        }
    }
    out
}

fn root(b: &[u8]) -> usize {
    assert!(matches!(b[8], 2 | 3), "superblock version {}", b[8]);
    word(b, 36, 8) as usize
}

fn child(b: &[u8], name: &str) -> usize {
    links(b, root(b))
        .into_iter()
        .find(|l| l.name == name)
        .and_then(|l| l.target)
        .unwrap_or_else(|| panic!("no hard link '{name}' in the root")) as usize
}

fn names(links: &[Link]) -> Vec<&str> {
    links.iter().map(|l| l.name.as_str()).collect()
}

#[test]
fn a_rewritten_group_keeps_its_stored_order() {
    let (path, after) = changed("attr", |f| {
        f.root_group()
            .group("g")
            .unwrap()
            .set_attr_numeric("q", &1i64)
            .unwrap();
    });
    assert_eq!(
        names(&links(&after, child(&after, "g"))),
        ["zz", "aa", "mm"]
    );
    dumps(&path);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_new_link_goes_after_the_stored_ones() {
    let (path, after) = changed("add", |f| {
        f.create_group("g/bb").unwrap();
    });
    assert_eq!(
        names(&links(&after, child(&after, "g"))),
        ["zz", "aa", "mm", "bb"]
    );
    dumps(&path);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_new_link_does_not_take_a_deleted_ones_place() {
    let (path, after) = changed("del_add", |f| {
        f.delete_group("g/zz").unwrap();
        f.create_group("g/bb").unwrap();
    });
    assert_eq!(
        names(&links(&after, child(&after, "g"))),
        ["aa", "mm", "bb"]
    );
    dumps(&path);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_tracked_group_keeps_both_its_orders() {
    for (label, gone, expect) in [
        ("t_add", None, ["z", "y", "x", "w"].as_slice()),
        ("t_del_add", Some("t/y"), ["z", "x", "w"].as_slice()),
    ] {
        let (path, after) = changed(label, |f| {
            if let Some(gone) = gone {
                f.delete_group(gone).unwrap();
            }
            f.create_group("t/w").unwrap();
        });
        let t = links(&after, child(&after, "t"));
        assert_eq!(names(&t), expect, "{label}");
        let mut by_corder: Vec<&Link> = t.iter().collect();
        by_corder.sort_by_key(|l| l.corder.expect("a tracked link has an order"));
        let by_corder: Vec<&str> = by_corder.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(by_corder, expect, "{label}");
        dumps(&path);
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn a_rewritten_root_keeps_the_path_an_object_is_named_by() {
    let (path, after) = changed("root", |f| {
        f.root_group().set_attr_numeric("q", &1i64).unwrap();
    });
    assert_eq!(
        names(&links(&after, root(&after))),
        ["zz", "aa", "g", "t", "k"]
    );
    dumps(&path);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_group_of_mixed_links_keeps_its_stored_order() {
    const K: [&str; 6] = ["zz", "aa", "mm", "hh", "bb", "cc"];
    let (path, after) = changed("mixed_attr", |f| {
        f.root_group()
            .group("k")
            .unwrap()
            .set_attr_numeric("q", &1i64)
            .unwrap();
    });
    assert_eq!(names(&links(&after, child(&after, "k"))), K);
    dumps(&path);
    std::fs::remove_file(&path).unwrap();

    let (path, after) = changed("mixed_add", |f| {
        f.new_dataset::<i64>()
            .shape([2])
            .create("k/dd")
            .unwrap()
            .write_raw(&[0i64, 1])
            .unwrap();
    });
    let mut expect = K.to_vec();
    expect.push("dd");
    assert_eq!(names(&links(&after, child(&after, "k"))), expect);
    dumps(&path);
    std::fs::remove_file(&path).unwrap();
}
