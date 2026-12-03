//! A symbol-table group is searched as `H5B_find` searches its B-tree: a
//! key that does not read compares as less than the name and a key that
//! misdirects leads to the wrong node, so the names past it are absent
//! though listed; a node that does not read fails the names it is asked
//! for; a reference search stops at the first listed name its lookup does
//! not find. Fixtures and libhdf5's answers from `fixtures/gen_btree_keys.py`.

use rust_hdf5::{H5File, Hdf5Error};

const KEYS: &str = "tests/fixtures/btree_keys.h5";
const VISIT: &str = "tests/fixtures/btree_keys_visit.h5";

#[derive(Debug, PartialEq)]
enum Lookup {
    Found,
    Absent,
    Unread,
}

fn lookup(file: &H5File, group: &str, name: &str) -> Lookup {
    let class = file.root_group().group(group).unwrap().link_class(name);
    let open = file.dataset(&format!("{group}/{name}")).map(|_| ());
    match (class, open) {
        (Ok(_), Ok(())) => Lookup::Found,
        (Err(Hdf5Error::NotFound(_)), Err(Hdf5Error::NotFound(_))) => Lookup::Absent,
        (Err(Hdf5Error::Unsupported(a)), Err(Hdf5Error::Unsupported(b))) => {
            assert!(a.contains("cannot be read whole"), "{a}");
            assert_eq!(a, b);
            Lookup::Unread
        }
        (class, open) => panic!("{group}/{name}: link_class {class:?}, dataset {open:?}"),
    }
}

/// Each group, how many names it holds, and the names (by number) libhdf5
/// 1.14.6 and 2.0 do not find or fail to look up.
const GROUPS: [(&str, usize, std::ops::RangeInclusive<usize>, Lookup); 4] = [
    ("k", 24, 4..=23, Lookup::Absent),
    ("w", 24, 8..=11, Lookup::Absent),
    ("deep_k", 300, 164..=223, Lookup::Absent),
    ("deep_n", 300, 224..=299, Lookup::Unread),
];

fn name(group: &str, i: usize) -> String {
    if group.len() == 1 {
        format!("n{i:02}")
    } else {
        format!("n{i:03}")
    }
}

fn work_copy(fixture: &str, tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_btree_keys_{tag}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture, &path).unwrap();
    path
}

fn assert_answers(file: &H5File) {
    for (group, count, odd, want) in &GROUPS {
        for i in 0..*count {
            let name = name(group, i);
            let got = lookup(file, group, &name);
            if odd.contains(&i) {
                assert_eq!(&got, want, "{group}/{name}");
            } else {
                assert_eq!(got, Lookup::Found, "{group}/{name}");
            }
        }
        let g = file.root_group().group(group).unwrap();
        let names: Vec<String> = (0..*count).map(|i| name(group, i)).collect();
        match *want {
            // Every name is listed, and a listing that tells each link's
            // kind looks it up, as `H5Ovisit` does.
            Lookup::Absent => {
                assert_eq!(g.link_names().unwrap(), names, "{group}");
                assert!(g.dataset_names().is_err(), "{group}");
            }
            _ => {
                assert!(g.link_names().is_err(), "{group}");
                assert!(g.dataset_names().is_err(), "{group}");
            }
        }
    }
    assert!(file.dataset_names().is_err());
}

#[test]
fn a_symbol_table_lookup_goes_where_its_btree_search_goes() {
    assert_answers(&H5File::open(KEYS).unwrap());
}

#[test]
fn a_write_session_looks_up_as_a_read_only_open_does() {
    let path = work_copy(KEYS, "rw");
    let file = H5File::open_rw(&path).unwrap();
    assert_answers(&file);
    file.close().unwrap();
    std::fs::remove_file(&path).ok();
}

/// A file visit looks up every hard link it lists (`H5G__visit_cb`), so a
/// listed name the search does not find fails it.
#[test]
fn a_file_listing_fails_at_a_listed_name_its_lookup_does_not_find() {
    let file = H5File::open(VISIT).unwrap();
    assert_eq!(file.dataset("x").unwrap().read_raw::<i64>().unwrap(), [0]);
    assert!(file.dataset_names().is_err());
    assert!(file
        .root_group()
        .group("w")
        .unwrap()
        .dataset_names()
        .is_err());
    let path = work_copy(VISIT, "visit_rw");
    let rw = H5File::open_rw(&path).unwrap();
    assert!(rw.dataset_names().is_err());
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}

/// The search for a reference's name visits the file as a listing does and
/// fails at the same name, so a target it would reach only past that name
/// is not named (`H5G_get_name_by_addr`, H5Gname.c:1115 at eeba6ab8).
#[test]
fn a_reference_search_stops_at_a_listed_name_its_lookup_does_not_find() {
    let file = H5File::open(VISIT).unwrap();
    let refs = file
        .root_group()
        .attr("refs")
        .unwrap()
        .read_references()
        .unwrap();
    let names: Vec<Option<&str>> = refs
        .iter()
        .map(|r| match r.target_path().unwrap() {
            rust_hdf5::TargetPath::Named(path) => Some(path.as_str()),
            rust_hdf5::TargetPath::SearchFailed(_) => None,
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(names, [Some("/w/n05"), Some("/w/n07"), None, None, None]);
}
