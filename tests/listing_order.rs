//! Every listing follows the group's index, whether or not what a link names
//! opens: creation order where the group tracks it, name order otherwise,
//! as h5py iterates a group; the file listings visit depth first in that
//! order, as `H5Lvisit` with `H5_INDEX_CRT_ORDER` does. Each group holds a
//! dataset "d" libhdf5 refuses to open. Fixtures from
//! `fixtures/gen_listing_order.py`; the orders are what libhdf5 1.14.6 and
//! 2.0 list.

use rust_hdf5::swmr::SwmrFileReader;
use rust_hdf5::H5File;

const LATEST: &str = "tests/fixtures/listing_order.h5";
const STAB: &str = "tests/fixtures/listing_order_stab.h5";

const BY_NAME: [&str; 6] = ["b", "c", "d", "ok", "s", "t"];
const CREATED: [&str; 6] = ["ok", "d", "s", "t", "c", "b"];
const BY_NAME_18: [&str; 18] = [
    "b", "c", "d", "f00", "f01", "f02", "f03", "f04", "f05", "f06", "f07", "f08", "f09", "f10",
    "f11", "ok", "s", "t",
];
const CREATED_18: [&str; 18] = [
    "ok", "f07", "f03", "d", "f11", "f00", "s", "f09", "f05", "t", "f01", "f10", "c", "f02", "f08",
    "b", "f04", "f06",
];

/// Each fixture's groups, in root order, with their links in listing order.
fn groups(path: &str) -> Vec<(&'static str, &'static [&'static str])> {
    if path == LATEST {
        vec![
            ("compact", &BY_NAME),
            ("compact_t", &CREATED),
            ("dense", &BY_NAME_18),
            ("dense_t", &CREATED_18),
            ("dense_tn", &CREATED_18),
        ]
    } else {
        vec![("stab", &BY_NAME_18), ("tracked", &CREATED)]
    }
}

fn is_dataset(name: &str) -> bool {
    !["c", "s", "t"].contains(&name)
}

/// The file listings: datasets, groups and committed datatypes, depth first.
fn visit(path: &str) -> (Vec<String>, Vec<String>, Vec<String>) {
    let (mut datasets, mut groups_seen, mut types) = (vec![], vec![], vec![]);
    for (g, links) in groups(path) {
        groups_seen.push(g.to_string());
        for &l in links {
            if is_dataset(l) {
                datasets.push(format!("{g}/{l}"));
            } else if l == "c" {
                groups_seen.push(format!("{g}/c"));
                datasets.push(format!("{g}/c/x"));
            } else if l == "t" {
                types.push(format!("{g}/t"));
            }
        }
    }
    (datasets, groups_seen, types)
}

fn check(file: &H5File, path: &str) {
    let root = file.root_group();
    let names: Vec<&str> = groups(path).iter().map(|(g, _)| *g).collect();
    assert_eq!(root.link_names().unwrap(), names, "{path}");
    assert_eq!(root.group_names().unwrap(), names, "{path}");
    for (g, links) in groups(path) {
        let group = root.group(g).unwrap();
        assert_eq!(group.link_names().unwrap(), links, "{g}");
        let datasets: Vec<&str> = links.iter().copied().filter(|l| is_dataset(l)).collect();
        assert_eq!(group.dataset_names().unwrap(), datasets, "{g}");
        assert_eq!(group.group_names().unwrap(), ["c"], "{g}");
        assert_eq!(group.named_datatype_names().unwrap(), ["t"], "{g}");
        assert!(file.dataset(&format!("{g}/d")).is_err(), "{g}/d opened");
    }
    let (datasets, _, types) = visit(path);
    assert_eq!(file.dataset_names().unwrap(), datasets, "{path}");
    assert_eq!(file.named_datatype_names().unwrap(), types, "{path}");
}

#[test]
fn listings_follow_the_index_in_read_mode() {
    for path in [LATEST, STAB] {
        check(&H5File::open(path).unwrap(), path);
        let swmr = SwmrFileReader::open(path).unwrap();
        let (datasets, groups_seen, _) = visit(path);
        assert_eq!(swmr.dataset_names().unwrap(), datasets, "{path}");
        assert_eq!(swmr.group_paths().unwrap(), groups_seen, "{path}");
    }
}

#[test]
fn listings_follow_the_index_in_write_mode() {
    for path in [LATEST, STAB] {
        let copy = std::env::temp_dir().join(format!(
            "rust_hdf5_listing_order_{}_{}",
            std::process::id(),
            path.rsplit('/').next().unwrap()
        ));
        std::fs::copy(path, &copy).unwrap();
        let file = H5File::open_rw(&copy).unwrap();
        check(&file, path);
        drop(file);
        let _ = std::fs::remove_file(&copy);
    }
}
