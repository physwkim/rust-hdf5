//! A symbol-table node with an entry whose name or value does not read is
//! met only by the lookups whose binary search probes that entry, or finds
//! it: `H5G__node_found` fails there (H5Gnode.c:480-490 at eeba6ab8) and
//! finds or rejects every other name as in a whole node. The group's
//! listing fails. Fixture from `fixtures/gen_snod_entries.py`.

use rust_hdf5::{H5File, Hdf5Error};

const FILE: &str = "tests/fixtures/snod_entries.h5";

#[derive(Debug, PartialEq)]
enum Lookup {
    Found,
    Absent,
    Unread,
}

fn lookup(file: &H5File, group: &str, leaf: &str) -> Lookup {
    match file.root_group().group(group).unwrap().link_class(leaf) {
        Ok(_) => Lookup::Found,
        Err(Hdf5Error::NotFound(_)) => Lookup::Absent,
        Err(Hdf5Error::Unsupported(why)) => {
            assert!(why.contains("cannot be read whole"), "{why}");
            Lookup::Unread
        }
        Err(other) => panic!("{group}/{leaf}: {other:?}"),
    }
}

#[test]
fn a_lookup_fails_only_where_its_search_meets_the_entry() {
    use Lookup::*;
    let file = H5File::open(FILE).unwrap();
    // What libhdf5 1.14.6 and 2.0 both answer: in "name" the first probe of
    // three entries is the bad one; in "path" only a search that passes n6
    // probes n7; a name past a node's last key is routed to no node.
    let cases: &[(&str, &[(&str, Lookup)])] = &[
        (
            "name",
            &[
                ("a", Unread),
                ("b", Unread),
                ("c", Unread),
                ("0", Unread),
                ("a0", Unread),
                ("bb", Unread),
                ("zz", Absent),
            ],
        ),
        (
            "path",
            &[
                ("n0", Found),
                ("n3", Found),
                ("n5", Found),
                ("n6", Found),
                ("n7", Unread),
                ("n65", Unread),
                ("n45", Absent),
                ("n75", Absent),
                ("m", Absent),
                ("zz", Absent),
            ],
        ),
        (
            "value",
            &[
                ("s0", Found),
                ("s1", Unread),
                ("s2", Found),
                ("s15", Absent),
                ("zz", Absent),
            ],
        ),
    ];
    for (group, names) in cases {
        let listing = file.root_group().group(group).unwrap().link_names();
        assert!(
            matches!(listing, Err(Hdf5Error::Unsupported(_))),
            "{group}: {listing:?}"
        );
        for (leaf, want) in names.iter() {
            assert_eq!(lookup(&file, group, leaf), *want, "{group}/{leaf}");
        }
    }
    for i in 0..7 {
        let ds = file.dataset(&format!("path/n{i}")).unwrap();
        assert_eq!(ds.read_raw::<i64>().unwrap().len(), i + 1);
    }
    let a = file.dataset("name/a").map(|_| ());
    assert!(matches!(a, Err(Hdf5Error::Unsupported(_))), "{a:?}");
}
