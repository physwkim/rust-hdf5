//! A group whose link storage does not read is opened, as libhdf5 opens it,
//! and fails only its listing and the lookups that reach the part that did
//! not read. Fixtures from `fixtures/gen_unread_links.py`.

use rust_hdf5::{H5File, Hdf5Error};

const STAB: &str = "tests/fixtures/unread_links_stab.h5";
const COMPACT: &str = "tests/fixtures/unread_links_compact.h5";
const ROOT: &str = "tests/fixtures/unread_links_root.h5";
const EXT: &str = "tests/fixtures/unread_links_ext.h5";

enum Lookup {
    Found,
    Absent,
    Unread,
}

fn lookup(file: &H5File, path: &str) -> Lookup {
    let (dir, leaf) = path.rsplit_once('/').unwrap_or(("", path));
    let class = match dir {
        "" => file.root_group().link_class(leaf),
        dir => file.root_group().group(dir).unwrap().link_class(leaf),
    };
    let open = file.dataset(path).map(|_| ());
    match (class, open) {
        (Ok(_), Ok(())) => Lookup::Found,
        (Err(Hdf5Error::NotFound(_)), Err(Hdf5Error::NotFound(_))) => Lookup::Absent,
        (Err(Hdf5Error::Unsupported(a)), Err(Hdf5Error::Unsupported(b))) => {
            assert!(a.contains("cannot be read whole"), "{a}");
            assert_eq!(a, b);
            Lookup::Unread
        }
        (class, open) => panic!("{path}: link_class {class:?}, dataset {open:?}"),
    }
}

#[test]
fn a_group_whose_links_do_not_read_opens_and_fails_its_listing() {
    for (path, groups) in [
        (STAB, &["heap", "snod"][..]),
        (COMPACT, &["compact", "dense"][..]),
    ] {
        let file = H5File::open(path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read_raw::<i64>().unwrap(),
            [0, 1, 2, 3]
        );
        let good = file.root_group().group("good").unwrap();
        assert_eq!(good.link_names().unwrap(), ["in0", "in1"]);
        for name in groups {
            let group = file.root_group().group(name).unwrap();
            for listing in [
                group.link_names(),
                group.dataset_names(),
                group.group_names(),
                group.named_datatype_names(),
            ] {
                match listing {
                    Err(Hdf5Error::Unsupported(why)) => {
                        assert!(why.starts_with(&format!("links of '/{name}'")), "{why}")
                    }
                    other => panic!("{path} {name}: {other:?}"),
                }
            }
        }
    }
    let root = H5File::open(ROOT).unwrap().root_group();
    assert!(matches!(root.link_names(), Err(Hdf5Error::Unsupported(_))));
}

#[test]
fn a_lookup_fails_only_where_it_reaches_what_did_not_read() {
    let stab = H5File::open(STAB).unwrap();
    let compact = H5File::open(COMPACT).unwrap();
    let root = H5File::open(ROOT).unwrap();
    for (file, path, want) in [
        (&stab, "good/in1", Lookup::Found),
        (&stab, "heap/in0", Lookup::Unread),
        (&stab, "heap/zz", Lookup::Unread),
        // The second of four symbol-table nodes holds n04..n07, so it is
        // what a lookup of a name in (n03, n07] reads.
        (&stab, "snod/n03", Lookup::Found),
        (&stab, "snod/n035", Lookup::Unread),
        (&stab, "snod/n04", Lookup::Unread),
        (&stab, "snod/n07", Lookup::Unread),
        (&stab, "snod/n075", Lookup::Absent),
        (&stab, "snod/n08", Lookup::Found),
        (&stab, "snod/n19", Lookup::Found),
        (&stab, "snod/zz", Lookup::Absent),
        // A compact group is scanned in message order up to the name.
        (&compact, "compact/in0", Lookup::Found),
        (&compact, "compact/in1", Lookup::Unread),
        (&compact, "compact/zz", Lookup::Unread),
        (&compact, "dense/in0", Lookup::Unread),
        (&root, "d", Lookup::Unread),
        (&root, "g", Lookup::Unread),
    ] {
        let got = lookup(file, path);
        assert!(
            std::mem::discriminant(&got) == std::mem::discriminant(&want),
            "{path}"
        );
    }
    assert!(matches!(
        stab.root_group().group("snod/n04"),
        Err(Hdf5Error::Unsupported(_))
    ));
}

#[test]
fn an_external_link_into_such_a_file_reaches_what_did_read() {
    let file = H5File::open(EXT).unwrap();
    assert_eq!(
        file.dataset("e").unwrap().read_raw::<i64>().unwrap(),
        [0, 1, 2, 3]
    );
    assert_eq!(
        file.dataset("eg/in1").unwrap().read_raw::<i64>().unwrap(),
        [0, 1]
    );
}
