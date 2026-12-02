//! libhdf5 decodes the attribute messages a lookup by name passes on its way:
//! compact ones in header order ahead of each callback (H5Omessage.c:1163 at
//! eeba6ab8, for H5O__attr_open_by_name and H5O__attr_exists), dense ones
//! only where their name hash is the one sought (H5Abtree2.c:263). A message
//! that does not decode refuses the lookups that reach it and no others; the
//! count decodes none (H5Oattribute.c:1619), a listing decodes them all.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, Hdf5Error};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

#[derive(Debug, PartialEq)]
enum Lookup {
    Value(i32),
    Absent,
    Refused,
}

fn lookup(f: &H5File, ds: &str, attr: &str) -> Lookup {
    match f.dataset(ds).unwrap().attr(attr) {
        Ok(a) => Lookup::Value(a.read_numeric::<i32>().unwrap()),
        Err(Hdf5Error::NotFound(_)) => Lookup::Absent,
        Err(e) => {
            assert!(e.to_string().contains("version: 9"), "{ds}:{attr}: {e}");
            Lookup::Refused
        }
    }
}

#[test]
fn a_lookup_fails_only_where_it_reaches_an_undecodable_attribute() {
    use Lookup::*;
    let compact = [
        ("bad_first", Refused, Refused, 2),
        ("bad_last", Value(7), Refused, 2),
    ];
    let dense = [("dense", Value(7), Absent, 11)];
    for (stem, cases) in [
        ("attribute_beside_undecodable_v1", &compact[..]),
        ("attribute_beside_undecodable_v2", &compact[..]),
        ("attribute_beside_undecodable_v2", &dense[..]),
    ] {
        let f = H5File::open(fixture(stem)).unwrap();
        for (ds, good, nope, count) in cases {
            let at = format!("{stem} {ds}");
            assert_eq!(lookup(&f, ds, "good"), *good, "{at} good");
            assert_eq!(lookup(&f, ds, "nope"), *nope, "{at} nope");
            assert_eq!(lookup(&f, ds, "attr_bad"), Refused, "{at} attr_bad");
            let d = f.dataset(ds).unwrap();
            assert_eq!(
                d.attr_unreadable_reason("good").unwrap().is_some(),
                *good == Refused,
                "{at}"
            );
            assert!(d.attr_names().is_err(), "{at}");
            assert_eq!(d.header_attr_count().unwrap(), *count, "{at}");
            assert_eq!(d.read_raw::<i32>().unwrap(), [0, 1, 2, 3], "{at}");
        }
    }
}
