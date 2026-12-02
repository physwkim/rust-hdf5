//! Two dense attribute names with one hash, one of them undecodable: libhdf5
//! finds a name by bisecting the name index's leaf (`H5B2__locate_record`)
//! and reads a record's heap object only on a hash match, so the lookup of
//! the decodable collider fails exactly when the bisection compares the
//! other one first. Measured under libhdf5 1.14.6 and 2.0.0 over the 48
//! layouts of `fixtures/gen_dense_attr_hash_collision.py`, whose `.txt`
//! carries each answer.

use rust_hdf5::{H5File, Hdf5Error};

const FILE: &str = "tests/fixtures/dense_attr_hash_collision.h5";
const PLAN: &str = "tests/fixtures/dense_attr_hash_collision.txt";

#[test]
fn a_lookup_fails_where_the_bisection_compares_the_undecodable_collider() {
    let file = H5File::open(FILE).unwrap();
    let plan = std::fs::read_to_string(PLAN).unwrap();
    let mut fails = 0;
    for line in plan.lines() {
        let [ds, target, want, count] = line.split(' ').collect::<Vec<_>>()[..] else {
            panic!("{line}")
        };
        let bad = if target == "c498043" {
            "c978992"
        } else {
            "c498043"
        };
        let d = file.dataset(ds).unwrap();
        assert_eq!(
            d.header_attr_count().unwrap(),
            count.parse().unwrap(),
            "{ds}"
        );
        let filler = if ds.starts_with("n0_") { "g0" } else { "f00" };
        assert_eq!(d.attr(filler).unwrap().read_numeric::<i32>().unwrap(), 7);
        let found = d.attr(target).map(|a| a.read_numeric::<i32>().unwrap());
        match (want, found) {
            ("read", Ok(7)) => {}
            ("fails", Err(Hdf5Error::Unsupported(_))) => fails += 1,
            (_, found) => panic!("{ds} {target}: want {want}, got {found:?}"),
        }
        let bad = d.attr(bad).map(|a| a.name().to_string());
        assert!(
            matches!(bad, Err(Hdf5Error::Unsupported(_))),
            "{ds}: {bad:?}"
        );
    }
    assert_eq!(fails, 24);
}
