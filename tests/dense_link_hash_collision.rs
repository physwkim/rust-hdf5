//! Two dense link names with one hash, one of them undecodable: libhdf5
//! finds a name by bisecting the name index's leaf (`H5B2__locate_record`)
//! and reads a record's heap object only on a hash match, so the lookup of
//! the decodable collider fails exactly when the bisection compares the
//! other one first. Measured under libhdf5 1.14.6 and 2.0.0 over the 48
//! layouts of `fixtures/gen_dense_link_hash_collision.py`, whose `.txt`
//! carries each answer.

use rust_hdf5::{H5File, Hdf5Error, LinkClass};

#[test]
fn a_link_lookup_fails_where_the_bisection_compares_the_undecodable_collider() {
    let file = H5File::open("tests/fixtures/dense_link_hash_collision.h5").unwrap();
    let plan = std::fs::read_to_string("tests/fixtures/dense_link_hash_collision.txt").unwrap();
    let mut fails = 0;
    for line in plan.lines() {
        let [name, target, want, _] = line.split(' ').collect::<Vec<_>>()[..] else {
            panic!("{line}")
        };
        let bad = if target == "c498043" {
            "c978992"
        } else {
            "c498043"
        };
        let group = file.root_group().group(name).unwrap();
        let filler = if name.starts_with("n0_") { "g0" } else { "f00" };
        assert!(matches!(
            group.link_class(filler),
            Ok(LinkClass::Soft { .. })
        ));
        let through = file.dataset(&format!("{name}/{target}")).map(|_| ());
        match (want, group.link_class(target), through) {
            ("found", Ok(LinkClass::Soft { .. }), Err(Hdf5Error::DanglingLink { .. })) => {}
            ("fails", Err(Hdf5Error::Unsupported(_)), Err(Hdf5Error::Unsupported(_))) => fails += 1,
            (_, got, through) => panic!("{name} {target}: want {want}, got {got:?}, {through:?}"),
        }
        let bad = group.link_class(bad);
        assert!(
            matches!(bad, Err(Hdf5Error::Unsupported(_))),
            "{name}: {bad:?}"
        );
    }
    assert_eq!(fails, 24);
}
