//! A time, complex or VAX-ordered datatype is named as unreadable only when
//! `H5O__dtype_decode_helper` decodes it (H5Odtype.c:188-272, 275-283,
//! 865-909 at eeba6ab8); one it refuses fails its attribute, which then stops
//! a lookup past it. A type holding one is named only once its own checks
//! pass too. Complex follows libhdf5 2.0: 1.14.6 has no complex class and
//! refuses complex_ok and complex_v4 too.

use std::path::Path;

use rust_hdf5::H5File;

#[test]
fn an_unmodelled_class_is_named_only_when_libhdf5_decodes_it() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/datatype_class_unmodelled.h5");
    let f = H5File::open(&fixture).unwrap();
    for (name, named) in [
        ("complex_ok", true),
        ("complex_v4", true),
        ("time_ok", true),
        ("vax_ok", true),
        ("nested_ok", true),
        ("complex_hetero", false),
        ("complex_polar", false),
        ("complex_flagbit", false),
        ("complex_badbase", false),
        ("time_short", false),
        ("vax_overlap", false),
        ("nested_overlap", false),
    ] {
        let d = f.dataset(name).unwrap();
        let good = d.attr("good").map(|a| a.read_numeric::<i32>().unwrap());
        let names = d.attr_names().map(|mut n| {
            n.sort();
            n
        });
        if named {
            assert_eq!(good.unwrap(), 7, "{name}");
            assert_eq!(names.unwrap(), ["good", "x"], "{name}");
        } else {
            assert!(good.is_err(), "{name}: {good:?}");
            assert!(names.is_err(), "{name}: {names:?}");
        }
        assert!(d.attr("x").is_err(), "{name}");
    }
}
