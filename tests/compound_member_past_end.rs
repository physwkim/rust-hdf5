//! `H5O__dtype_decode_helper` bounds a version-1 compound member by its
//! element type before it builds the member's array (H5Odtype.c:509-515 at
//! eeba6ab8), so it decodes a member array running past the compound's end
//! and refuses only an element that does. This crate cannot model the first:
//! it names it as unreadable, and lookups pass it as libhdf5's do.

use std::path::Path;

use rust_hdf5::H5File;

#[test]
fn a_member_array_past_the_compound_end_is_named_not_refused() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/compound_member_past_end.h5");
    let f = H5File::open(&fixture).unwrap();
    for (name, named) in [("array_past_end", true), ("base_past_end", false)] {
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
