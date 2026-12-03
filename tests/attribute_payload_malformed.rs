//! An attribute whose name decodes but whose datatype or dataspace libhdf5
//! refuses fails the whole message (`H5O__attr_decode`), so it stops a lookup
//! as an undecodable message does: open and exists fail when it comes first in
//! header order, or, dense, when its name hash matches; a listing fails.

use std::path::Path;

use rust_hdf5::H5File;

#[test]
fn a_malformed_attribute_payload_stops_what_reaches_it() {
    for (stem, orders) in [
        ("v1", &["bad_first", "bad_last"][..]),
        ("v2", &["bad_first", "bad_last", "dense"][..]),
    ] {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "tests/fixtures/attribute_payload_malformed_{stem}.h5"
        ));
        let f = H5File::open(&fixture).unwrap();
        for what in ["dtver", "dtclass", "dsver"] {
            for order in orders {
                let at = format!("{stem} {what}_{order}");
                let d = f.dataset(&format!("{what}_{order}")).unwrap();
                let good = d.attr("good").map(|a| a.read_numeric::<i32>().unwrap());
                match *order {
                    "bad_first" => assert!(good.is_err(), "{at}: {good:?}"),
                    _ => assert_eq!(good.unwrap(), 7, "{at}"),
                }
                assert!(d.attr("attr_bad").is_err(), "{at}");
                assert!(d.attr_names().is_err(), "{at}");
                let count = if *order == "dense" { 11 } else { 2 };
                assert_eq!(d.header_attr_count().unwrap(), count, "{at}");
                if *order == "dense" {
                    let a3 = d.attr("a3").unwrap().read_numeric::<i32>().unwrap();
                    assert_eq!(a3, 7, "{at}");
                }
            }
        }
    }
}
