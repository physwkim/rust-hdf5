//! libhdf5 refuses a numeric type leaving more than half its bits unused
//! (`H5T_is_numeric_with_unusual_unused_bits`) unless the header it decodes
//! the type in has a checksum (H5Odtype.c:918-928, 1521-1530 at eeba6ab8):
//! a version-2 header, or for a committed type the type's own header, not the
//! one pointing at it. A refused attribute stops a lookup that reaches it
//! ("a" comes first) and the listing; a VAX float so refused is not named.

use std::path::Path;

use rust_hdf5::H5File;

enum Want {
    Opens,
    Refused,
    Attrs { a_opens: bool },
    AttrsRefused,
}

#[test]
fn unused_bits_are_refused_in_a_header_without_a_checksum() {
    use Want::*;
    for (stem, cases) in [
        (
            "v1",
            vec![
                ("p16", Opens),
                ("p15", Refused),
                ("o1_p15", Opens),
                ("float", Refused),
                ("bitfield", Refused),
                ("byte", Opens),
                ("member", Refused),
                ("attr", AttrsRefused),
                ("vax_p31", AttrsRefused),
                ("vax_p32", Attrs { a_opens: false }),
            ],
        ),
        (
            "mixed",
            vec![
                ("d_t1", Refused),
                ("d_t2", Opens),
                ("a_t1", AttrsRefused),
                ("a_t2", Attrs { a_opens: true }),
                ("p15_v2", Opens),
                ("attr_v2", Attrs { a_opens: true }),
            ],
        ),
    ] {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/unusual_unused_bits_{stem}.h5"));
        let f = H5File::open(&fixture).unwrap();
        for (name, want) in cases {
            let datatype = f.dataset(name).and_then(|d| d.datatype());
            match want {
                Opens => assert!(datatype.is_ok(), "{name}: {datatype:?}"),
                Refused => assert!(datatype.is_err(), "{name}"),
                Attrs { a_opens } => {
                    let d = f.dataset(name).unwrap();
                    assert_eq!(d.attr("a").is_ok(), a_opens, "{name}");
                    let b = d.attr("b").unwrap().read_numeric::<i32>().unwrap();
                    assert_eq!(b, 8, "{name}");
                    assert_eq!(d.attr_names().unwrap(), ["a", "b"], "{name}");
                }
                AttrsRefused => {
                    let d = f.dataset(name).unwrap();
                    assert!(d.attr("a").is_err(), "{name}");
                    assert!(d.attr("b").is_err(), "{name}");
                    assert!(d.attr_names().is_err(), "{name}");
                }
            }
        }
        if stem == "mixed" {
            assert!(f.named_datatype("t1").unwrap().datatype().is_err());
            assert!(f.named_datatype("t2").unwrap().datatype().is_ok());
        }
    }
}
