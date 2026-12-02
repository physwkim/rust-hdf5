//! An attribute message's header fields as `H5O__attr_decode` reads them
//! (H5Oattr.c:144-191 at eeba6ab8): byte 1 is unused before version 2 and
//! holds only the two shared-field flags after; the name is the bytes before
//! its counted terminator, with no NUL among them. A message libhdf5 refuses
//! stops a lookup that reaches it ("a" comes first) and the listing. A name
//! length of 1 names "" as 1.14.6 reads it; 2.0 refuses it.

use std::path::Path;

use rust_hdf5::H5File;

#[test]
fn attribute_header_fields_read_as_libhdf5_reads_them() {
    let ok: fn(i32, i32, &'static [&'static str]) -> _ = |a, b, names| Some((a, b, names));
    for (stem, cases) in [
        (
            "v1",
            vec![
                ("unused_byte", ok(7, 8, &["a", "b"])),
                ("name_len_0", None),
                ("name_nul", None),
                ("name_unterminated", ok(7, 8, &["a", "b"])),
            ],
        ),
        (
            "v2",
            vec![("unknown_flag", None), ("unknown_flag_typed", None)],
        ),
    ] {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/attribute_header_fields_{stem}.h5"));
        let f = H5File::open(&fixture).unwrap();
        for (name, want) in cases {
            let d = f.dataset(name).unwrap();
            let read = |n: &str| d.attr(n).and_then(|a| a.read_numeric::<i32>());
            match want {
                Some((a, b, names)) => {
                    assert_eq!(read("a").unwrap(), a, "{name}");
                    assert_eq!(read("b").unwrap(), b, "{name}");
                    assert_eq!(d.attr_names().unwrap(), names, "{name}");
                }
                None => {
                    assert!(read("a").is_err(), "{name}");
                    assert!(read("b").is_err(), "{name}");
                    assert!(d.attr_names().is_err(), "{name}");
                }
            }
        }
        if stem == "v1" {
            let d = f.dataset("name_len_1").unwrap();
            assert_eq!(d.attr_names().unwrap(), ["", "b"]);
            assert!(d.attr("a").is_err());
            assert_eq!(d.attr("b").unwrap().read_numeric::<i32>().unwrap(), 8);
        }
    }
}
