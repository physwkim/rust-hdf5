//! A virtual dataset of an integer type over an integer source of the same
//! size in the other byte order reads each element's bytes reversed, as
//! libhdf5 1.14.6 and 2.0 convert such a pair with `H5T__conv_order`,
//! whatever the two's sign or precision; a pair at a bit offset or in one
//! byte order clamps (`tests/fixtures/gen_vds_int_order.py`).

use rust_hdf5::H5File;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/vds_int_order.h5"
);

const PAIRS: [(&str, &str); 14] = [
    ("i32be", "u32"),
    ("u32", "i32be"),
    ("i32", "u32be"),
    ("i64", "u64be"),
    ("i16", "p12be"),
    ("p12le", "i16be"),
    ("p12be", "p12le"),
    ("i8be", "u8"),
    ("u8", "i8be"),
    ("e32be", "u32"),
    ("i32", "u32"),
    ("o4be", "i16"),
    ("i16", "o4be"),
    ("i32be", "i16"),
];

const UNSIGNED: [&str; 5] = ["u8", "u32", "u32be", "u64be", "p12le"];

#[test]
fn an_integer_source_converts_to_the_virtual_type_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    for (s, v) in PAIRS {
        let got = f.dataset(&format!("{s}_as_{v}")).unwrap();
        let want = f.dataset(&format!("ref_{s}_as_{v}")).unwrap();
        assert_eq!(
            got.read_raw_bytes().unwrap(),
            want.read_raw_bytes().unwrap(),
            "{s} as {v}"
        );
        let wide = f.dataset(&format!("wide_{s}_as_{v}")).unwrap();
        if UNSIGNED.contains(&v) {
            assert_eq!(
                got.read_numeric_as::<u64>().unwrap(),
                wide.read_raw::<u64>().unwrap(),
                "{s} as {v}, read as u64"
            );
        } else {
            assert_eq!(
                got.read_numeric_as::<i64>().unwrap(),
                wide.read_raw::<i64>().unwrap(),
                "{s} as {v}, read as i64"
            );
        }
    }
}
