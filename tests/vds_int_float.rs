//! A virtual dataset of an integer type over a float source, or of a float
//! type over an integer source, where one of the two is not native, converts
//! each element as libhdf5 1.14.6 and 2.0 do with `H5T__conv_f_i` and
//! `H5T__conv_i_f` (`tests/fixtures/gen_vds_int_float.py`).

use rust_hdf5::H5File;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/vds_int_float.h5"
);

const SOFT_FLOATS: [&str; 7] = [
    "f16be", "f32be", "f64be", "vaxf", "vaxd", "none4", "padded4",
];
const NATIVE_FLOATS: [&str; 3] = ["f16", "f32", "f64"];
const NATIVE_INTS: [&str; 8] = ["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"];
const OTHER_INTS: [&str; 5] = ["i32be", "u16be", "i64be", "i16o3p10", "u32o5p20"];

fn pairs() -> Vec<(&'static str, &'static str)> {
    let ints = || NATIVE_INTS.into_iter().chain(OTHER_INTS);
    let mut pairs = Vec::new();
    for s in SOFT_FLOATS {
        pairs.extend(ints().map(|v| (s, v)));
    }
    for s in NATIVE_FLOATS {
        pairs.extend(OTHER_INTS.map(|v| (s, v)));
    }
    for s in ints() {
        pairs.extend(SOFT_FLOATS.map(|v| (s, v)));
    }
    for s in OTHER_INTS {
        pairs.extend(NATIVE_FLOATS.map(|v| (s, v)));
    }
    pairs
}

/// Each virtual dataset read in its own type, against what libhdf5 reads.
#[test]
fn each_source_converts_to_the_virtual_type_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    let pairs = pairs();
    assert_eq!(pairs.len(), 212);
    for (s, v) in pairs {
        let got = f.dataset(&format!("{s}_as_{v}")).unwrap();
        let want = f.dataset(&format!("ref_{s}_as_{v}")).unwrap();
        assert_eq!(
            got.read_raw_bytes().unwrap(),
            want.read_raw_bytes().unwrap(),
            "{s} as {v}"
        );
    }
}

/// Each source converts straight to the type `read_numeric_as` reads, as
/// libhdf5 converts it to the memory type, whatever the virtual type.
#[test]
fn each_source_converts_straight_to_the_read_type_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    let read = |s: &str, v: &str| f.dataset(&format!("{s}_as_{v}")).unwrap();
    let want = |s: &str, v: &str| f.dataset(&format!("wide_{s}_as_{v}")).unwrap();
    for s in SOFT_FLOATS {
        assert_eq!(
            read(s, "i32").read_numeric_as::<i64>().unwrap(),
            want(s, "i32").read_raw::<i64>().unwrap(),
            "{s} as i32"
        );
        assert_eq!(
            read(s, "u32").read_numeric_as::<u64>().unwrap(),
            want(s, "u32").read_raw::<u64>().unwrap(),
            "{s} as u32"
        );
    }
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    for s in NATIVE_INTS.into_iter().chain(OTHER_INTS) {
        assert_eq!(
            bits(read(s, "vaxf").read_numeric_as::<f64>().unwrap()),
            bits(want(s, "vaxf").read_raw::<f64>().unwrap()),
            "{s} as vaxf"
        );
    }
}

/// A normalized value of an `H5T_NORM_MSBSET` float converts to no integer,
/// and a nonzero integer to no such float: libhdf5 fails the read.
#[test]
fn an_msbset_float_fails_the_read_as_in_libhdf5() {
    let f = H5File::open(FIXTURE).unwrap();
    for name in ["msbset_as_i32", "i32_as_msbset"] {
        let err = f.dataset(name).unwrap().read_raw_bytes().unwrap_err();
        assert!(
            err.to_string()
                .contains("normalization method not implemented yet"),
            "{name}: {err}"
        );
    }
}
