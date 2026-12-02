//! A virtual dataset whose source and virtual types are floats of different
//! layouts, one of them a layout no Rust float has, converts each element as
//! libhdf5 1.14.6 and 2.0 do (`tests/fixtures/gen_vds_soft_float.py`).

use rust_hdf5::H5File;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/vds_soft_float.h5"
);

const SOFT: [&str; 7] = [
    "vaxf",
    "vaxg",
    "vaxd",
    "vaxf_none",
    "none4",
    "none8",
    "padded4",
];

fn pairs() -> Vec<(&'static str, &'static str)> {
    let mut pairs = Vec::new();
    for s in SOFT {
        pairs.push((s, "f64"));
        pairs.push((s, "f32"));
    }
    for v in SOFT {
        pairs.push(("f64", v));
        pairs.push(("f32", v));
    }
    pairs.extend([
        ("vaxf", "vaxg"),
        ("vaxd", "none8"),
        ("none4", "vaxf"),
        ("padded4", "none8"),
    ]);
    pairs
}

fn bits64(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn bits32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn each_source_converts_to_the_virtual_type_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    for (s, v) in pairs() {
        let vds = f.dataset(&format!("{s}_as_{v}")).unwrap();
        let reference = f.dataset(&format!("ref_{s}_as_{v}")).unwrap();
        let what = format!("{s} as {v}");
        match v {
            "f64" => {
                let want = bits64(&reference.read_raw::<f64>().unwrap());
                assert_eq!(bits64(&vds.read_raw::<f64>().unwrap()), want, "{what}");
                assert_eq!(
                    bits64(&vds.read_numeric_as::<f64>().unwrap()),
                    want,
                    "{what}"
                );
            }
            "f32" => {
                let want = bits32(&reference.read_raw::<f32>().unwrap());
                assert_eq!(bits32(&vds.read_raw::<f32>().unwrap()), want, "{what}");
                assert_eq!(
                    bits32(&vds.read_numeric_as::<f32>().unwrap()),
                    want,
                    "{what}"
                );
            }
            _ => {
                let want = f.dataset(&format!("f64_{s}_as_{v}")).unwrap();
                let want = bits64(&want.read_raw::<f64>().unwrap());
                let got = bits64(&vds.read_numeric_as::<f64>().unwrap());
                assert_eq!(got, want, "{what}");
            }
        }
    }
}

#[test]
fn a_normalized_msbset_source_fails_the_read_as_in_libhdf5() {
    let f = H5File::open(FIXTURE).unwrap();
    let vds = f.dataset("msbset_as_f64").unwrap();
    for err in [
        vds.read_raw::<f64>().unwrap_err(),
        vds.read_numeric_as::<f64>().unwrap_err(),
    ] {
        assert!(
            err.to_string()
                .contains("normalization method not implemented yet"),
            "{err}"
        );
    }
}
