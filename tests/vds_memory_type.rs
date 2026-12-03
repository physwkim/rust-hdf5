//! A virtual dataset read into a type other than its own converts each
//! source element once, straight to that type, as libhdf5 1.14.6 and 2.0 do
//! (`tests/fixtures/gen_vds_memory_type.py`).

use rust_hdf5::H5File;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/vds_memory_type.h5"
);

fn bits64(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn bits32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_float_source_converts_straight_to_the_read_type() {
    let f = H5File::open(FIXTURE).unwrap();
    for name in [
        "vaxd_as_f32",
        "f64_as_vaxf",
        "f64_as_f32",
        "f64_as_f32_as_f64",
        "f64_as_vaxf_fill",
    ] {
        let vds = f.dataset(name).unwrap();
        let want = bits64(
            &f.dataset(&format!("ref_{name}_f64"))
                .unwrap()
                .read_raw::<f64>()
                .unwrap(),
        );
        assert_eq!(
            bits64(&vds.read_numeric_as::<f64>().unwrap()),
            want,
            "{name}"
        );
        let n = want.len() as u64;
        let slice = vds.read_numeric_slice_as::<f64>(&[2], &[n - 4]).unwrap();
        assert_eq!(bits64(&slice), want[2..want.len() - 2], "{name} slice");
    }
    for name in ["vaxd_as_f32", "f64_as_vaxf", "f64_as_f32"] {
        let vds = f.dataset(name).unwrap();
        let want = bits32(
            &f.dataset(&format!("ref_{name}_f32"))
                .unwrap()
                .read_raw::<f32>()
                .unwrap(),
        );
        assert_eq!(
            bits32(&vds.read_numeric_as::<f32>().unwrap()),
            want,
            "{name}"
        );
    }
}

/// A virtual dataset whose source is itself virtual hands the read's type
/// down, so the innermost source converts once.
#[test]
fn a_nested_virtual_source_converts_straight_to_the_read_type() {
    let f = H5File::open(FIXTURE).unwrap();
    let want = bits64(
        &f.dataset("ref_f64_as_f32_as_f64_f64")
            .unwrap()
            .read_raw::<f64>()
            .unwrap(),
    );
    let vds = f.dataset("f64_as_f32_as_f64").unwrap();
    assert_eq!(bits64(&vds.read_raw::<f64>().unwrap()), want);
    assert_eq!(
        want,
        bits64(&f.dataset("src_f64").unwrap().read_raw::<f64>().unwrap())
    );
}

/// An integer source converts straight to the read type, clamped as libhdf5
/// clamps it where the read type holds every value of the virtual type, and
/// refused, as `read_numeric_as` refuses a value that does not fit, where it
/// does not.
#[test]
fn an_integer_source_converts_straight_to_the_read_type() {
    let f = H5File::open(FIXTURE).unwrap();
    let vds = f.dataset("i64_as_i32").unwrap();
    let wide = f
        .dataset("ref_i64_as_i32_i64")
        .unwrap()
        .read_raw::<i64>()
        .unwrap();
    assert_eq!(vds.read_numeric_as::<i64>().unwrap(), wide);
    let own = f
        .dataset("ref_i64_as_i32_i32")
        .unwrap()
        .read_raw::<i32>()
        .unwrap();
    assert_eq!(vds.read_numeric_as::<i32>().unwrap(), own);
    assert_eq!(vds.read_raw::<i32>().unwrap(), own);
    let err = vds.read_numeric_as::<i16>().unwrap_err().to_string();
    assert!(err.contains("does not fit"), "{err}");
}

/// The whole of a scalar and of a NULL virtual dataset read into a wider
/// type: one element and none, as libhdf5 reads them
/// (`tests/virtual_early_allocation.rs`).
#[test]
fn a_scalar_or_null_virtual_dataset_reads_whole_into_a_wider_type() {
    let f = H5File::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/virtual_early_allocation.h5"
    ))
    .unwrap();
    let scalar = f.dataset("vds_scalar").unwrap();
    assert_eq!(scalar.read_numeric_as::<i64>().unwrap(), [7]);
    let null = f.dataset("vds_null").unwrap();
    assert!(null.read_numeric_as::<i64>().unwrap().is_empty());
}
