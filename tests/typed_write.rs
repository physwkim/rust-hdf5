//! A typed write into a dataset whose datatype is not `T`'s converts each
//! value into it, and a typed fill value into the dataset's datatype, as
//! libhdf5 1.14.6 and 2.0 convert them (`tests/fixtures/gen_typed_write.py`).

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::{H5Dataset, H5File, H5Type, HBool};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/typed_write.h5");

const WRITTEN: [&str; 28] = [
    "i32_u8",
    "u64_i64",
    "u16_i16",
    "i32_u32be",
    "i64_i16be",
    "i8_u16be",
    "i32_o4be",
    "i64_u32o5p20",
    "f64_f32",
    "f64_f16",
    "f64_f16be",
    "f64_vaxf",
    "f32_vaxd",
    "f32_f64be",
    "f64_f64be",
    "f64_i32",
    "f32_u8",
    "f64_u64",
    "f64_i16be",
    "f32_u32be",
    "f64_u32o5p20",
    "i64_f32",
    "u64_f64",
    "i32_f16be",
    "u64_f64be",
    "i32_vaxf",
    "bool_i8",
    "bool_u16be",
];
const REFUSED: [&str; 3] = ["i32_enum", "f64_cmpd", "u8_str"];
const FILLS: [&str; 7] = [
    "f64_i16be",
    "i32_u8",
    "f64_vaxf",
    "i32_f16be",
    "i32_u32be",
    "u64_f64",
    "f64_f16be",
];

/// Calls `$f::<T>($args)` with `T` the memory type the case is named after.
macro_rules! with_memory_type {
    ($case:expr, $f:ident($($arg:expr),*)) => {
        match $case.split('_').next().unwrap() {
            "i8" => $f::<i8>($($arg),*),
            "u16" => $f::<u16>($($arg),*),
            "i32" => $f::<i32>($($arg),*),
            "i64" => $f::<i64>($($arg),*),
            "u64" => $f::<u64>($($arg),*),
            "f32" => $f::<f32>($($arg),*),
            "f64" => $f::<f64>($($arg),*),
            "u8" => $f::<u8>($($arg),*),
            "bool" => $f::<HBool>($($arg),*),
            m => panic!("no memory type {m}"),
        }
    };
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_typed_write_{name}_{}.h5",
        std::process::id()
    ))
}

fn values<T: H5Type>(fx: &H5File, case: &str) -> Vec<T> {
    fx.dataset(&format!("vals_{case}"))
        .unwrap()
        .read_raw::<T>()
        .unwrap()
}

/// Writes the case's values into `out` with `write_raw`, with `write_slice`
/// in two halves, and with two `append`s.
fn write_case<T: H5Type>(fx: &H5File, out: &H5File, case: &str) {
    let vals = values::<T>(fx, case);
    let dt = fx.dataset(case).unwrap().datatype().unwrap();
    let n = vals.len() as u64;
    let half = vals.len() / 2;
    let new = || out.new_dataset::<T>().datatype(dt.clone());
    new()
        .shape([n])
        .create(&format!("raw_{case}"))
        .unwrap()
        .write_raw(&vals)
        .unwrap();
    let slice = new().shape([n]).create(&format!("slice_{case}")).unwrap();
    slice
        .write_slice(&[0], &[half as u64], &vals[..half])
        .unwrap();
    slice
        .write_slice(&[half as u64], &[n - half as u64], &vals[half..])
        .unwrap();
    let append = new()
        .shape([0])
        .chunk(&[4])
        .max_shape(&[None])
        .create(&format!("append_{case}"))
        .unwrap();
    append.append(&vals[..half]).unwrap();
    append.append(&vals[half..]).unwrap();
}

#[test]
fn typed_writes_convert_into_the_stored_type_as_libhdf5_does() {
    let fx = H5File::open(FIXTURE).unwrap();
    let path = tmp("writes");
    let out = H5File::create(&path).unwrap();
    for case in WRITTEN {
        with_memory_type!(case, write_case(&fx, &out, case));
    }
    out.close().unwrap();
    let out = H5File::open(&path).unwrap();
    for case in WRITTEN {
        let want = fx.dataset(case).unwrap().read_raw_bytes().unwrap();
        for route in ["raw", "slice", "append"] {
            let got = out.dataset(&format!("{route}_{case}")).unwrap();
            assert_eq!(got.read_raw_bytes().unwrap(), want, "{route} {case}");
        }
    }
    std::fs::remove_file(&path).ok();
}

fn refuse_case<T: H5Type>(fx: &H5File, out: &H5File, case: &str) {
    let vals = values::<T>(fx, case);
    let dt = fx
        .dataset(&format!("refused_{case}"))
        .unwrap()
        .datatype()
        .unwrap();
    let ds = out
        .new_dataset::<T>()
        .datatype(dt.clone())
        .shape([vals.len() as u64])
        .create(case)
        .unwrap();
    let err = ds.write_raw(&vals).unwrap_err().to_string();
    assert!(err.contains("no conversion"), "{case}: {err}");
    let fill = out
        .new_dataset::<T>()
        .datatype(dt)
        .fill_value(vals[0])
        .shape([1])
        .create(&format!("fill_{case}"));
    assert!(fill.is_err(), "{case}: fill value");
}

/// A pair libhdf5 has no conversion for — a number into an enum, a compound
/// or a string — is refused, data and fill value alike.
#[test]
fn a_typed_write_libhdf5_cannot_convert_is_refused() {
    let fx = H5File::open(FIXTURE).unwrap();
    let path = tmp("refused");
    let out = H5File::create(&path).unwrap();
    for case in REFUSED {
        with_memory_type!(case, refuse_case(&fx, &out, case));
    }
    drop(out);
    std::fs::remove_file(&path).ok();
}

fn fill_case<T: H5Type>(fx: &H5File, out: &H5File, swmr: &mut SwmrFileWriter, case: &str) {
    let value = fx
        .dataset(&format!("fillval_{case}"))
        .unwrap()
        .read_raw::<T>()
        .unwrap()[0];
    let dt = fx
        .dataset(&format!("fill_{case}"))
        .unwrap()
        .datatype()
        .unwrap();
    out.new_dataset::<T>()
        .datatype(dt.clone())
        .fill_value(value)
        .shape([3])
        .create(&format!("fill_{case}"))
        .unwrap();
    let ds = swmr
        .create_dataset_typed(&format!("fill_{case}"), dt, &[3])
        .unwrap();
    swmr.set_dataset_fill_value(ds, &value).unwrap();
}

fn fill(ds: &H5Dataset) -> (rust_hdf5::FillValue, Vec<u8>) {
    (ds.fill_value().unwrap(), ds.read_raw_bytes().unwrap())
}

/// A typed fill value is converted into the dataset's datatype, by the
/// builder and by the SWMR writer alike.
#[test]
fn a_typed_fill_value_converts_into_the_stored_type_as_libhdf5_does() {
    let fx = H5File::open(FIXTURE).unwrap();
    let (built, streamed) = (tmp("fill_built"), tmp("fill_streamed"));
    let out = H5File::create(&built).unwrap();
    let mut swmr = SwmrFileWriter::create(&streamed).unwrap();
    for case in FILLS {
        with_memory_type!(case, fill_case(&fx, &out, &mut swmr, case));
    }
    out.close().unwrap();
    swmr.close().unwrap();
    for path in [&built, &streamed] {
        let got = H5File::open(path).unwrap();
        for case in FILLS {
            let name = format!("fill_{case}");
            assert_eq!(
                fill(&got.dataset(&name).unwrap()),
                fill(&fx.dataset(&name).unwrap()),
                "{} {case}",
                path.display()
            );
        }
    }
    std::fs::remove_file(&built).ok();
    std::fs::remove_file(&streamed).ok();
}
