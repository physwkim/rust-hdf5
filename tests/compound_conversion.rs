//! A compound converts to another compound as libhdf5 1.14.6 and 2.0
//! convert it with `H5T__conv_struct_opt`, member by name, through a virtual
//! dataset and through a typed write, which keeps the stored bytes of the
//! members `T` lacks (`tests/fixtures/gen_compound_conversion.py`).

use rust_hdf5::format::messages::datatype::CompoundMember;
use rust_hdf5::{DatatypeMessage, H5File, H5Type};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/compound_conversion.h5"
);

const PAIRS: [(&str, &str); 8] = [
    ("xy", "yx"),
    ("xy", "xy_decl"),
    ("xy", "xyz"),
    ("xy", "x"),
    ("xy", "x_wide"),
    ("xy", "ab"),
    ("xyz", "xy"),
    ("outer", "outer2"),
];

fn member(name: &str, offset: u32, datatype: DatatypeMessage) -> CompoundMember {
    CompoundMember {
        name: name.into(),
        offset,
        datatype,
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Xy {
    x: i32,
    pad: u32,
    y: f64,
}

unsafe impl H5Type for Xy {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::Compound {
            size: 16,
            members: vec![
                member("x", 0, DatatypeMessage::i32_type()),
                member("y", 8, DatatypeMessage::f64_type()),
            ],
        }
    }
    fn element_size() -> usize {
        16
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Xyz {
    xy: Xy,
    z: i16,
    pad: [u8; 6],
}

unsafe impl H5Type for Xyz {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::Compound {
            size: 24,
            members: vec![
                member("x", 0, DatatypeMessage::i32_type()),
                member("y", 8, DatatypeMessage::f64_type()),
                member("z", 16, DatatypeMessage::i16_type()),
            ],
        }
    }
    fn element_size() -> usize {
        24
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Outer {
    p: Xy,
    q: u16,
    pad: [u8; 6],
}

unsafe impl H5Type for Outer {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::Compound {
            size: 24,
            members: vec![
                member("p", 0, Xy::hdf5_type()),
                member("q", 16, DatatypeMessage::u16_type()),
            ],
        }
    }
    fn element_size() -> usize {
        24
    }
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_compound_conversion_{name}_{}.h5",
        std::process::id()
    ))
}

fn bytes(fx: &H5File, name: &str) -> Vec<u8> {
    fx.dataset(name).unwrap().read_raw::<u8>().unwrap()
}

/// `vals_<S>`'s images as elements of `T`, padding included.
fn values<T: H5Type>(fx: &H5File, s: &str) -> Vec<T> {
    bytes(fx, &format!("vals_{s}"))
        .chunks_exact(T::element_size())
        // Safety: `T` is a `repr(C)` struct of `T::element_size()` bytes,
        // every bit pattern of which is a value.
        .map(|e| unsafe { std::ptr::read_unaligned(e.as_ptr().cast::<T>()) })
        .collect()
}

/// The datasets of `tests/fixtures`' `w_`, `s_` and `a_` made by this crate:
/// `bg_<D>` written as bytes, then `vals_<S>` as `T` over all of it, or over
/// its elements from 2 on; or appended to a dataset whose fill is
/// `bg_<D>`'s first element.
fn write_case<T: H5Type>(fx: &H5File, out: &H5File, (s, d): (&str, &str)) -> rust_hdf5::Result<()> {
    let vals = values::<T>(fx, s);
    let dt = fx.dataset(&format!("{s}_as_{d}"))?.datatype()?;
    let bg = bytes(fx, &format!("bg_{d}"));
    let n = vals.len() as u64;
    let new = |name: String| {
        let ds = out
            .new_dataset::<T>()
            .datatype(dt.clone())
            .shape([n])
            .create(&name)?;
        ds.write_raw_bytes(&bg)?;
        Ok::<_, rust_hdf5::Hdf5Error>(ds)
    };
    new(format!("w_{s}_as_{d}"))?.write_raw(&vals)?;
    new(format!("s_{s}_as_{d}"))?.write_slice(&[2], &[n - 2], &vals[2..])?;
    if (s, d) == ("xy", "xyz") {
        let append = out
            .new_dataset::<T>()
            .datatype(dt)
            .shape([0])
            .chunk(&[2])
            .max_shape(&[None])
            .fill_value_bytes(&bg[..24])
            .create("a_xy_as_xyz")?;
        append.append(&vals[..1])?;
        append.append(&vals[1..])?;
    }
    Ok(())
}

fn write_pair(fx: &H5File, out: &H5File, pair: (&str, &str)) -> rust_hdf5::Result<()> {
    match pair.0 {
        "xy" => write_case::<Xy>(fx, out, pair),
        "xyz" => write_case::<Xyz>(fx, out, pair),
        "outer" => write_case::<Outer>(fx, out, pair),
        s => panic!("no memory type {s}"),
    }
}

#[test]
fn a_virtual_source_converts_to_the_virtual_compound_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    for (s, d) in PAIRS {
        let got = f.dataset(&format!("{s}_as_{d}")).unwrap();
        let want = f.dataset(&format!("ref_{s}_as_{d}")).unwrap();
        assert_eq!(
            got.read_raw_bytes().unwrap(),
            want.read_raw_bytes().unwrap(),
            "{s} as {d}"
        );
    }
}

/// What a typed write stores for `name`: libhdf5's bytes, except where
/// libhdf5 copies the caller's `pad`, 0xaa, into 4..8 of each element
/// written, whole on its no-op path (H5Dio.c:1105 at eeba6ab8) or in
/// `H5T__conv_struct`'s subset copy (H5Tconv_compound.c:823-833). The crate
/// reads no byte `T::hdf5_type()` leaves undescribed, so it stores zeros there.
fn written(fx: &H5File, name: &str) -> Vec<u8> {
    let ds = fx.dataset(name).unwrap();
    let mut want = ds.read_raw_bytes().unwrap();
    let (prefix, pair) = name.split_once('_').unwrap();
    if ["xy_as_xy_decl", "xy_as_xyz", "xyz_as_xy"].contains(&pair) {
        let from = if prefix == "s" { 2 } else { 0 };
        for element in want.chunks_exact_mut(ds.element_size()).skip(from) {
            assert_eq!(element[4..8], [0xaa; 4], "{name}");
            element[4..8].fill(0);
        }
    }
    want
}

#[test]
fn a_typed_write_converts_into_the_stored_compound_as_libhdf5_does() {
    let fx = H5File::open(FIXTURE).unwrap();
    let path = tmp("writes");
    let out = H5File::create(&path).unwrap();
    for pair in PAIRS {
        write_pair(&fx, &out, pair).unwrap_or_else(|e| panic!("{pair:?}: {e}"));
    }
    out.close().unwrap();
    let out = H5File::open(&path).unwrap();
    let mut names: Vec<String> = PAIRS
        .iter()
        .flat_map(|(s, d)| ["w", "s"].map(|p| format!("{p}_{s}_as_{d}")))
        .collect();
    names.push("a_xy_as_xyz".into());
    for name in names {
        assert_eq!(
            out.dataset(&name).unwrap().read_raw_bytes().unwrap(),
            written(&fx, &name),
            "{name}"
        );
    }
    std::fs::remove_file(&path).ok();
}

/// A member converted to one it has no conversion to fails the whole
/// compound, as in libhdf5.
#[test]
fn a_member_with_no_conversion_refuses_the_compound() {
    let fx = H5File::open(FIXTURE).unwrap();
    let err = fx
        .dataset("xy_as_xstr")
        .unwrap()
        .read_raw_bytes()
        .unwrap_err();
    assert!(err.to_string().contains("no conversion"), "{err}");
    let path = tmp("refused");
    let out = H5File::create(&path).unwrap();
    let err = write_pair(&fx, &out, ("xy", "xstr")).unwrap_err();
    assert!(err.to_string().contains("no conversion"), "{err}");
    drop(out);
    std::fs::remove_file(&path).ok();
}
