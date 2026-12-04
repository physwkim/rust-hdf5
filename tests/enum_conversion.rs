//! An enum converts to another enum as libhdf5 1.14.6 and 2.0 convert it
//! with `H5T__conv_enum`, through a virtual dataset and through a typed
//! write, and not at all where `H5T_path_find` takes its no-op path
//! (`tests/fixtures/gen_enum_conversion.py`).

use rust_hdf5::format::messages::datatype::EnumMember;
use rust_hdf5::{DatatypeMessage, H5File, H5Type, HBool};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/enum_conversion.h5"
);

const PAIRS: [(&str, &str); 7] = [
    ("bool_u8", "bool_i8"),
    ("abc", "cba"),
    ("abc", "abcd"),
    ("abc", "a_aa_b"),
    ("abc", "xyz"),
    ("sparse", "abc"),
    ("xyz", "pqrs"),
];

macro_rules! enum_type {
    ($name:ident($int:ty), $base:expr, [$(($member:literal, $value:literal)),*]) => {
        #[derive(Clone, Copy)]
        #[repr(transparent)]
        struct $name($int);

        unsafe impl H5Type for $name {
            fn hdf5_type() -> DatatypeMessage {
                DatatypeMessage::Enum {
                    base: Box::new($base),
                    members: vec![$(EnumMember {
                        name: $member.into(),
                        value: ($value as $int).to_le_bytes().to_vec(),
                    }),*],
                }
            }
            fn element_size() -> usize {
                std::mem::size_of::<$int>()
            }
        }
    };
}

enum_type!(
    Abc(i16),
    DatatypeMessage::i16_type(),
    [("a", 1), ("b", 2), ("c", 3)]
);
enum_type!(
    Abcd(i16),
    DatatypeMessage::i16_type(),
    [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
);
enum_type!(
    Xyz(u8),
    DatatypeMessage::u8_type(),
    [("x", 7), ("y", 8), ("z", 9)]
);
enum_type!(
    Sparse(i32),
    DatatypeMessage::i32_type(),
    [("c", 1000000), ("a", -1000), ("b", 7)]
);

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_enum_conversion_{name}_{}.h5",
        std::process::id()
    ))
}

/// Writes `vals_<S>`, as the enum `T` of S, into a dataset of `D`'s type.
fn write<T: H5Type, I: H5Type>(
    fx: &H5File,
    out: &H5File,
    (s, d): (&str, &str),
    of: impl Fn(I) -> T,
) -> rust_hdf5::Result<()> {
    let vals = fx.dataset(&format!("vals_{s}"))?.read_raw::<I>()?;
    let vals: Vec<T> = vals.into_iter().map(of).collect();
    let dt = fx.dataset(&format!("{s}_as_{d}"))?.datatype()?;
    out.new_dataset::<T>()
        .datatype(dt)
        .shape([vals.len() as u64])
        .create(&format!("{s}_as_{d}"))?
        .write_raw(&vals)
}

fn write_pair(fx: &H5File, out: &H5File, pair: (&str, &str)) -> rust_hdf5::Result<()> {
    match pair.0 {
        "bool_u8" => write(fx, out, pair, HBool),
        "abc" => write(fx, out, pair, Abc),
        "abcd" => write(fx, out, pair, Abcd),
        "xyz" => write(fx, out, pair, Xyz),
        "sparse" => write(fx, out, pair, Sparse),
        s => panic!("no memory type {s}"),
    }
}

#[test]
fn a_virtual_source_converts_to_the_virtual_enum_as_libhdf5_does() {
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

#[test]
fn a_typed_write_converts_to_the_stored_enum_as_libhdf5_does() {
    let fx = H5File::open(FIXTURE).unwrap();
    let path = tmp("writes");
    let out = H5File::create(&path).unwrap();
    for pair in PAIRS {
        write_pair(&fx, &out, pair).unwrap_or_else(|e| panic!("{pair:?}: {e}"));
    }
    out.close().unwrap();
    let out = H5File::open(&path).unwrap();
    for (s, d) in PAIRS {
        let want = fx.dataset(&format!("w_{s}_as_{d}")).unwrap();
        assert_eq!(
            out.dataset(&format!("{s}_as_{d}"))
                .unwrap()
                .read_raw_bytes()
                .unwrap(),
            want.read_raw_bytes().unwrap(),
            "{s} as {d}"
        );
    }
    std::fs::remove_file(&path).ok();
}

/// An enum of more members than the destination's is refused, where libhdf5
/// reads past the destination's members.
#[test]
fn an_enum_with_more_members_than_the_destination_is_refused() {
    let fx = H5File::open(FIXTURE).unwrap();
    let err = fx
        .dataset("abcd_as_abc")
        .unwrap()
        .read_raw_bytes()
        .unwrap_err();
    assert!(err.to_string().contains("past the destination"), "{err}");
    let path = tmp("refused");
    let out = H5File::create(&path).unwrap();
    let err = write_pair(&fx, &out, ("abcd", "abc")).unwrap_err();
    assert!(err.to_string().contains("past the destination"), "{err}");
    drop(out);
    std::fs::remove_file(&path).ok();
}
