//! H5T_VAX_F32 and H5T_VAX_F64 data in version-1 and version-2 headers, read
//! as libhdf5 reads it: the datasets and attributes open, `read_numeric_as`
//! converts each value as `H5T__conv_f_f` does (the fixture holds libhdf5's
//! own conversions of edge bit patterns), and a typed read, which only
//! reorders bytes, is refused. Opened for writing, the file keeps them. A
//! VAX dataset this crate creates is one libhdf5 1.14.6 and 2.0 read; no
//! integer is VAX, and nbit, scaleoffset and szip refuse a VAX float as
//! both refuse it (fixtures/gen_vax_float.py checks they do). A typed write
//! of `f32` or `f64` stores the words libhdf5 1.14.6 converts it to; 2.0
//! reorders only half of each (fixtures/gen_vax_float_write.py).

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::datatype::DatatypeMessage;
use rust_hdf5::format::messages::filter::{Filter, FILTER_SZIP, FLAG_OPTIONAL};
use rust_hdf5::{
    BitPad, ByteOrder, FilterPipeline, FloatNormalization, H5File, LibverBound, ScaleType,
};

const WRITE_FIXTURE: &str = "tests/fixtures/vax_float_write.h5";

const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

const VALS: [f64; 6] = [1.0, -2.5, 0.15625, 3.0e30, 0.0, -0.0];

fn fixture(stem: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/vax_float_{stem}.h5"))
}

fn scratch(what: &str) -> PathBuf {
    std::env::temp_dir().join(format!("vax_float_{what}_{}.h5", std::process::id()))
}

/// `H5T_VAX_F32` or `H5T_VAX_F64` (H5T.c:292-319 at eeba6ab8).
fn vax(size: u32) -> DatatypeMessage {
    let (esize, msize, ebias) = if size == 4 {
        (8, 23, 0x81)
    } else {
        (11, 52, 0x401)
    };
    DatatypeMessage::FloatingPoint {
        size,
        byte_order: ByteOrder::Vax,
        sign_location: (8 * size - 1) as u8,
        bit_offset: 0,
        bit_precision: (8 * size) as u16,
        exponent_location: msize,
        exponent_size: esize,
        mantissa_location: 0,
        mantissa_size: msize,
        exponent_bias: ebias,
        lsb_pad: BitPad::Zero,
        msb_pad: BitPad::Zero,
        internal_pad: BitPad::Zero,
        normalization: FloatNormalization::Implied,
    }
}

fn bits64(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn bits32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn check(f: &H5File, stem: &str) {
    let f4: Vec<f32> = VALS.iter().map(|&v| v as f32).collect();
    let f4_wide: Vec<f64> = f4.iter().map(|&v| f64::from(v)).collect();
    for (name, size) in [("f4", 4), ("f8", 8)] {
        let d = f.dataset(name).unwrap();
        let DatatypeMessage::FloatingPoint {
            size: got,
            byte_order,
            ..
        } = d.datatype().unwrap()
        else {
            panic!("{stem} {name}: not a float");
        };
        assert_eq!((got, byte_order), (size, ByteOrder::Vax), "{stem} {name}");
        assert_eq!(d.datatype().unwrap(), vax(size), "{stem} {name}");
        assert!(d.read_raw::<f64>().is_err(), "{stem} {name}");
        #[cfg(feature = "mmap")]
        assert!(d.read_mapped::<f64>().is_err(), "{stem} {name}");
    }
    let host = f.dataset("host").unwrap();
    let datasets = [
        f.dataset("f4").unwrap().read_numeric_as::<f64>().unwrap(),
        f.dataset("f8").unwrap().read_numeric_as::<f64>().unwrap(),
    ];
    let attrs = [
        host.attr("f4").unwrap().read_numeric_as::<f64>().unwrap(),
        host.attr("f8").unwrap().read_numeric_as::<f64>().unwrap(),
    ];
    for [d4, d8] in [datasets, attrs] {
        assert_eq!(bits64(&d4), bits64(&f4_wide), "{stem}");
        assert_eq!(bits64(&d8), bits64(&VALS), "{stem}");
    }
    let as_f32 = f.dataset("f4").unwrap().read_numeric_as::<f32>().unwrap();
    assert_eq!(bits32(&as_f32), bits32(&f4), "{stem}");
    assert!(f.dataset("f8").unwrap().read_numeric_as::<f32>().is_err());
    assert!(host.attr("f8").unwrap().read_numeric::<f64>().is_err());
    let words = f.dataset("f8").unwrap().read_raw_bytes().unwrap();
    assert_eq!(
        words[..16],
        [0x10, 0x40, 0, 0, 0, 0, 0, 0, 0x24, 0xc0, 0, 0, 0, 0, 0, 0],
        "{stem}"
    );

    for (edge, ieee) in [("edge4", "edge4_as_f64"), ("edge8", "edge8_as_f64")] {
        let got = f.dataset(edge).unwrap().read_numeric_as::<f64>().unwrap();
        let want = f.dataset(ieee).unwrap().read_raw::<f64>().unwrap();
        assert_eq!(bits64(&got), bits64(&want), "{stem} {edge}");
    }
    let got = f
        .dataset("edge4")
        .unwrap()
        .read_numeric_as::<f32>()
        .unwrap();
    let want = f
        .dataset("edge4_as_f32")
        .unwrap()
        .read_raw::<f32>()
        .unwrap();
    assert_eq!(bits32(&got), bits32(&want), "{stem} edge4 as f32");
}

#[test]
fn vax_floats_read_as_libhdf5_converts_them() {
    for stem in ["v1", "v2"] {
        check(&H5File::open(fixture(stem)).unwrap(), stem);
    }
}

#[test]
fn vax_floats_survive_a_read_write_open() {
    for stem in ["v1", "v2"] {
        let path =
            std::env::temp_dir().join(format!("vax_float_rw_{stem}_{}.h5", std::process::id()));
        std::fs::copy(fixture(stem), &path).unwrap();
        {
            let f = H5File::open_rw(&path).unwrap();
            f.dataset("host").unwrap().write_raw(&[5i32, 6]).unwrap();
            f.close().unwrap();
        }
        let f = H5File::open(&path).unwrap();
        check(&f, stem);
        assert_eq!(
            f.dataset("host").unwrap().read_raw::<i32>().unwrap(),
            [5, 6]
        );
        drop(f);
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn vax_floats_are_created_as_libhdf5_reads_them() {
    let src = H5File::open(fixture("v2")).unwrap();
    for libver in [LibverBound::Earliest, LibverBound::V200] {
        let path = scratch(&format!("made_{libver:?}"));
        let f = H5File::options().libver(libver).create(&path).unwrap();
        for (name, size) in [("f4", 4), ("f8", 8)] {
            let words = src.dataset(name).unwrap().read_raw_bytes().unwrap();
            f.new_dataset::<u8>()
                .datatype(vax(size))
                .shape([6])
                .create(name)
                .unwrap()
                .write_raw_bytes(&words)
                .unwrap();
        }
        f.close().unwrap();

        let f = H5File::open(&path).unwrap();
        let f4: Vec<f64> = VALS.iter().map(|&v| f64::from(v as f32)).collect();
        let got = f.dataset("f4").unwrap().read_numeric_as::<f64>().unwrap();
        assert_eq!(bits64(&got), bits64(&f4), "{libver:?}");
        let got = f.dataset("f8").unwrap().read_numeric_as::<f64>().unwrap();
        assert_eq!(bits64(&got), bits64(&VALS), "{libver:?}");
        for py in PYTHONS {
            if !Path::new(py).exists() {
                eprintln!("skipping {py}: not present");
                continue;
            }
            let out = std::process::Command::new(py)
                .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"))
                .args(["-I", "gen_vax_float.py", "check"])
                .arg(&path)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py} {libver:?}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn no_integer_is_vax_and_filters_naming_an_order_refuse_vax() {
    let path = scratch("refused");
    let f = H5File::create(&path).unwrap();
    for dt in [
        DatatypeMessage::FixedPoint {
            size: 4,
            byte_order: ByteOrder::Vax,
            signed: true,
            bit_offset: 0,
            bit_precision: 32,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        },
        DatatypeMessage::BitField {
            size: 1,
            byte_order: ByteOrder::Vax,
            bit_offset: 0,
            bit_precision: 8,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        },
    ] {
        let made = f
            .new_dataset::<u8>()
            .datatype(dt.clone())
            .shape([1])
            .create("i");
        let err = made.err().unwrap().to_string();
        assert!(err.contains("does not survive its encoding"), "{dt}: {err}");
        assert!(f.commit_datatype("t", dt.clone()).is_err(), "{dt}");
    }
    let szip = FilterPipeline {
        filters: vec![Filter {
            id: FILTER_SZIP,
            flags: FLAG_OPTIONAL,
            cd_values: vec![32 | 1 | 128, 8],
            name: None,
        }],
    };
    for (size, pipeline, why) in [
        (8, FilterPipeline::nbit(), "bad datatype endianness order"),
        (
            4,
            FilterPipeline::scaleoffset(ScaleType::FloatDScale, 2).unwrap(),
            "bad datatype endianness order",
        ),
        (4, szip, "invalid datatype endianness order"),
    ] {
        let err = f
            .new_dataset::<u8>()
            .datatype(vax(size))
            .shape([32])
            .chunk(&[16])
            .filter_pipeline(pipeline)
            .create("d")
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains(why), "{err}");
    }
    drop(f);
    std::fs::remove_file(&path).unwrap();
}

/// Each element's `f32` or `f64` converts to the words 1.14.6 stores, through
/// every typed write path and the builder's fill value, and libhdf5 1.14.6
/// and 2.0 read them as they read those words.
#[test]
fn typed_writes_store_the_words_libhdf5_1_14_6_converts_to() {
    let fx = H5File::open(Path::new(env!("CARGO_MANIFEST_DIR")).join(WRITE_FIXTURE)).unwrap();
    let in4 = fx.dataset("in4").unwrap().read_raw::<f32>().unwrap();
    let in8 = fx.dataset("in8").unwrap().read_raw::<f64>().unwrap();
    let path = scratch("write");
    let f = H5File::create(&path).unwrap();
    let n4 = in4.len() as u64;
    let n8 = in8.len() as u64;
    f.new_dataset::<f32>()
        .datatype(vax(4))
        .shape([n4])
        .create("conv4")
        .unwrap()
        .write_raw(&in4)
        .unwrap();
    let d8 = f
        .new_dataset::<f64>()
        .datatype(vax(8))
        .shape([n8])
        .create("conv8")
        .unwrap();
    d8.write_slice(&[0], &[5], &in8[..5]).unwrap();
    d8.write_slice(&[5], &[n8 - 5], &in8[5..]).unwrap();
    let app = f
        .new_dataset::<f32>()
        .datatype(vax(4))
        .shape([0])
        .chunk(&[1])
        .max_shape(&[None])
        .create("app4")
        .unwrap();
    app.append(&in4[..3]).unwrap();
    app.append(&in4[3..]).unwrap();
    f.new_dataset::<f32>()
        .datatype(vax(4))
        .shape([4])
        .fill_value(1.5)
        .create("fill4")
        .unwrap();
    f.new_dataset::<f64>()
        .datatype(vax(8))
        .shape([4])
        .fill_value(1.5)
        .create("fill8")
        .unwrap();
    let mut vax2 = vax(4);
    if let DatatypeMessage::FloatingPoint {
        size,
        sign_location,
        bit_precision,
        exponent_location,
        exponent_size,
        mantissa_size,
        exponent_bias,
        ..
    } = &mut vax2
    {
        (*size, *sign_location, *bit_precision) = (2, 15, 16);
        (*exponent_location, *exponent_size, *mantissa_size) = (10, 5, 10);
        *exponent_bias = 17;
    }
    let d2 = f
        .new_dataset::<u16>()
        .datatype(vax2)
        .shape([1])
        .create("vax2")
        .unwrap();
    assert!(d2.write_raw(&[1u16]).is_err());
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    for (name, like) in [
        ("conv4", "conv4"),
        ("conv8", "conv8"),
        ("app4", "conv4"),
        ("fill4", "fill4"),
        ("fill8", "fill8"),
    ] {
        let got = f.dataset(name).unwrap().read_raw_bytes().unwrap();
        let want = fx.dataset(like).unwrap().read_raw_bytes().unwrap();
        assert_eq!(got, want, "{name}");
    }
    for py in PYTHONS {
        if !Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"))
            .args(["-I", "gen_vax_float_write.py", "check"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    drop(f);
    std::fs::remove_file(&path).unwrap();
}
