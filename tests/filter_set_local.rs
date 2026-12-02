//! At create libhdf5 1.14.6 and 2.0 fill in the parameters each of shuffle,
//! nbit, scaleoffset and szip derives from the dataset's type, chunk and fill
//! value (`H5Z_set_local`, H5Dint.c:1272-1283 at eeba6ab8). The builder makes
//! every dataset of `fixtures/gen_filter_set_local.py` again from what the
//! `H5Pset_*` calls took, writes the fixture's elements, and both libhdf5
//! versions find the same stored pipeline message and read the same values.
//! The types and chunks libhdf5's set_local callbacks refuse are refused.

#![cfg(feature = "deflate")]

use rust_hdf5::format::messages::datatype::{
    ByteOrder, CompoundMember, DatatypeMessage, EnumMember,
};
use rust_hdf5::format::messages::filter::{
    reverse_filters_masked, Filter, FILTER_SZIP, FLAG_OPTIONAL,
};
use rust_hdf5::{BitPad, FilterPipeline, FloatNormalization, H5File, LibverBound, ScaleType};

const FIXTURE: &str = "tests/fixtures/filter_set_local.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn int(size: u32, order: ByteOrder, signed: bool, offset: u16, precision: u16) -> DatatypeMessage {
    DatatypeMessage::FixedPoint {
        size,
        byte_order: order,
        signed,
        bit_offset: offset,
        bit_precision: precision,
        lsb_pad: BitPad::Zero,
        msb_pad: BitPad::Zero,
    }
}

fn be(dt: DatatypeMessage) -> DatatypeMessage {
    match dt {
        DatatypeMessage::FixedPoint {
            size,
            signed,
            bit_offset,
            bit_precision,
            ..
        } => int(
            size,
            ByteOrder::BigEndian,
            signed,
            bit_offset,
            bit_precision,
        ),
        DatatypeMessage::FloatingPoint {
            size,
            sign_location,
            bit_offset,
            bit_precision,
            exponent_location,
            exponent_size,
            mantissa_location,
            mantissa_size,
            exponent_bias,
            ..
        } => DatatypeMessage::FloatingPoint {
            size,
            byte_order: ByteOrder::BigEndian,
            sign_location,
            bit_offset,
            bit_precision,
            exponent_location,
            exponent_size,
            mantissa_location,
            mantissa_size,
            exponent_bias,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
            internal_pad: BitPad::Zero,
            normalization: FloatNormalization::Implied,
        },
        other => panic!("no big-endian form of {other:?}"),
    }
}

fn compound(size: u32, members: Vec<(&str, u32, DatatypeMessage)>) -> DatatypeMessage {
    DatatypeMessage::compound(
        size,
        members
            .into_iter()
            .map(|(name, offset, datatype)| CompoundMember {
                name: name.into(),
                offset,
                datatype,
            })
            .collect(),
    )
}

fn szip(pixels_per_block: u32) -> FilterPipeline {
    // What `H5Pset_szip(H5_SZIP_NN_OPTION_MASK, ppb)` stores: NN with K13
    // and RAW set (H5Pdcpl.c:2908-2915).
    FilterPipeline {
        filters: vec![Filter {
            id: FILTER_SZIP,
            flags: FLAG_OPTIONAL,
            cd_values: vec![32 | 1 | 128, pixels_per_block],
            name: None,
        }],
    }
}

fn so(scale_type: ScaleType, factor: i32) -> FilterPipeline {
    FilterPipeline::scaleoffset(scale_type, factor).unwrap()
}

fn two(p: FilterPipeline, q: FilterPipeline) -> FilterPipeline {
    FilterPipeline {
        filters: p.filters.into_iter().chain(q.filters).collect(),
    }
}

/// name, datatype, chunk, pipeline, host-order fill value
type Case = (
    &'static str,
    DatatypeMessage,
    Vec<u64>,
    FilterPipeline,
    Option<Vec<u8>>,
);

fn cases() -> Vec<Case> {
    use ByteOrder::{BigEndian as Be, LittleEndian as Le};
    let shuffle = FilterPipeline::shuffle;
    let nbit = FilterPipeline::nbit;
    let i3 = int(3, Le, true, 0, 24);
    let cmpd = || {
        compound(
            10,
            vec![
                ("a", 0, DatatypeMessage::i16_type()),
                ("b", 2, DatatypeMessage::f64_type()),
            ],
        )
    };
    let enum16 = DatatypeMessage::enumeration(
        DatatypeMessage::i16_type(),
        vec![
            EnumMember {
                name: "A".into(),
                value: 0i16.to_le_bytes().to_vec(),
            },
            EnumMember {
                name: "B".into(),
                value: 1i16.to_le_bytes().to_vec(),
            },
        ],
    );
    vec![
        (
            "sh_u1",
            DatatypeMessage::u8_type(),
            vec![8],
            shuffle(),
            None,
        ),
        (
            "sh_i4be_deflate",
            be(DatatypeMessage::i32_type()),
            vec![8],
            FilterPipeline::shuffle_deflate(6),
            None,
        ),
        ("sh_cmpd", cmpd(), vec![4], shuffle(), None),
        (
            "sh_arr",
            DatatypeMessage::array(vec![3], DatatypeMessage::u16_type()),
            vec![4],
            shuffle(),
            None,
        ),
        (
            "sh_str",
            DatatypeMessage::fixed_string(5),
            vec![4],
            shuffle(),
            None,
        ),
        (
            "sh_twice",
            DatatypeMessage::i16_type(),
            vec![8],
            two(shuffle(), shuffle()),
            None,
        ),
        ("nb_i4", DatatypeMessage::i32_type(), vec![8], nbit(), None),
        ("nb_u12be", int(2, Be, false, 2, 12), vec![6], nbit(), None),
        ("nb_f4", DatatypeMessage::f32_type(), vec![8], nbit(), None),
        (
            "nb_cmpd",
            compound(
                15,
                vec![
                    ("a", 0, int(2, Le, true, 0, 10)),
                    ("b", 2, DatatypeMessage::f64_type()),
                    ("c", 10, DatatypeMessage::fixed_string(3)),
                    (
                        "d",
                        13,
                        DatatypeMessage::array(vec![2], DatatypeMessage::u8_type()),
                    ),
                ],
            ),
            vec![4],
            nbit(),
            None,
        ),
        (
            "nb_arr",
            DatatypeMessage::array(vec![3], int(4, Be, true, 4, 20)),
            vec![4],
            nbit(),
            None,
        ),
        ("nb_enum", enum16, vec![4], nbit(), None),
        (
            "nb_str",
            DatatypeMessage::fixed_string(4),
            vec![4],
            nbit(),
            None,
        ),
        (
            "nb_cmpd_vlen",
            compound(
                44,
                vec![
                    ("a", 0, DatatypeMessage::i32_type()),
                    ("s", 4, DatatypeMessage::vlen_string_utf8()),
                    ("v", 28, DatatypeMessage::vlen_bytes()),
                ],
            ),
            vec![4],
            nbit(),
            None,
        ),
        (
            "nb_shuffle",
            int(2, Le, false, 0, 9),
            vec![8],
            two(nbit(), shuffle()),
            None,
        ),
        (
            "so_i4",
            DatatypeMessage::i32_type(),
            vec![8],
            so(ScaleType::Int, 0),
            None,
        ),
        (
            "so_u2be",
            be(DatatypeMessage::u16_type()),
            vec![8],
            so(ScaleType::Int, 4),
            None,
        ),
        (
            "so_f4",
            DatatypeMessage::f32_type(),
            vec![8],
            so(ScaleType::FloatDScale, 3),
            None,
        ),
        (
            "so_f8be",
            be(DatatypeMessage::f64_type()),
            vec![4],
            so(ScaleType::FloatDScale, 2),
            None,
        ),
        (
            "so_i8_fill",
            DatatypeMessage::i64_type(),
            vec![8],
            so(ScaleType::Int, 0),
            Some((-5i64).to_le_bytes().to_vec()),
        ),
        (
            "so_u1_fill",
            DatatypeMessage::u8_type(),
            vec![8],
            so(ScaleType::Int, 0),
            Some(vec![200]),
        ),
        (
            "so_f8_fill",
            DatatypeMessage::f64_type(),
            vec![4],
            so(ScaleType::FloatDScale, 2),
            Some(1.5f64.to_le_bytes().to_vec()),
        ),
        (
            "so_i2be_fill",
            be(DatatypeMessage::i16_type()),
            vec![4],
            so(ScaleType::Int, 0),
            Some((-300i16).to_le_bytes().to_vec()),
        ),
        (
            "so_f4be_fill",
            be(DatatypeMessage::f32_type()),
            vec![4],
            so(ScaleType::FloatDScale, 1),
            Some(2.25f32.to_le_bytes().to_vec()),
        ),
        (
            "sz_i2",
            DatatypeMessage::i16_type(),
            vec![100],
            szip(8),
            None,
        ),
        (
            "sz_f4be",
            be(DatatypeMessage::f32_type()),
            vec![10, 50],
            szip(32),
            None,
        ),
        (
            "sz_i4_narrow",
            DatatypeMessage::i32_type(),
            vec![8, 4],
            szip(8),
            None,
        ),
        (
            "sz_f8_long",
            DatatypeMessage::f64_type(),
            vec![5000],
            szip(32),
            None,
        ),
        ("sz_u12", int(2, Le, false, 0, 12), vec![64], szip(16), None),
        (
            "sz_u12_off",
            int(2, Le, false, 2, 12),
            vec![64],
            szip(16),
            None,
        ),
        ("sz_i3", i3, vec![32], szip(8), None),
        (
            "sz_arr",
            DatatypeMessage::array(vec![2], DatatypeMessage::i32_type()),
            vec![16],
            szip(8),
            None,
        ),
    ]
}

fn refused() -> Vec<Case> {
    use ByteOrder::LittleEndian as Le;
    let cmpd = || {
        compound(
            10,
            vec![
                ("a", 0, DatatypeMessage::i16_type()),
                ("b", 2, DatatypeMessage::f64_type()),
            ],
        )
    };
    vec![
        (
            "nb_arr_vseq",
            DatatypeMessage::array(vec![2], DatatypeMessage::vlen_bytes()),
            vec![4],
            FilterPipeline::nbit(),
            None,
        ),
        (
            "nb_arr_vstr",
            DatatypeMessage::array(vec![2], DatatypeMessage::vlen_string_utf8()),
            vec![4],
            FilterPipeline::nbit(),
            None,
        ),
        ("so_cmpd", cmpd(), vec![4], so(ScaleType::Int, 0), None),
        (
            "so_i3",
            int(3, Le, true, 0, 24),
            vec![4],
            so(ScaleType::Int, 0),
            None,
        ),
        (
            "so_f2",
            DatatypeMessage::f16_type(),
            vec![4],
            so(ScaleType::FloatDScale, 2),
            None,
        ),
        (
            "sz_u1_short",
            DatatypeMessage::u8_type(),
            vec![4],
            szip(8),
            None,
        ),
        ("sz_cmpd", cmpd(), vec![4], szip(8), None),
    ]
}

/// Two chunks along the first dimension, or one when the chunk is long.
fn shape(chunk: &[u64]) -> Vec<u64> {
    let mut shape = chunk.to_vec();
    if chunk[chunk.len() - 1] < 1000 {
        shape[0] *= 2;
    }
    shape
}

/// Created but not written by the generator.
const UNWRITTEN: [&str; 3] = ["nb_cmpd_vlen", "nb_enum", "sz_i3"];

/// Per dataset: its stored filter pipeline message, as hex, then what
/// libhdf5 reads of it.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        pline = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x0B]
        try:
            value = repr(f[name][()].tolist())
        except Exception as e:
            value = "unreadable: " + type(e).__name__
        print(name, pline.hex(), value)
"#;

/// The fixture's stored element image of `name`, its chunks unfiltered
/// through the pipeline libhdf5 stored: the image `write_raw_bytes` takes,
/// before any conversion of a reduced-precision type.
fn stored_image(fixture: &H5File, name: &str, chunk: &[u64]) -> Vec<u8> {
    let d = fixture.dataset(name).unwrap();
    let pipeline = FilterPipeline {
        filters: d.filters().unwrap(),
    };
    let chunks = shape(chunk)[0] / chunk[0];
    let mut image = Vec::new();
    for c in 0..chunks {
        let mut coords = vec![0; chunk.len()];
        coords[0] = c;
        let (raw, mask) = d.read_chunk_raw_at(&coords).unwrap();
        image.extend(reverse_filters_masked(&pipeline, &raw, mask).unwrap());
    }
    image
}

#[test]
fn the_builder_fills_in_what_libhdf5_set_local_does() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_filter_set_local_{}.h5",
        std::process::id()
    )));
    let fixture = H5File::open(FIXTURE).unwrap();
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&ours.0)
        .unwrap();
    let cases = cases();
    for (name, dt, chunk, pipeline, fill) in &cases {
        let mut b = file
            .new_dataset::<u8>()
            .datatype(dt.clone())
            .shape(shape(chunk))
            .chunk(chunk)
            .filter_pipeline(pipeline.clone());
        if let Some(fill) = fill {
            b = b.fill_value_bytes(fill);
        }
        let d = b.create(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        if !UNWRITTEN.contains(name) {
            d.write_raw_bytes(&stored_image(&fixture, name, chunk))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
    for (name, dt, chunk, pipeline, fill) in refused() {
        let mut b = file
            .new_dataset::<u8>()
            .datatype(dt)
            .shape(shape(&chunk))
            .chunk(&chunk)
            .filter_pipeline(pipeline);
        if let Some(fill) = fill {
            b = b.fill_value_bytes(&fill);
        }
        assert!(b.create(name).is_err(), "{name}: set_local took it");
        assert!(file.dataset(name).is_err(), "{name}: left behind");
    }
    file.close().unwrap();

    let names: Vec<&str> = cases.iter().map(|c| c.0).collect();
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let describe = |path: &str| {
            let out = std::process::Command::new(py)
                .args(["-I", "-c", DESCRIBE, path])
                .args(&names)
                .output()
                .expect("failed to spawn python");
            assert!(
                out.status.success(),
                "{py} on {path}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap()
        };
        let (got, want) = (describe(ours.0.to_str().unwrap()), describe(FIXTURE));
        for (g, w) in got.lines().zip(want.lines()) {
            assert_eq!(g, w, "{py}");
        }
        assert_eq!(got.lines().count(), want.lines().count(), "{py}");
    }
}
