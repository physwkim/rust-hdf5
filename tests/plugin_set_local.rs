//! At create the bitshuffle, blosc and blosc2 filters of hdf5plugin 6.0.0
//! and h5py's LZF filter fill in parameters from the dataset's type and
//! chunk through their set_local callbacks. The builder makes every dataset
//! of `fixtures/gen_plugin_set_local.py` whose codec this build has again
//! from the options h5py passed to `H5Pset_filter`, and refuses the others;
//! it writes the fixture's elements, and libhdf5 1.14.6 and 2.0 find the
//! same stored pipeline message and read the same values. The options
//! bitshuffle's set_local refuses are refused.

use rust_hdf5::format::messages::datatype::{ByteOrder, CompoundMember, DatatypeMessage};
use rust_hdf5::format::messages::filter::{
    Filter, FILTER_BLOSC, FILTER_BLOSC2, FILTER_BSHUF, FILTER_LZF, FLAG_OPTIONAL,
};
use rust_hdf5::{FilterPipeline, H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/plugin_set_local.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
/// The hdf5plugin install whose filters libhdf5 2.0 borrows
/// (`fixtures/plugin_filters.py`).
const PLUGINS: &str =
    "/home/stevek/micromamba/envs/tomo/lib/python3.12/site-packages/hdf5plugin/plugins";

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn f64_be() -> DatatypeMessage {
    let DatatypeMessage::FloatingPoint {
        size,
        sign_location,
        bit_offset,
        bit_precision,
        exponent_location,
        exponent_size,
        mantissa_location,
        mantissa_size,
        exponent_bias,
        lsb_pad,
        msb_pad,
        internal_pad,
        normalization,
        ..
    } = DatatypeMessage::f64_type()
    else {
        unreachable!()
    };
    DatatypeMessage::FloatingPoint {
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
        lsb_pad,
        msb_pad,
        internal_pad,
        normalization,
    }
}

fn cmpd() -> DatatypeMessage {
    let member = |name: &str, offset, datatype| CompoundMember {
        name: name.into(),
        offset,
        datatype,
    };
    DatatypeMessage::compound(
        10,
        vec![
            member("a", 0, DatatypeMessage::i16_type()),
            member("b", 2, DatatypeMessage::f64_type()),
        ],
    )
}

/// The filters of a case, each as `H5Pset_filter(id, H5Z_FLAG_OPTIONAL,
/// options)` appends it.
fn pipeline(filters: &[(u16, &[u32])]) -> FilterPipeline {
    FilterPipeline {
        filters: filters
            .iter()
            .map(|&(id, options)| Filter {
                id,
                flags: FLAG_OPTIONAL,
                cd_values: options.to_vec(),
                name: None,
            })
            .collect(),
    }
}

const BSHUF_NONE: &[u32] = &[0, 0];
const BSHUF_LZ4: &[u32] = &[0, 2];
const BLOSC_LZ4: &[u32] = &[0, 0, 0, 0, 5, 1, 1];
const BLOSC2_BLOSCLZ: &[u32] = &[0, 0, 0, 0, 5, 1, 0];

type Case = (&'static str, DatatypeMessage, Vec<u64>, FilterPipeline);

fn cases() -> Vec<Case> {
    use DatatypeMessage as D;
    let arr = |base: DatatypeMessage, n| D::array(vec![n], base);
    vec![
        (
            "bs_u1",
            D::u8_type(),
            vec![8],
            pipeline(&[(FILTER_BSHUF, BSHUF_NONE)]),
        ),
        (
            "bs_i4_lz4",
            D::i32_type(),
            vec![16],
            pipeline(&[(FILTER_BSHUF, BSHUF_LZ4)]),
        ),
        (
            "bs_f8be_lz4_2d",
            f64_be(),
            vec![4, 4],
            pipeline(&[(FILTER_BSHUF, BSHUF_LZ4)]),
        ),
        (
            "bs_arr_lz4",
            arr(D::u16_type(), 3),
            vec![8],
            pipeline(&[(FILTER_BSHUF, BSHUF_LZ4)]),
        ),
        (
            "bs_cmpd",
            cmpd(),
            vec![8],
            pipeline(&[(FILTER_BSHUF, BSHUF_NONE)]),
        ),
        (
            "bs_block16",
            D::i32_type(),
            vec![32],
            pipeline(&[(FILTER_BSHUF, &[16, 2])]),
        ),
        (
            "bs_zstd",
            D::i16_type(),
            vec![8],
            pipeline(&[(FILTER_BSHUF, &[0, 3, 3])]),
        ),
        (
            "bs_bare",
            D::i32_type(),
            vec![8],
            pipeline(&[(FILTER_BSHUF, &[])]),
        ),
        (
            "bs_twice",
            D::i16_type(),
            vec![8],
            pipeline(&[(FILTER_BSHUF, BSHUF_NONE), (FILTER_BSHUF, BSHUF_NONE)]),
        ),
        (
            "bl_i4",
            D::i32_type(),
            vec![8],
            pipeline(&[(FILTER_BLOSC, BLOSC_LZ4)]),
        ),
        (
            "bl_f8_2d",
            D::f64_type(),
            vec![4, 3],
            pipeline(&[(FILTER_BLOSC, &[0, 0, 0, 0, 9, 0, 0])]),
        ),
        (
            "bl_arr",
            arr(D::u16_type(), 3),
            vec![4],
            pipeline(&[(FILTER_BLOSC, BLOSC_LZ4)]),
        ),
        (
            "bl_wide",
            D::fixed_string(300),
            vec![4],
            pipeline(&[(FILTER_BLOSC, &[0, 0, 0, 0, 5, 2, 1])]),
        ),
        (
            "bl_bare",
            D::i16_type(),
            vec![8],
            pipeline(&[(FILTER_BLOSC, &[])]),
        ),
        (
            "b2_i4",
            D::i32_type(),
            vec![8],
            pipeline(&[(FILTER_BLOSC2, BLOSC2_BLOSCLZ)]),
        ),
        (
            "b2_f4_2d",
            D::f32_type(),
            vec![4, 3],
            pipeline(&[(FILTER_BLOSC2, BLOSC2_BLOSCLZ)]),
        ),
        (
            "b2_arr_3d",
            arr(D::i16_type(), 2),
            vec![2, 3, 4],
            pipeline(&[(FILTER_BLOSC2, &[0, 0, 0, 0, 7, 2, 1])]),
        ),
        (
            "b2_bare_2d",
            D::u8_type(),
            vec![4, 4],
            pipeline(&[(FILTER_BLOSC2, &[])]),
        ),
        (
            "lzf_i4",
            D::i32_type(),
            vec![8],
            pipeline(&[(FILTER_LZF, &[])]),
        ),
        (
            "lzf_f8be_2d",
            f64_be(),
            vec![4, 4],
            pipeline(&[(FILTER_LZF, &[])]),
        ),
        ("lzf_cmpd", cmpd(), vec![4], pipeline(&[(FILTER_LZF, &[])])),
        (
            "lzf_kept",
            D::u16_type(),
            vec![8],
            pipeline(&[(FILTER_LZF, &[7, 9])]),
        ),
        (
            "bs_fill",
            D::i32_type(),
            vec![8],
            pipeline(&[(FILTER_BSHUF, BSHUF_LZ4)]),
        ),
    ]
}

const FILL: (&str, i32) = ("bs_fill", -1);

/// Created but not written by the generator.
const UNWRITTEN: [&str; 6] = [
    "bs_zstd",
    "bs_twice",
    "b2_i4",
    "b2_f4_2d",
    "b2_arr_3d",
    "b2_bare_2d",
];

/// Whether this build decodes and encodes every filter of `pipeline`.
fn coded(pipeline: &FilterPipeline) -> bool {
    pipeline.filters.iter().all(|f| match f.id {
        FILTER_BLOSC | FILTER_BLOSC2 => cfg!(feature = "blosc"),
        FILTER_BSHUF if f.cd_values.get(1) == Some(&2) => cfg!(feature = "lz4"),
        FILTER_BSHUF if f.cd_values.get(1) == Some(&3) => cfg!(feature = "zstd"),
        _ => true,
    })
}

fn shape(chunk: &[u64]) -> Vec<u64> {
    let mut shape = chunk.to_vec();
    shape[0] *= 2;
    shape
}

/// Per dataset: each filter of its stored filter pipeline message (a
/// version 1 message, `H5O__pline_decode`) as its id, flags and parameter
/// bytes in hex, then what libhdf5 reads of it. The filter's name is left
/// out: libhdf5 writes a plugin's registered name there, the crate none.
const DESCRIBE: &str = r#"
import struct, sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
import plugin_filters
from layout_messages import messages
plugin_filters.register()
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        pline = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x0B]
        assert pline[0] == 1, pline[0]
        filters, at = [], 8
        for _ in range(pline[1]):
            fid, name_len, flags, ncd = struct.unpack_from("<4H", pline, at)
            at += 8 + (name_len + 7) // 8 * 8
            cd = pline[at:at + 4 * ncd]
            at += 4 * (ncd + ncd % 2)
            filters.append(f"{fid}/{flags}/{cd.hex()}")
        print(name, ",".join(filters), repr(f[name][()].tolist()))
"#;

#[test]
fn the_builder_fills_in_what_plugin_set_local_does() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_plugin_set_local_{}.h5",
        std::process::id()
    )));
    let fixture = H5File::open(FIXTURE).unwrap();
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&ours.0)
        .unwrap();
    let cases = cases();
    let mut written = Vec::new();
    for (name, dt, chunk, pipeline) in &cases {
        let mut b = file
            .new_dataset::<u8>()
            .datatype(dt.clone())
            .shape(shape(chunk))
            .chunk(chunk)
            .filter_pipeline(pipeline.clone());
        if *name == FILL.0 {
            b = b.fill_value_bytes(&FILL.1.to_le_bytes());
        }
        let made = b.create(name);
        if !coded(pipeline) {
            assert!(made.is_err(), "{name} was created without its codec");
            continue;
        }
        let d = made.unwrap_or_else(|e| panic!("{name}: {e}"));
        if !UNWRITTEN.contains(name) {
            let image = fixture.dataset(name).unwrap().read_raw_bytes().unwrap();
            d.write_raw_bytes(&image)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            written.push(*name);
        }
    }
    let refused = file
        .new_dataset::<u8>()
        .datatype(DatatypeMessage::i32_type())
        .shape([32])
        .chunk(&[16])
        .filter_pipeline(pipeline(&[(FILTER_BSHUF, &[12, 0])]))
        .create("bs_block12");
    assert!(refused.is_err(), "a block size of 12 was taken");
    assert!(file.dataset("bs_block12").is_err());
    file.close().unwrap();

    let names: Vec<&str> = cases.iter().filter(|c| coded(&c.3)).map(|c| c.0).collect();
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let describe = |path: &str| {
            let out = std::process::Command::new(py)
                .args(["-I", "-c", DESCRIBE, path])
                .args(&names)
                .env("HDF5PLUGIN_PLUGINS", PLUGINS)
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
        assert_eq!(got.lines().count(), names.len(), "{py}");
        for (g, w) in got.lines().zip(want.lines()) {
            let (g, w): (Vec<&str>, Vec<&str>) =
                (g.splitn(3, ' ').collect(), w.splitn(3, ' ').collect());
            assert_eq!(g[..2], w[..2], "{py}: stored pipeline");
            if written.contains(&g[0]) || UNWRITTEN.contains(&g[0]) {
                assert_eq!(g[2], w[2], "{py}: {} read back", g[0]);
            }
        }
    }
}
