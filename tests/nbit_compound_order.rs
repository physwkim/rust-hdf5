//! nbit's parameters walk a compound in the order `H5T_set_loc` leaves it:
//! by offset for a compound that holds a variable-length or reference type
//! (H5T.c:6948-6949 at eeba6ab8), as inserted for any other. The builder
//! makes the datasets of `fixtures/gen_nbit_compound_order.py` with members
//! in the same insertion order; libhdf5 1.14.6 and 2.0 find the same stored
//! pipeline message, and write and read back the fixture's rows through it.

#![cfg(feature = "deflate")]

use rust_hdf5::format::messages::datatype::{CompoundMember, DatatypeMessage, ReferenceKind};
use rust_hdf5::{FilterPipeline, H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/nbit_compound_order.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const WRITTEN: [&str; 3] = ["vl", "plain", "nested_vl"];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_nbit_compound_order_{tag}_{}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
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

fn i32_bits(precision: u16) -> DatatypeMessage {
    let DatatypeMessage::FixedPoint {
        size,
        byte_order,
        signed,
        bit_offset,
        lsb_pad,
        msb_pad,
        ..
    } = DatatypeMessage::i32_type()
    else {
        unreachable!()
    };
    DatatypeMessage::FixedPoint {
        size,
        byte_order,
        signed,
        bit_offset,
        bit_precision: precision,
        lsb_pad,
        msb_pad,
    }
}

fn cases() -> Vec<(&'static str, DatatypeMessage)> {
    let i32t = DatatypeMessage::i32_type;
    let vseq = DatatypeMessage::vlen_bytes;
    let inner = compound(
        28,
        vec![("v", 8, vseq()), ("a", 0, i32t()), ("b", 24, i32t())],
    );
    vec![
        (
            "vl",
            compound(
                28,
                vec![
                    ("v", 8, vseq()),
                    ("a", 0, i32_bits(20)),
                    ("b", 24, i32t()),
                    ("c", 4, i32t()),
                ],
            ),
        ),
        (
            "plain",
            compound(
                12,
                vec![
                    ("b", 8, i32t()),
                    ("a", 0, i32_bits(20)),
                    ("c", 4, DatatypeMessage::i16_type()),
                ],
            ),
        ),
        (
            "ref",
            compound(
                16,
                vec![
                    (
                        "r",
                        8,
                        DatatypeMessage::Reference {
                            size: 8,
                            kind: ReferenceKind::Object1,
                        },
                    ),
                    ("a", 0, i32t()),
                    ("c", 4, DatatypeMessage::i16_type()),
                ],
            ),
        ),
        (
            "nested_vl",
            compound(32, vec![("n", 4, inner), ("z", 0, i32t())]),
        ),
    ]
}

fn python(py: &str, script: &str, args: &[&str]) -> String {
    let out = std::process::Command::new(py)
        .args(["-I", "-c", script])
        .args(args)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py} {args:?}: {:?} {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// Each dataset's stored filter pipeline message, as hex.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        print(name, dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x0B].hex())
"#;

/// Write the fixture's rows into argv[2], then say whether each reads back.
const COPY_ROWS: &str = r#"
import sys, h5py
with h5py.File(sys.argv[1], "r") as src, h5py.File(sys.argv[2], "r+") as dst:
    for name in sys.argv[3:]:
        dst[name][...] = src[name][()]
with h5py.File(sys.argv[1], "r") as src, h5py.File(sys.argv[2], "r") as dst:
    for name in sys.argv[3:]:
        print(name, repr(dst[name][()].tolist()) == repr(src[name][()].tolist()))
"#;

#[test]
fn nbit_walks_a_compound_in_the_order_libhdf5_locates_it() {
    let ours = Scratch::new("ours");
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&ours.0)
        .unwrap();
    let cases = cases();
    for (name, dt) in &cases {
        file.new_dataset::<u8>()
            .datatype(dt.clone())
            .shape([8])
            .chunk(&[4])
            .filter_pipeline(FilterPipeline::nbit())
            .create(name)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    file.close().unwrap();

    let names: Vec<&str> = cases.iter().map(|c| c.0).collect();
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let describe = |path: &str| {
            let mut args = vec![path];
            args.extend(&names);
            python(py, DESCRIBE, &args)
        };
        assert_eq!(
            describe(ours.0.to_str().unwrap()),
            describe(FIXTURE),
            "{py}"
        );

        let target = Scratch::new("written");
        std::fs::copy(&ours.0, &target.0).unwrap();
        let mut args = vec![FIXTURE, target.0.to_str().unwrap()];
        args.extend(WRITTEN);
        let read_back = python(py, COPY_ROWS, &args);
        for name in WRITTEN {
            assert!(
                read_back.lines().any(|l| l == format!("{name} True")),
                "{py}: {read_back}"
            );
        }
    }
}
