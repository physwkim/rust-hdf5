//! A dataset whose datatype holds a variable-length type at any depth takes
//! no fill time NEVER, and its default IFSET is stored as ALLOC
//! (`H5D__update_oh_info`, H5Dint.c:930-943 at eeba6ab8), in libhdf5 1.14.6
//! and 2.0 alike, as `fixtures/gen_vlen_fill_time.py` checks. The builder
//! refuses NEVER before the dataset exists, with a NULL or a simple
//! dataspace, and stores the fill value messages libhdf5 stores.

use rust_hdf5::format::messages::datatype::{CompoundMember, DatatypeMessage};
use rust_hdf5::{FillTime, H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/vlen_fill_time.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const NAMES: [&str; 4] = ["vstr", "cmpd", "arr", "i4"];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn datatype(name: &str) -> DatatypeMessage {
    let vstr = DatatypeMessage::vlen_string_utf8();
    match name {
        "vstr" => vstr,
        "vbytes" => DatatypeMessage::vlen_bytes(),
        "cmpd" => DatatypeMessage::compound(
            4 + vstr.element_size(),
            vec![
                CompoundMember {
                    name: "a".into(),
                    offset: 0,
                    datatype: DatatypeMessage::i32_type(),
                },
                CompoundMember {
                    name: "s".into(),
                    offset: 4,
                    datatype: vstr,
                },
            ],
        ),
        "arr" => DatatypeMessage::array(vec![2], vstr),
        _ => DatatypeMessage::i32_type(),
    }
}

fn scratch(tag: &str) -> Scratch {
    Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_vlen_fill_time_{tag}_{}.h5",
        std::process::id()
    )))
}

#[test]
fn a_variable_length_dataset_takes_no_fill_time_never() {
    let ours = scratch("never");
    let file = H5File::create(&ours.0).unwrap();
    for name in ["vstr", "vbytes", "cmpd", "arr"] {
        for null in [true, false] {
            let b = file
                .new_dataset::<i32>()
                .datatype(datatype(name))
                .fill_time(FillTime::Never);
            let b = if null { b.null() } else { b.shape([2]) };
            let Err(err) = b.create("never") else {
                panic!("{name}: NEVER was taken");
            };
            assert!(err.to_string().contains("NEVER"), "{name}: {err}");
            assert!(file.dataset("never").is_err(), "{name}: left behind");
        }
    }
    let d = file
        .new_dataset::<i32>()
        .shape([2])
        .fill_time(FillTime::Never)
        .create("i4")
        .unwrap();
    assert_eq!(d.fill_time().unwrap(), FillTime::Never);
}

/// Per dataset: its fill value message, as hex, then libhdf5's fill time.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        fill = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x05]
        print(name, fill.hex(), f[name].id.get_create_plist().get_fill_time())
"#;

#[test]
fn a_variable_length_dataset_stores_alloc_as_libhdf5_does() {
    let file = H5File::open(FIXTURE).unwrap();
    for name in NAMES {
        let want = if name == "i4" {
            FillTime::IfSet
        } else {
            FillTime::Alloc
        };
        assert_eq!(
            file.dataset(name).unwrap().fill_time().unwrap(),
            want,
            "{name}"
        );
    }

    let ours = scratch("alloc");
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&ours.0)
        .unwrap();
    for name in NAMES {
        file.new_dataset::<i32>()
            .datatype(datatype(name))
            .shape([2])
            .create(name)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    file.close().unwrap();

    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let describe = |path: &str| {
            let out = std::process::Command::new(py)
                .args(["-I", "-c", DESCRIBE, path])
                .args(NAMES)
                .output()
                .expect("failed to spawn python");
            assert!(
                out.status.success(),
                "{py} on {path}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap()
        };
        assert_eq!(
            describe(ours.0.to_str().unwrap()),
            describe(FIXTURE),
            "{py}"
        );
    }
}
