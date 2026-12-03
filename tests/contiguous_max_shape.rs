//! A contiguous dataset cannot grow: `H5D__contig_construct` refuses a
//! maximum dimension above the current one (H5Dcontig.c:455-457 at
//! eeba6ab8), and `H5Screate_simple` one below it; external storage is
//! exempt. A maximum equal to the shape is stored as libhdf5 stores it, in
//! the twin from `fixtures/gen_contiguous_max_shape.py`.

use rust_hdf5::format::messages::external_file_list::UNLIMITED;
use rust_hdf5::{H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/contiguous_max_shape.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "rust_hdf5_contiguous_max_shape_{label}_{}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn a_contiguous_dataset_that_could_grow_is_refused() {
    let ours = Scratch::new("refused");
    let file = H5File::create(&ours.0).unwrap();
    let cases = [
        ("grow", [4], [Some(8)]),
        ("unlimited", [0], [None]),
        ("shrink", [4], [Some(2)]),
    ];
    for (name, shape, max) in cases {
        let made = file
            .new_dataset::<i32>()
            .shape(shape)
            .max_shape(&max)
            .create(name);
        assert!(made.is_err(), "{name}: a contiguous dataset took {max:?}");
    }
    assert!(file.dataset_names().unwrap().is_empty());
    file.new_dataset::<i32>()
        .shape([0])
        .max_shape(&[None])
        .external(&[("grows.raw", 0, UNLIMITED)])
        .create("external")
        .expect("external storage may grow");
}

/// The dataspace message each dataset stores, as hex, then the maximum
/// shape libhdf5 opens it with.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in ["same", "nomax"]:
        space = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x01]
        print(name, space.hex(), f[name].maxshape)
"#;

#[test]
fn a_fixed_maximum_is_stored_as_libhdf5_stores_it() {
    let ours = Scratch::new("fixed");
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&ours.0)
        .unwrap();
    for (name, max) in [("same", Some([Some(4)])), ("nomax", None)] {
        let mut b = file.new_dataset::<i32>().shape([4]);
        if let Some(max) = max {
            b = b.max_shape(&max);
        }
        b.create(name).unwrap();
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
