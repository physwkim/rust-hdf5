//! One rank covers a dataspace's current and maximum dimensions in
//! `H5Screate_simple`, so a scalar's only maximum is a rank-0 one, which
//! `H5S_set_extent_simple` drops (H5S.c:1274-1278 at eeba6ab8). The builder
//! takes that one, under every layout, as the scalar of
//! `fixtures/gen_scalar_max_shape.py`, and refuses a maximum of any other
//! rank, scalar or not, which it used to drop.

use rust_hdf5::{H5File, LibverBound, Selection};

const FIXTURE: &str = "tests/fixtures/scalar_max_shape.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const LAYOUTS: [&str; 4] = ["contiguous", "compact", "external", "virtual"];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "rust_hdf5_scalar_max_shape_{label}_{}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// `layout` with `shape` and maximum `max`, named `name`; the source of a
/// virtual one is "src", of the same shape.
fn create(
    file: &H5File,
    layout: &str,
    shape: &[u64],
    max: &[Option<u64>],
    name: &str,
) -> rust_hdf5::Result<rust_hdf5::H5Dataset> {
    let b = file.new_dataset::<i32>().shape(shape).max_shape(max);
    match layout {
        "compact" => b.compact(),
        "external" => b.external(&[("s.raw", 0, 64)]),
        "virtual" => b.virtual_mapping(Selection::All, ".", "src", shape, Selection::All),
        "chunked" => b.chunk(&[2]),
        _ => b,
    }
    .create(name)
}

#[test]
fn a_maximum_of_another_rank_is_refused() {
    let ours = Scratch::new("refused");
    let file = H5File::create(&ours.0).unwrap();
    file.new_dataset::<i32>().scalar().create("src").unwrap();
    let maxima: [&[Option<u64>]; 3] = [&[Some(4)], &[None], &[Some(1)]];
    for layout in LAYOUTS {
        for max in maxima {
            let made = create(&file, layout, &[], max, &format!("{layout}{max:?}"));
            assert!(made.is_err(), "scalar {layout} took {max:?}");
        }
    }
    for layout in LAYOUTS.into_iter().chain(["chunked"]) {
        let made = create(&file, layout, &[4], &[Some(4), Some(9)], layout);
        assert!(made.is_err(), "[4] {layout} took [4, 9]");
    }
    assert_eq!(file.dataset_names().unwrap(), ["src"]);
}

/// Per dataset: its dataspace message, as hex, then libhdf5's extent class
/// and maximum shape.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        space = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x01]
        d = f[name]
        print(name, space.hex(), d.id.get_space().get_simple_extent_type(), d.maxshape)
"#;

#[test]
fn a_rank_0_maximum_is_stored_as_libhdf5_stores_it() {
    let ours = Scratch::new("rank0");
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&ours.0)
        .unwrap();
    let ds = file.new_dataset::<i32>().scalar().create("src").unwrap();
    ds.write_raw(&[7]).unwrap();
    for layout in LAYOUTS {
        let d = create(&file, layout, &[], &[], layout).unwrap_or_else(|e| panic!("{layout}: {e}"));
        assert!(d.max_shape().unwrap().is_empty(), "{layout}");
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
                .args(LAYOUTS)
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
