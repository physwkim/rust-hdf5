//! A NULL dataspace takes a fill value and a fill time: libhdf5 1.14.6 and
//! 2.0 store them as for any dataset of the layout, since the fill checks of
//! `H5D__update_oh_info` (H5Dint.c:925-962 at eeba6ab8) never look at the
//! dataspace, and read the dataset back as no element.
//! The datasets of `fixtures/gen_null_dataspace_fill.py` are read by the
//! crate, made again by the builder, and compared as both libhdf5 versions
//! open them and as their fill messages are stored, before and after a
//! read-write reopen.

use rust_hdf5::dataset::{FillTime, FillValue};
use rust_hdf5::{H5File, LibverBound, Selection};

const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const LAYOUTS: [&str; 4] = ["contiguous", "compact", "external", "virtual"];
const FILLS: [&str; 4] = ["value", "alloc", "never", "value_never"];
const BOUNDS: [(&str, LibverBound); 2] = [
    ("earliest", LibverBound::Earliest),
    ("latest", LibverBound::V114),
];

fn fixture(bound: &str) -> String {
    format!("tests/fixtures/null_dataspace_fill_{bound}.h5")
}

fn names() -> impl Iterator<Item = (String, &'static str)> {
    LAYOUTS.iter().flat_map(|layout| {
        FILLS
            .iter()
            .map(move |fill| (format!("{layout}.{fill}"), *fill))
    })
}

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "rust_hdf5_null_dataspace_fill_{label}_{}.h5",
            std::process::id()
        )))
    }

    fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn reads_as_null_with_fill(file: &H5File, name: &str, fill: &str) {
    let d = file.dataset(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(d.is_null(), "{name}");
    assert!(d.read_raw::<i32>().unwrap().is_empty(), "{name}");
    let value = if fill.contains("value") {
        FillValue::UserDefined(5i32.to_le_bytes().to_vec())
    } else {
        FillValue::Default
    };
    assert_eq!(d.fill_value().unwrap(), value, "{name}");
    let time = match fill {
        "alloc" => FillTime::Alloc,
        "never" | "value_never" => FillTime::Never,
        _ => FillTime::IfSet,
    };
    assert_eq!(d.fill_time().unwrap(), time, "{name}");
}

/// Per dataset: its old fill value message, its fill value message, then
/// libhdf5's fill value state, fill time and allocation time, and whether
/// it reads as an empty selection.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        kinds = {}
        for kind, body in messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr):
            kinds.setdefault(kind, body)
        p = f[name].id.get_create_plist()
        print(name, kinds[0x04].hex() if 0x04 in kinds else "-", kinds[0x05].hex(),
              p.fill_value_defined(), p.get_fill_time(), p.get_alloc_time(),
              isinstance(f[name][()], h5py.Empty))
"#;

fn describe(py: &str, path: &str) -> String {
    let names: Vec<String> = names().map(|(n, _)| n).collect();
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
}

/// A read-write copy of `path`, opened and closed by the crate.
fn reopened(path: &str, label: &str) -> Scratch {
    let copy = Scratch::new(label);
    std::fs::copy(path, &copy.0).unwrap();
    let file = H5File::open_rw(&copy.0).unwrap();
    for (name, fill) in names() {
        reads_as_null_with_fill(&file, &name, fill);
    }
    file.close().unwrap();
    copy
}

#[test]
fn the_crate_reads_the_fill_of_a_null_dataspace() {
    for (bound, _) in BOUNDS {
        let file = H5File::open(fixture(bound)).unwrap();
        for (name, fill) in names() {
            reads_as_null_with_fill(&file, &name, fill);
        }
    }
}

#[test]
fn the_builder_gives_a_null_dataspace_the_fill_libhdf5_does() {
    for (bound, libver) in BOUNDS {
        let ours = Scratch::new(bound);
        let file = H5File::options().libver(libver).create(&ours.0).unwrap();
        file.new_dataset::<i32>()
            .shape([0])
            .max_shape(&[None])
            .chunk(&[1])
            .create("src_e")
            .unwrap();
        for layout in LAYOUTS {
            for fill in FILLS {
                let b = file.new_dataset::<i32>().null();
                let b = match layout {
                    "compact" => b.compact(),
                    "external" => b.external(&[("n.raw", 0, 16)]),
                    "virtual" => {
                        b.virtual_mapping(Selection::All, ".", "src_e", [0u64], Selection::All)
                    }
                    _ => b,
                };
                let b = if fill.contains("value") {
                    b.fill_value(5)
                } else {
                    b
                };
                let b = match fill {
                    "alloc" => b.fill_time(FillTime::Alloc),
                    "never" | "value_never" => b.fill_time(FillTime::Never),
                    _ => b,
                };
                let name = format!("{layout}.{fill}");
                b.create(&name)
                    .unwrap_or_else(|e| panic!("{bound} {name}: {e}"));
            }
        }
        file.close().unwrap();
        let file = H5File::open(&ours.0).unwrap();
        for (name, fill) in names() {
            reads_as_null_with_fill(&file, &name, fill);
        }
        drop(file);

        let theirs = fixture(bound);
        let ours_reopened = reopened(ours.path(), &format!("{bound}_ours_reopened"));
        let theirs_reopened = reopened(&theirs, &format!("{bound}_theirs_reopened"));
        let found: Vec<_> = PYTHONS
            .iter()
            .filter(|p| std::path::Path::new(p).exists())
            .collect();
        if found.is_empty() {
            eprintln!("skipping the libhdf5 comparison: no pinned python present");
        }
        for py in found {
            let expected = describe(py, &theirs);
            for path in [ours.path(), ours_reopened.path(), theirs_reopened.path()] {
                assert_eq!(describe(py, path), expected, "{py} on {path}");
            }
        }
    }
}
