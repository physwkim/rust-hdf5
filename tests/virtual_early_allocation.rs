//! A virtual dataset takes early allocation: `H5D__alloc_storage` allocates
//! nothing for one (H5Dint.c:2399-2406 at eeba6ab8), but libhdf5 1.14.6 and
//! 2.0 record the allocation time in its fill value message. The datasets of
//! `fixtures/gen_virtual_early_allocation.py` are read by the crate and made
//! again by the builder, and compared as both libhdf5 versions read them and
//! as their fill value messages are stored.

use rust_hdf5::dataset::AllocTime;
use rust_hdf5::{H5File, LibverBound, Selection};

const FIXTURE: &str = "tests/fixtures/virtual_early_allocation.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const NAMES: [&str; 4] = ["vds", "vds_scalar", "vds_null", "vds_late"];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn reads_as_libhdf5_does(file: &H5File) {
    for (name, want) in [
        ("vds", AllocTime::Early),
        ("vds_scalar", AllocTime::Early),
        ("vds_null", AllocTime::Early),
        ("vds_late", AllocTime::Incr),
    ] {
        let d = file.dataset(name).unwrap();
        assert_eq!(d.alloc_time().unwrap(), want, "{name}");
    }
    let read = |name: &str| file.dataset(name).unwrap().read_raw::<i32>().unwrap();
    assert_eq!(read("vds"), [1, 2, 3, 4]);
    assert_eq!(read("vds_scalar"), [7]);
    assert!(read("vds_null").is_empty());
}

/// Per dataset: its fill value message, as hex, then libhdf5's allocation
/// time and what it reads.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        d = f[name]
        fill = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x05]
        value = d[()]
        print(name, fill.hex(), d.id.get_create_plist().get_alloc_time(),
              "empty" if isinstance(value, h5py.Empty) else value.tolist())
"#;

#[test]
fn the_crate_reads_an_early_virtual_dataset() {
    reads_as_libhdf5_does(&H5File::open(FIXTURE).unwrap());
}

#[test]
fn the_builder_records_early_allocation_on_a_virtual_dataset() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_virtual_early_allocation_{}.h5",
        std::process::id()
    )));
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&ours.0)
        .unwrap();
    let ds = file.new_dataset::<i32>().shape([4]).create("src").unwrap();
    ds.write_raw(&[1, 2, 3, 4]).unwrap();
    let ds = file.new_dataset::<i32>().scalar().create("src_s").unwrap();
    ds.write_raw(&[7]).unwrap();
    file.new_dataset::<i32>()
        .shape([0])
        .max_shape(&[None])
        .chunk(&[1])
        .create("src_e")
        .unwrap();
    let vds = |name: &str, source: &str, source_shape: &[u64]| {
        let b = file.new_dataset::<i32>();
        let b = match name {
            "vds_scalar" => b.scalar(),
            "vds_null" => b.null(),
            _ => b.shape([4]),
        };
        let b = b.virtual_mapping(Selection::All, ".", source, source_shape, Selection::All);
        let b = if name == "vds_late" {
            b
        } else {
            b.early_allocation()
        };
        b.create(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    };
    vds("vds", "src", &[4]);
    vds("vds_scalar", "src_s", &[]);
    vds("vds_null", "src_e", &[0]);
    vds("vds_late", "src", &[4]);
    reads_as_libhdf5_does(&file);
    file.close().unwrap();
    reads_as_libhdf5_does(&H5File::open(&ours.0).unwrap());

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
