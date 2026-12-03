//! A NULL dataspace takes every layout but a chunked one, which
//! `H5D__chunk_construct` refuses (H5Dchunk.c:897-898 at eeba6ab8): libhdf5
//! 1.14.6 and 2.0 store a compact one as a 0-byte image, an external one as a
//! 0-byte contiguous layout beside its external file list, and a virtual one
//! with its mappings, and read each back as no element. Each dataset of
//! `fixtures/gen_null_dataspace_layouts.py` is read by the crate, made again
//! by the builder, and compared with libhdf5's as both libhdf5 versions open
//! it and as its object header stores it, before and after a read-write
//! reopen.

use rust_hdf5::{H5Dataset, H5File, Selection};

const FIXTURE: &str = "tests/fixtures/null_dataspace_layouts.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const LAYOUTS: [&str; 4] = ["contiguous", "compact", "external", "virtual"];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "rust_hdf5_null_dataspace_layouts_{label}_{}.h5",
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

/// `layout`, as the fixture made it, under the name `layout`.
fn create(file: &H5File, layout: &str) -> rust_hdf5::Result<H5Dataset> {
    let b = file.new_dataset::<i32>().null();
    match layout {
        "compact" => b.compact(),
        "external" => b.external(&[("null.raw", 0, 16)]),
        "virtual" => b.virtual_mapping(Selection::All, ".", "src_e", [0u64], Selection::All),
        "chunked" => b.chunk(&[1]),
        _ => b,
    }
    .create(layout)
}

/// Per dataset: its dataspace class and what its layout message stores, then
/// libhdf5's view of the external files and virtual mappings, and whether it
/// reads as an empty selection.
const DESCRIBE: &str = r#"
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
out = {}
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        d = f[name]
        lay = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x08]
        stored = {
            0: lambda: ["compact", int.from_bytes(lay[2:4], "little")],
            1: lambda: ["contiguous", lay[2:10] == b"\xff" * 8, int.from_bytes(lay[10:18], "little")],
            3: lambda: ["virtual"],
        }[lay[1]]()
        p = d.id.get_create_plist()
        external = [[n.decode(), o, s] for n, o, s in
                    (p.get_external(i) for i in range(p.get_external_count()))]
        mappings = []
        if p.get_layout() == h5py.h5d.VIRTUAL:
            for i in range(p.get_virtual_count()):
                v, s = p.get_virtual_vspace(i), p.get_virtual_srcspace(i)
                mappings.append([p.get_virtual_filename(i), p.get_virtual_dsetname(i),
                                 v.get_simple_extent_type(), v.get_select_type(),
                                 s.get_select_type()])
        out[name] = [d.id.get_space().get_simple_extent_type(), stored, external, mappings,
                     isinstance(d[()], h5py.Empty)]
print(json.dumps(out, sort_keys=True))
"#;

fn describe(py: &str, path: &str) -> String {
    let mut args = vec!["-I", "-c", DESCRIBE, path];
    args.extend(LAYOUTS);
    let out = std::process::Command::new(py)
        .args(&args)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py} on {path}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn reads_as_null(file: &H5File, name: &str) {
    let d = file.dataset(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(d.is_null(), "{name}");
    let read = d
        .read_raw::<i32>()
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(read.is_empty(), "{name}");
}

/// A read-write copy of `path`, opened and closed by the crate.
fn reopened(path: &str, label: &str) -> Scratch {
    let copy = Scratch::new(label);
    std::fs::copy(path, &copy.0).unwrap();
    let file = H5File::open_rw(&copy.0).unwrap();
    for layout in LAYOUTS {
        reads_as_null(&file, layout);
    }
    file.close().unwrap();
    copy
}

#[test]
fn the_crate_reads_each_layout_of_a_null_dataspace() {
    let file = H5File::open(FIXTURE).unwrap();
    for layout in LAYOUTS {
        reads_as_null(&file, layout);
    }
}

#[test]
fn the_builder_gives_a_null_dataspace_each_layout_libhdf5_does() {
    let ours = Scratch::new("ours");
    let file = H5File::create(&ours.0).unwrap();
    file.new_dataset::<i32>()
        .shape([0])
        .max_shape(&[None])
        .chunk(&[1])
        .create("src_e")
        .unwrap();
    for layout in LAYOUTS {
        let d = create(&file, layout).unwrap_or_else(|e| panic!("{layout}: {e}"));
        assert!(d.is_null(), "{layout}");
        assert!(d.read_raw::<i32>().unwrap().is_empty(), "{layout}");
    }
    let err = create(&file, "chunked")
        .err()
        .expect("a NULL dataspace took a chunked layout");
    assert!(err.to_string().contains("cannot be chunked"), "{err}");
    file.close().unwrap();
    let file = H5File::open(&ours.0).unwrap();
    for layout in LAYOUTS {
        reads_as_null(&file, layout);
    }
    drop(file);

    let ours_reopened = reopened(ours.path(), "ours_reopened");
    let theirs_reopened = reopened(FIXTURE, "theirs_reopened");
    let found: Vec<_> = PYTHONS
        .iter()
        .filter(|p| std::path::Path::new(p).exists())
        .collect();
    if found.is_empty() {
        eprintln!("skipping the libhdf5 comparison: no pinned python present");
    }
    for py in found {
        let theirs = describe(py, FIXTURE);
        for path in [ours.path(), ours_reopened.path(), theirs_reopened.path()] {
            assert_eq!(describe(py, path), theirs, "{py} on {path}");
        }
    }
}
