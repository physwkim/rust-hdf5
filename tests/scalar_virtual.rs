//! A virtual dataset reads a scalar source: `H5D__virtual_read_one_src`
//! (H5Dvirtual.c:3286-3301 at eeba6ab8) reads each source through its
//! projected selection, which for a scalar source is its one element. Only the public hyperslab calls
//! refuse a scalar extent (`H5Sselect_hyperslab`, H5Shyper.c:10355-10356 at
//! eeba6ab8). The datasets of `fixtures/gen_scalar_virtual.py` are read
//! read-only, read-write and from a file the builder makes, and libhdf5
//! 1.14.6 and 2.0 read the crate's files the same.

use rust_hdf5::{H5File, Hyperslab, RegularHyperslab, Selection};

const FIXTURE: &str = "tests/fixtures/scalar_virtual.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const EXPECTED: [(&str, &[i32]); 7] = [
    ("vds", &[7]),
    ("vds_cast", &[-3]),
    ("vds_missing", &[9]),
    ("vds_from_row", &[12]),
    ("vds_compact", &[5]),
    ("vds_unwritten", &[4]),
    ("vds_row", &[-1, 7, -1]),
];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "rust_hdf5_scalar_virtual_{label}_{}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn reads_as_libhdf5_does(file: &H5File, label: &str) {
    for (name, want) in EXPECTED {
        let got = file
            .dataset(name)
            .and_then(|d| d.read_raw::<i32>())
            .unwrap_or_else(|e| panic!("{label} {name}: {e}"));
        assert_eq!(got, want, "{label} {name}");
    }
}

/// libhdf5's reading of every dataset `EXPECTED` names, under each pinned
/// python present.
fn libhdf5_reads(path: &std::path::Path) {
    let script = "import sys, h5py\n\
                  f = h5py.File(sys.argv[1], 'r')\n\
                  print([[n, f[n][()].tolist()] for n in sys.argv[2:]])";
    let names: Vec<&str> = EXPECTED.iter().map(|(n, _)| *n).collect();
    let want = format!(
        "[{}]\n",
        EXPECTED
            .iter()
            .map(|(n, v)| match v {
                [one] => format!("['{n}', {one}]"),
                _ => format!("['{n}', {v:?}]"),
            })
            .collect::<Vec<_>>()
            .join(", ")
    );
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args(["-I", "-c", script])
            .arg(path)
            .args(&names)
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8(out.stdout).unwrap(), want, "{py}");
    }
}

fn element(i: u64) -> Selection {
    Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![i],
            stride: vec![1],
            count: vec![1],
            block: vec![1],
        }),
    }
}

#[test]
fn a_scalar_source_reads_read_only_and_read_write() {
    reads_as_libhdf5_does(&H5File::open(FIXTURE).unwrap(), "read-only");

    let copy = Scratch::new("rw");
    std::fs::copy(FIXTURE, &copy.0).unwrap();
    let file = H5File::open_rw(&copy.0).unwrap();
    reads_as_libhdf5_does(&file, "read-write");
    file.close().unwrap();
    libhdf5_reads(&copy.0);
}

#[test]
fn a_scalar_source_reads_in_a_file_the_builder_makes() {
    let ours = Scratch::new("built");
    let file = H5File::create(&ours.0).unwrap();
    let ds = file.new_dataset::<i32>().scalar().create("src").unwrap();
    ds.write_raw(&[7]).unwrap();
    let ds = file.new_dataset::<i16>().scalar().create("src16").unwrap();
    ds.write_raw(&[-3i16]).unwrap();
    let ds = file.new_dataset::<i32>().shape([4]).create("row").unwrap();
    ds.write_raw(&[10, 11, 12, 13]).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .scalar()
        .compact()
        .create("src_compact")
        .unwrap();
    ds.write_raw(&[5]).unwrap();
    file.new_dataset::<i32>()
        .scalar()
        .fill_value(4)
        .create("src_unwritten")
        .unwrap();
    let scalar_vds = |name: &str, source: &str, source_shape: &[u64], source_sel: Selection| {
        file.new_dataset::<i32>()
            .scalar()
            .virtual_mapping(Selection::All, ".", source, source_shape, source_sel)
            .create(name)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    };
    scalar_vds("vds", "src", &[], Selection::All);
    scalar_vds("vds_cast", "src16", &[], Selection::All);
    scalar_vds("vds_from_row", "row", &[4], element(2));
    scalar_vds("vds_compact", "src_compact", &[], Selection::All);
    scalar_vds("vds_unwritten", "src_unwritten", &[], Selection::All);
    file.new_dataset::<i32>()
        .scalar()
        .fill_value(9)
        .virtual_mapping(Selection::All, ".", "absent", [], Selection::All)
        .create("vds_missing")
        .unwrap();
    file.new_dataset::<i32>()
        .shape([3])
        .fill_value(-1)
        .virtual_mapping(element(1), ".", "src", [], Selection::All)
        .create("vds_row")
        .unwrap();
    reads_as_libhdf5_does(&file, "live");
    file.close().unwrap();

    reads_as_libhdf5_does(&H5File::open(&ours.0).unwrap(), "reopened");
    libhdf5_reads(&ours.0);
}

/// The public hyperslab reads still refuse a scalar extent, a virtual one
/// or not, as `H5Sselect_hyperslab` does.
#[test]
fn a_hyperslab_of_a_scalar_is_refused() {
    let file = H5File::open(FIXTURE).unwrap();
    for name in ["src", "vds"] {
        let d = file.dataset(name).unwrap();
        assert!(d.read_slice::<i32>(&[], &[]).is_err(), "{name}");
        assert!(
            d.read_hyperslab::<i32>(&[], &[], &[], &[]).is_err(),
            "{name}"
        );
    }
}
