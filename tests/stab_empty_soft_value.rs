//! A symbol table entry can name the empty string as a soft link's value:
//! `H5G__ent_to_link` takes it as it finds it (H5Gent.c:388-395 at
//! eeba6ab8), so libhdf5 1.14.6 and 2.0 open such a group r+ and add to it,
//! and the link stays as it was (`fixtures/gen_stab_empty_soft_value.py`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use rust_hdf5::{H5File, H5Group, LinkClass};

const PINNED_PYTHON: &str = "/home/stevek/micromamba/envs/tomo/bin/python";

fn work_copy(name: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_stab_empty_soft_value_{}_{}_{name}.h5",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"));
    std::fs::copy(fixture, &path).unwrap();
    path
}

fn python() -> Option<String> {
    let candidate = std::env::var("RUST_HDF5_TEST_PYTHON")
        .or_else(|_| std::env::var("RUST_HDF5_ORACLE_PYTHON"))
        .unwrap_or_else(|_| PINNED_PYTHON.to_string());
    if Path::new(&candidate).exists() {
        Some(candidate)
    } else {
        eprintln!("skipping the libhdf5 check: {candidate} not present");
        None
    }
}

/// What libhdf5 reads of `group` once `n` is added, as the generator prints
/// it for the file libhdf5 itself added to.
fn libhdf5_reads(path: &Path, group: &str) {
    let Some(py) = python() else { return };
    let script = format!(
        "import h5py\n\
         with h5py.File(r'{path}', 'r') as f:\n\
         \x20   g = f['{group}']\n\
         \x20   got = (list(g.keys()), g.get('v', getlink=True).path, g['n'][()].tolist())\n\
         assert got == (['a', 'n', 'v'], '', [1, 2]), got\n",
        path = path.display(),
    );
    let status = std::process::Command::new(py)
        .arg("-I")
        .arg("-c")
        .arg(&script)
        .status()
        .unwrap();
    assert!(
        status.success(),
        "libhdf5 reads {group} of {}",
        path.display()
    );
}

fn open_group(file: &H5File, group: &str) -> H5Group {
    match group {
        "/" => file.root_group(),
        group => file.root_group().group(group).unwrap(),
    }
}

fn add_n(path: &Path, group: &str) {
    let empty = LinkClass::Soft {
        path: String::new(),
    };
    let file = H5File::open_rw(path).unwrap();
    let g = open_group(&file, group);
    assert_eq!(g.link_class("v").unwrap(), empty);
    g.new_dataset::<i32>()
        .shape([2])
        .create("n")
        .unwrap()
        .write_raw(&[1, 2])
        .unwrap();
    file.close().unwrap();
    let file = H5File::open(path).unwrap();
    let n = format!("{}/n", group.trim_start_matches('/'));
    assert_eq!(file.dataset(&n).unwrap().read_raw::<i32>().unwrap(), [1, 2]);
    assert_eq!(open_group(&file, group).link_class("v").unwrap(), empty);
}

#[test]
fn a_root_holding_an_empty_soft_value_opens_to_add_to() {
    let path = work_copy("stab_empty_soft_value");
    add_n(&path, "/");
    libhdf5_reads(&path, "/");
}

#[test]
fn a_group_holding_an_empty_soft_value_takes_a_dataset() {
    let path = work_copy("empty_link_name");
    add_n(&path, "e");
    libhdf5_reads(&path, "e");
}
