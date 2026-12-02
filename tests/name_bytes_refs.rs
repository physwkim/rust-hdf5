//! libhdf5 names a reference's target by the first path its search reaches
//! it by (`H5G_get_name_by_addr`, H5Gname.c:1115 at eeba6ab8), in each
//! group's native order, and a link whose name is not UTF-8 is a step of
//! that search like any other. Where the first path holds such a name this
//! crate answers that the search failed, saying why; every other answer is
//! libhdf5 1.14.6's and 2.0's. From `fixtures/gen_name_bytes_refs.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, TargetPath};

const F: &str = "not UTF-8";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

fn names(file: &H5File) -> Vec<String> {
    file.root_group()
        .attr("refs")
        .unwrap()
        .read_references()
        .unwrap()
        .iter()
        .map(|r| match r.target_path().unwrap() {
            TargetPath::Named(path) => path.clone(),
            TargetPath::SearchFailed(why) if why.contains("not UTF-8") => F.to_string(),
            other => panic!("{other:?}"),
        })
        .collect()
}

fn work_copy(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_name_bytes_refs_{}_{name}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(name), &path).unwrap();
    path
}

/// `want` holds the names in the file whose root holds the links; the same
/// links inside a group `h` give the same names below `/h`, read and in a
/// write session.
fn check(name: &str, want: [&str; 7]) {
    assert_eq!(names(&H5File::open(fixture(name)).unwrap()), want, "{name}");
    let inside = name.replacen("name_bytes_refs", "name_bytes_refs_in", 1);
    let want: Vec<String> = want
        .iter()
        .map(|w| match *w {
            F => F.to_string(),
            w => format!("/h{w}"),
        })
        .collect();
    assert_eq!(
        names(&H5File::open(fixture(&inside)).unwrap()),
        want,
        "{inside}"
    );
    let rw = H5File::open_rw(work_copy(&inside)).unwrap();
    assert_eq!(names(&rw), want, "{inside} rw");
}

/// A symbol table is searched in name order, so `zz` is first reached as
/// `b\xff`.
#[test]
fn a_symbol_table_names_by_the_first_path_in_name_order() {
    check("name_bytes_refs", ["/a", F, F, F, F, "/g/x", "/g"]);
}

/// A compact group is searched in the order of its link messages, so `zz`
/// is reached by its own name before `b\xff`.
#[test]
fn a_compact_group_names_by_the_first_path_in_message_order() {
    check(
        "name_bytes_refs_latest",
        ["/a", "/zz", F, F, F, "/g/x", "/g"],
    );
}

/// A dense group is searched in its name index's order, which reaches `a`
/// as `y\xe9` first.
#[test]
fn a_dense_group_names_by_the_first_path_in_index_order() {
    check("name_bytes_refs_dense", [F, "/zz", F, F, F, "/g/x", "/g"]);
}

const PINNED_PYTHON: &str = "/home/stevek/micromamba/envs/tomo/bin/python";

/// What libhdf5 reads of `written` is what it reads of `fixture` after its
/// own append of `n`: the root's links, each reference's name, the visit,
/// the link counts and the values.
fn libhdf5_reads_as_its_own_append(fixture: &Path, written: &Path) {
    let py = std::env::var("RUST_HDF5_TEST_PYTHON").unwrap_or_else(|_| PINNED_PYTHON.to_string());
    if !Path::new(&py).exists() {
        eprintln!("skipping the libhdf5 check: {py} not present");
        return;
    }
    let own = written.with_extension("own.h5");
    let script = "import shutil, sys, h5py, numpy as np\n\
         fixture, written, own = sys.argv[1:]\n\
         shutil.copy(fixture, own)\n\
         with h5py.File(own, 'r+') as f:\n\
         \x20   f['n'] = np.array([7, 8], dtype='<i8')\n\
         def answers(path):\n\
         \x20   with h5py.File(path, 'r') as f:\n\
         \x20       seen = []\n\
         \x20       h5py.h5o.visit(f.id, lambda n: seen.append(n))\n\
         \x20       names = [b'a', b'zz', b'n', b'caf\\xe9', b'caf\\xe9/e', b'caf\\xe9/d']\n\
         \x20       return (list(f.id.__iter__()),\n\
         \x20               [h5py.h5r.get_name(r, f.id) for r in f.attrs['refs']],\n\
         \x20               seen,\n\
         \x20               [h5py.h5o.get_info(f.id, n).rc for n in names],\n\
         \x20               [f[n][()].tolist() for n in (b'a', b'zz', b'n')])\n\
         got, want = answers(written), answers(own)\n\
         assert got == want, (got, want)\n";
    let status = std::process::Command::new(&py)
        .arg("-I")
        .arg("-c")
        .arg(script)
        .arg(fixture)
        .arg(written)
        .arg(&own)
        .status()
        .unwrap();
    std::fs::remove_file(&own).ok();
    assert!(status.success(), "libhdf5 reads {}", written.display());
}

/// A write session of a file whose root holds links not named in UTF-8
/// reads and names what a read-only open does, fails a listing of the root
/// as it does, and at close writes back those links and the counts of the
/// objects they reach as libhdf5's own append does.
fn reopen_root(name: &str, want: [&str; 7]) {
    let path = work_copy(name);
    let rw = H5File::open_rw(&path).unwrap();
    for read in ["a", "zz", "g/x"] {
        assert_eq!(
            rw.dataset(read).unwrap().read_raw::<i64>().unwrap(),
            [0, 1],
            "{name} {read}"
        );
    }
    match rw.dataset_names() {
        Err(rust_hdf5::Hdf5Error::Unsupported(why)) => {
            assert!(why.contains("not UTF-8"), "{name}: {why}")
        }
        other => panic!("{name}: {other:?}"),
    }
    assert_eq!(names(&rw), want, "{name} rw");
    rw.new_dataset::<i64>()
        .shape([2])
        .create("n")
        .unwrap()
        .write_raw(&[7i64, 8])
        .unwrap();
    rw.close().unwrap();
    let file = H5File::open(&path).unwrap();
    assert_eq!(names(&file), want, "{name} reread");
    assert_eq!(
        file.dataset("n").unwrap().read_raw::<i64>().unwrap(),
        [7, 8]
    );
    drop(file);
    libhdf5_reads_as_its_own_append(&fixture(name), &path);
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_write_session_keeps_a_symbol_table_root_s_links_by_their_bytes() {
    reopen_root("name_bytes_refs", ["/a", F, F, F, F, "/g/x", "/g"]);
}

#[test]
fn a_write_session_keeps_a_compact_root_s_links_by_their_bytes() {
    reopen_root(
        "name_bytes_refs_latest",
        ["/a", "/zz", F, F, F, "/g/x", "/g"],
    );
}

#[test]
fn a_write_session_keeps_a_dense_root_s_links_by_their_bytes() {
    reopen_root("name_bytes_refs_dense", [F, "/zz", F, F, F, "/g/x", "/g"]);
}
