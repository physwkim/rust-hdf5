//! A whole-file listing names each object once, at the first path that
//! reaches it depth first in listing order, as `H5Ovisit` does: a second
//! hard link to an object is not listed, a group linked twice is entered
//! once, and a link back to the root is not followed (H5Gint.c:1057,
//! H5Gint.c:1236 at eeba6ab8). Fixtures from `fixtures/gen_visit_once.py`;
//! libhdf5 1.14.6 and 2.0 visit both alike.

use rust_hdf5::swmr::SwmrFileReader;
use rust_hdf5::H5File;

const LATEST: &str = "tests/fixtures/visit_once.h5";
const STAB: &str = "tests/fixtures/visit_once_stab.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

/// Whether `py` is here to run its libhdf5 check; stderr says when it is not.
fn present(py: &str) -> bool {
    let here = std::path::Path::new(py).exists();
    if !here {
        eprintln!("skipping {py}: not present");
    }
    here
}

/// `(datasets, groups, named datatypes)` as `H5Ovisit` with
/// `H5_INDEX_CRT_ORDER` lists them.
type Visit = (Vec<String>, Vec<String>, Vec<String>);

fn latest() -> Visit {
    let mut datasets = vec!["a/d2".to_string(), "a/in".to_string()];
    datasets.extend((0..12).map(|i| format!("dn/f{i:02}")));
    datasets.extend(["dn/v/z".to_string(), "dn/v/x".to_string()]);
    let groups = ["a", "dn", "dn/v"].map(String::from).to_vec();
    (datasets, groups, vec!["a/t".to_string()])
}

fn stab() -> Visit {
    let datasets = ["a/x", "b"].map(String::from).to_vec();
    (datasets, vec!["a".to_string()], Vec::new())
}

fn libhdf5(path: &std::path::Path) -> Vec<Visit> {
    let script = "import h5py, sys\n\
         out = ([], [], [])\n\
         with h5py.File(sys.argv[1], 'r') as f:\n\
         \x20   h5py.h5o.visit(f.id, lambda p, i: out[[1, 0, 2][i.type]].append(p.decode()),\n\
         \x20                  idx_type=h5py.h5.INDEX_CRT_ORDER, info=True)\n\
         for paths in out:\n\
         \x20   print('\\t'.join(paths))\n";
    PYTHONS
        .iter()
        .filter(|py| present(py))
        .map(|py| {
            let out = std::process::Command::new(py)
                .args(["-I", "-c", script, path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let text = String::from_utf8(out.stdout).unwrap();
            let mut lists = text.split('\n').map(|line| {
                line.split('\t')
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            });
            (
                lists.next().unwrap(),
                lists.next().unwrap(),
                lists.next().unwrap(),
            )
        })
        .collect()
}

fn listed(file: &H5File) -> (Vec<String>, Vec<String>) {
    (
        file.dataset_names().unwrap(),
        file.named_datatype_names().unwrap(),
    )
}

#[test]
fn a_file_listing_names_each_object_once() {
    for (path, want) in [(LATEST, latest()), (STAB, stab())] {
        for got in libhdf5(std::path::Path::new(path)) {
            assert_eq!(got, want, "{path}: libhdf5");
        }
        let (datasets, groups, types) = want;
        let file = H5File::open(path).unwrap();
        assert_eq!(listed(&file), (datasets.clone(), types.clone()), "{path}");
        let swmr = SwmrFileReader::open(path).unwrap();
        assert_eq!(swmr.dataset_names().unwrap(), datasets, "{path}: SWMR");
        assert_eq!(swmr.group_paths().unwrap(), groups, "{path}: SWMR");

        let copy = std::env::temp_dir().join(format!(
            "rust_hdf5_visit_once_{}_{}",
            std::process::id(),
            std::path::Path::new(path)
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
        ));
        std::fs::copy(path, &copy).unwrap();
        let file = H5File::open_rw(&copy).unwrap();
        assert_eq!(listed(&file), (datasets, types), "{path}: write mode");
        drop(file);
        let _ = std::fs::remove_file(&copy);
    }
}

#[test]
fn a_session_lists_what_it_linked_twice_once() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_visit_once_new_{}.h5",
        std::process::id()
    ));
    let file = H5File::create(&path).unwrap();
    let g = file.create_group("g").unwrap();
    g.new_dataset::<i32>().shape([2u64]).create("in").unwrap();
    file.new_dataset::<i32>().shape([3u64]).create("d").unwrap();
    g.link("d2", "/d").unwrap();
    file.root_group().link("a", "/g").unwrap();
    let want = vec!["a/d2".to_string(), "a/in".to_string()];
    assert_eq!(listed(&file), (want.clone(), Vec::new()));
    file.close().unwrap();
    for got in libhdf5(&path) {
        assert_eq!(got, (want.clone(), vec!["a".to_string()], Vec::new()));
    }
    let file = H5File::open(&path).unwrap();
    assert_eq!(listed(&file), (want, Vec::new()));
    drop(file);
    let _ = std::fs::remove_file(&path);
}
