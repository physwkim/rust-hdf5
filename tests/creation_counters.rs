//! A group that tracks creation order keeps the next link index in its Link
//! Info message and the next attribute index in its Attribute Info message;
//! libhdf5 only ever raises them (`H5G_obj_insert`, `H5O__attr_create`), so
//! a link or attribute deleted keeps its index spent, and the ones left keep
//! theirs. Fixture from `fixtures/gen_creation_counters.py`, whose
//! expectations it checks against libhdf5 1.14.6 and 2.0.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const TEST_PYTHONS: [&str; 3] = [
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

fn pythons() -> Vec<String> {
    let candidates: Vec<String> = match std::env::var("RUST_HDF5_TEST_PYTHON") {
        Ok(p) => vec![p],
        Err(_) => TEST_PYTHONS.iter().map(|p| p.to_string()).collect(),
    };
    candidates
        .into_iter()
        .filter(|c| Path::new(c).exists())
        .collect()
}

/// libhdf5's link and attribute creation indices, checked by `check`, a
/// Python body with `f` open read-write on a copy of `path` and `corders(g)`
/// giving `(links, attributes)` of group `g` by name. Each interpreter gets
/// its own copy, since `check` may change the file.
fn libhdf5_says(path: &Path, check: &str) {
    let pythons = pythons();
    if pythons.is_empty() {
        eprintln!("skipping the libhdf5 check: no python with h5py");
    }
    for (i, py) in pythons.iter().enumerate() {
        let copy = path.with_extension(format!("py{i}.h5"));
        std::fs::copy(path, &copy).unwrap();
        let script = format!(
            "import h5py, numpy as np\n\
             def corders(g):\n\
             \x20   gid = g.id\n\
             \x20   links = {{}}\n\
             \x20   gid.links.iterate(lambda n: links.__setitem__(n.decode(), gid.links.get_info(n).corder))\n\
             \x20   return links, {{k: h5py.h5a.get_info(gid, k.encode()).corder for k in g.attrs}}\n\
             with h5py.File(r'{}', 'r+') as f:\n\
             {}",
            copy.display(),
            check
                .lines()
                .map(|l| format!("\x20   {l}\n"))
                .collect::<String>()
        );
        let out = std::process::Command::new(py)
            .args(["-I", "-c", &script])
            .output()
            .unwrap();
        std::fs::remove_file(&copy).unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn copied(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_creation_counters_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::copy("tests/fixtures/creation_counters.h5", &path).unwrap();
    path
}

const STORED_U: &str = "{**{'k%02d' % i: i for i in range(1, 11)}}";
const STORED_UA: &str = "{**{'a%02d' % i: i for i in range(1, 11)}}";

#[test]
fn a_link_and_an_attribute_made_take_the_counters_the_file_holds() {
    let path = copied("made");
    let f = H5File::open_rw(&path).unwrap();
    for g in ["t", "u"] {
        let g = f.root_group().group(g).unwrap();
        g.create_group("e").unwrap();
        g.set_attr_numeric("q", &9i32).unwrap();
    }
    f.close().unwrap();
    libhdf5_says(
        &path,
        &format!(
            "assert corders(f['t']) == ({{'b': 1, 'c': 2, 'e': 4}}, {{'y': 1, 'z': 2, 'q': 4}}), corders(f['t'])\n\
             assert corders(f['u']) == ({{**{STORED_U}, 'e': 12}}, {{**{STORED_UA}, 'q': 12}}), corders(f['u'])"
        ),
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_rewrite_keeps_the_counters_it_finds() {
    let path = copied("rewrite");
    let f = H5File::open_rw(&path).unwrap();
    for g in ["t", "u"] {
        f.root_group().group(g).unwrap().create_group("e").unwrap();
    }
    f.close().unwrap();
    let f = H5File::open_rw(&path).unwrap();
    for g in ["t", "u"] {
        f.root_group()
            .group(g)
            .unwrap()
            .set_attr_numeric("q", &9i32)
            .unwrap();
    }
    f.close().unwrap();
    libhdf5_says(
        &path,
        &format!(
            "assert corders(f['t']) == ({{'b': 1, 'c': 2, 'e': 4}}, {{'y': 1, 'z': 2, 'q': 4}}), corders(f['t'])\n\
             assert corders(f['u']) == ({{**{STORED_U}, 'e': 12}}, {{**{STORED_UA}, 'q': 12}}), corders(f['u'])\n\
             for g in ['t', 'u']:\n\
             \x20   f[g].create_group('f')\n\
             \x20   f[g].attrs['r'] = np.int32(1)\n\
             assert corders(f['t'])[0]['f'] == 5 and corders(f['t'])[1]['r'] == 5, corders(f['t'])\n\
             assert corders(f['u'])[0]['f'] == 13 and corders(f['u'])[1]['r'] == 13, corders(f['u'])"
        ),
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_link_deleted_in_its_session_keeps_its_index_spent() {
    let path = copied("deleted");
    let f = H5File::open_rw(&path).unwrap();
    f.set_track_order(true).unwrap();
    let n = f.root_group().create_group("n").unwrap();
    for c in ["a", "b", "c"] {
        n.create_group(c).unwrap();
    }
    f.delete_link("n/b").unwrap();
    n.create_group("d").unwrap();
    f.close().unwrap();
    libhdf5_says(
        &path,
        "assert corders(f['n'])[0] == {'a': 0, 'c': 2, 'd': 3}, corders(f['n'])",
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn only_a_delete_that_empties_a_group_restarts_its_links_at_zero() {
    let path = copied("emptied");
    let f = H5File::open_rw(&path).unwrap();
    f.delete_link("t/b").unwrap();
    f.delete_link("t/c").unwrap();
    f.root_group()
        .group("t")
        .unwrap()
        .create_group("e")
        .unwrap();
    f.close().unwrap();
    libhdf5_says(
        &path,
        "assert corders(f['t'])[0] == {'e': 0}, corders(f['t'])",
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_hard_link_that_outlives_the_name_beside_it_keeps_its_index() {
    let path = copied("promoted");
    let f = H5File::open_rw(&path).unwrap();
    f.root_group()
        .group("u")
        .unwrap()
        .link("h", "/u/k05")
        .unwrap();
    f.delete_link("u/k05").unwrap();
    f.close().unwrap();
    libhdf5_says(
        &path,
        &format!(
            "links = corders(f['u'])[0]\n\
             assert links == {{**{{k: v for k, v in {STORED_U}.items() if k != 'k05'}}, 'h': 12}}, links"
        ),
    );
    std::fs::remove_file(&path).unwrap();
}
