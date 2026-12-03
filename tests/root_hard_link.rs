//! A hard link may name the root group, as `H5Lcreate_hard` and `H5Olink`
//! allow: the link raises the root's count like any other target's
//! (`H5G_obj_insert` calls `H5O_link`, H5Gobj.c:592 at eeba6ab8), and a
//! delete lowers it again.
//! Each change is made by this crate and then read by libhdf5 1.14.6 and 2.0,
//! which must see the count and links their own change gives
//! (`fixtures/gen_root_hard_link.py`).

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const EXPECTED: &str = include_str!("fixtures/root_hard_link.txt");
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

/// The root's count and the root links that reach it, as libhdf5 reads
/// `path`: one `"<rc> <links>"` line per installed version.
fn libhdf5(path: &Path) -> Vec<String> {
    let script = "import h5py, sys\n\
         with h5py.File(sys.argv[1], 'r') as f:\n\
         \x20   root = h5py.h5o.get_info(f.id).addr\n\
         \x20   links = [p for p in ('top', 'g/up', 'g/up2')\n\
         \x20            if p in f and h5py.h5o.get_info(f[p].id).addr == root]\n\
         \x20   assert f['top/g/up/d'][...].tolist() == [0, 1, 2] if 'top/g/up' in f else True\n\
         \x20   print(h5py.h5o.get_info(f.id).rc, ','.join(links))\n";
    PYTHONS
        .iter()
        .filter(|py| present(py))
        .map(|py| {
            let out = std::process::Command::new("timeout")
                .args(["15", py, "-I", "-c", script, path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap().trim().to_string()
        })
        .collect()
}

fn expected(libver: &str, op: &str) -> String {
    EXPECTED
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{libver} {op} ")))
        .unwrap()
        .to_string()
}

fn scratch(libver: &str, op: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_root_hard_link_{libver}_{op}_{}.h5",
        std::process::id()
    ))
}

#[test]
fn a_root_link_reads_and_survives_a_rewrite() {
    for libver in ["earliest", "latest"] {
        let base = format!("tests/fixtures/root_hard_link_{libver}.h5");
        let file = H5File::open(&base).unwrap();
        let root = file.root_group();
        assert_eq!(root.link_names().unwrap(), ["d", "g", "top"], "{libver}");
        let d = file.dataset("top/g/up/d").unwrap();
        assert_eq!(d.read_raw::<i64>().unwrap(), [0, 1, 2], "{libver}");
        drop(file);

        let path = scratch(libver, "rewrite");
        std::fs::copy(&base, &path).unwrap();
        let file = H5File::open_rw(&path).unwrap();
        file.set_attr_string("k", "v").unwrap();
        file.close().unwrap();
        for got in libhdf5(&path) {
            assert_eq!(got, "3 top,g/up", "{libver}");
        }
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn each_change_to_a_root_link_leaves_the_count_libhdf5_gives() {
    for libver in ["earliest", "latest"] {
        let base = format!("tests/fixtures/root_hard_link_{libver}.h5");
        for op in ["del", "delg", "add", "new"] {
            let path = scratch(libver, op);
            let file = if op == "new" {
                let file = H5File::create(&path).unwrap();
                let root = file.root_group();
                root.new_dataset::<i64>()
                    .shape([3])
                    .create("d")
                    .unwrap()
                    .write_raw(&[0i64, 1, 2])
                    .unwrap();
                let g = root.create_group("g").unwrap();
                root.link("top", "/").unwrap();
                g.link("up", "/").unwrap();
                file
            } else {
                std::fs::copy(&base, &path).unwrap();
                let file = H5File::open_rw(&path).unwrap();
                match op {
                    "del" => file.delete_link("top").unwrap(),
                    "delg" => file.delete_group("g").unwrap(),
                    _ => file
                        .root_group()
                        .group("g")
                        .unwrap()
                        .link("up2", "/top")
                        .unwrap(),
                }
                file
            };
            file.close().unwrap();
            let want = expected(libver, op);
            for got in libhdf5(&path) {
                assert_eq!(got, want, "{libver} {op}");
            }
            std::fs::remove_file(&path).unwrap();
        }
    }
}

/// A link to the root whose name is not UTF-8 is kept by its bytes, and
/// still counts until the group holding it goes.
#[test]
fn a_root_link_kept_by_its_bytes_counts_until_its_group_goes() {
    for op in ["delup", "delg"] {
        let path = scratch("bytes", op);
        std::fs::copy("tests/fixtures/root_hard_link_bytes.h5", &path).unwrap();
        let file = H5File::open_rw(&path).unwrap();
        match op {
            "delup" => file.delete_link("g/up").unwrap(),
            _ => file.delete_group("g").unwrap(),
        }
        file.close().unwrap();
        let want = expected("bytes", op);
        for got in libhdf5(&path) {
            assert_eq!(got, want, "{op}");
        }
        std::fs::remove_file(&path).unwrap();
    }
}
