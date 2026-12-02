//! A path spelled with `.`, `//` or a trailing `/`, a name absolute from a
//! subgroup, and a soft link whose value is empty walk as
//! `H5G__traverse_real` walks them (H5Gtraverse.c:540-555 at eeba6ab8):
//! every open, create and delete lands where libhdf5 lands it, the opened
//! object is named as `H5Iget_name` names it, and the file a create or
//! delete leaves is the one libhdf5 reads back. Each line of
//! `fixtures/path_spellings.txt` is libhdf5's answer (1.14.6 and 2.0.0
//! agree); fixtures from `fixtures/gen_path_spellings.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, H5Group, LinkClass};

const PLAN: &str = include_str!("fixtures/path_spellings.txt");
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

fn fixture(libver: &str) -> String {
    format!("tests/fixtures/path_spellings_{libver}.h5")
}

/// `<name> <values or member links>`, as the generator prints an object.
fn show_group(g: &H5Group) -> String {
    let names: Vec<String> = g
        .link_names()
        .unwrap()
        .iter()
        .map(|n| format!("'{n}'"))
        .collect();
    format!("{} [{}]", g.name(), names.join(", "))
}

/// What `path` opens from `at`: a group's name and member links, or a
/// dataset's values (a dataset handle carries no name). A group opens a
/// dataset only in write mode; read mode opens it from the file by the
/// path libhdf5 starts it at.
fn open(at: &H5Group, file: &H5File, writable: bool, path: &str) -> String {
    if let Ok(g) = at.group(path) {
        return show_group(&g);
    }
    let ds = if writable {
        at.dataset_writer(path)
    } else if path.starts_with('/') {
        file.dataset(path)
    } else {
        file.dataset(&format!("{}/{path}", at.name()))
    };
    match ds {
        Ok(d) => format!("{:?}", d.read_raw::<i64>().unwrap()),
        Err(_) => "ERR".to_string(),
    }
}

/// Every link of the file, `<path>:<h|s>`, walked from the root without
/// following soft links.
fn links(file: &H5File) -> String {
    fn visit(g: &H5Group, prefix: &str, out: &mut Vec<String>) {
        let mut names = g.link_names().unwrap();
        names.sort();
        for name in names {
            let path = format!("{prefix}/{name}");
            if let LinkClass::Soft { .. } = g.link_class(&name).unwrap() {
                out.push(format!("{path}:s"));
                continue;
            }
            out.push(format!("{path}:h"));
            if let Ok(child) = g.group(&name) {
                visit(&child, &path, out);
            }
        }
    }
    let mut out = Vec::new();
    visit(&file.root_group(), "", &mut out);
    out.join(",")
}

/// [`links`] of each file as each installed libhdf5 reads it.
fn libhdf5_links(paths: &[PathBuf]) -> Vec<Vec<String>> {
    let script = "import sys\n\
         sys.dont_write_bytecode = True\n\
         sys.path.insert(0, 'tests/fixtures')\n\
         import h5py\n\
         from gen_path_spellings import links\n\
         for p in sys.argv[1:]:\n\
         \x20   with h5py.File(p, 'r') as f:\n\
         \x20       print(links(f))\n";
    PYTHONS
        .iter()
        .filter(|py| Path::new(py).exists())
        .map(|py| {
            let out = std::process::Command::new("timeout")
                .args(["15", py, "-I", "-c", script])
                .args(paths)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout)
                .unwrap()
                .lines()
                .map(str::to_string)
                .collect()
        })
        .collect()
}

type Case = (&'static str, Vec<&'static str>, &'static str);

/// Each plan line whose op is one of `ops`: the line, its fields, and
/// libhdf5's answer.
fn cases<'a>(ops: &'a [&'a str]) -> impl Iterator<Item = Case> + 'a {
    PLAN.lines().filter_map(move |line| {
        let (case, want) = line.split_once(" -> ").unwrap();
        let f: Vec<&str> = case.split(' ').collect();
        ops.contains(&f[1]).then_some((line, f, want))
    })
}

#[test]
fn an_open_lands_and_names_as_libhdf5_does() {
    let mut wrong = Vec::new();
    for libver in ["earliest", "latest"] {
        let session = std::env::temp_dir().join(format!(
            "rust_hdf5_path_spellings_open_{libver}_{}.h5",
            std::process::id()
        ));
        std::fs::copy(fixture(libver), &session).unwrap();
        for (mode, file) in [
            ("r", H5File::open(fixture(libver)).unwrap()),
            ("r+", H5File::open_rw(&session).unwrap()),
        ] {
            let root = file.root_group();
            let g = root.group("g").unwrap();
            for (line, f, want) in cases(&["open", "gopen"]).filter(|c| c.1[0] == libver) {
                let at = if f[1] == "gopen" { &g } else { &root };
                let got = open(at, &file, mode == "r+", f[2]);
                // A dataset answer is its name, then its values.
                let ok = match want.split_once(" [") {
                    Some((_, values)) if got.starts_with('[') => got == format!("[{values}"),
                    _ => got == want,
                };
                if !ok {
                    wrong.push(format!("{mode} {line}: got {got}"));
                }
            }
        }
        std::fs::remove_file(&session).ok();
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_create_or_delete_lands_as_libhdf5_lands_it() {
    let mut wrong = Vec::new();
    let mut written = Vec::new();
    let ops = [
        "cg", "gcg", "ds", "gds", "soft", "gsoft", "hard", "ghard", "deld", "delg", "dell",
    ];
    for (i, (line, f, want)) in cases(&ops).enumerate() {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_path_spellings_op{i}_{}.h5",
            std::process::id()
        ));
        std::fs::copy(fixture(f[0]), &path).unwrap();
        let file = H5File::open_rw(&path).unwrap();
        let root = file.root_group();
        let g = root.group("g").unwrap();
        let at = if f[1].starts_with('g') { &g } else { &root };
        let (name, arg) = (f[2], f.get(3).copied().unwrap_or(""));
        let got = match f[1] {
            "cg" | "gcg" => at.create_group(name).map(drop),
            "ds" | "gds" => at.new_dataset::<i64>().shape([2]).create(name).map(drop),
            "soft" | "gsoft" => at.create_soft_link(name, arg),
            "hard" | "ghard" => at.link(name, arg),
            "deld" => file.delete_dataset(name),
            "delg" => file.delete_group(name),
            _ => file.delete_link(name),
        };
        drop((root, g));
        file.close().unwrap();
        let got = match got {
            Ok(()) => format!("ok {}", links(&H5File::open(&path).unwrap())),
            Err(e) => {
                if want != "ERR" {
                    wrong.push(format!("{line}: {e}"));
                }
                std::fs::remove_file(&path).ok();
                continue;
            }
        };
        if got != want {
            wrong.push(format!("{line}: got {got}"));
        }
        written.push((line, want, path));
    }
    let paths: Vec<PathBuf> = written.iter().map(|w| w.2.clone()).collect();
    for read in libhdf5_links(&paths) {
        for ((line, want, _), got) in written.iter().zip(read) {
            if format!("ok {got}") != *want {
                wrong.push(format!("{line}: libhdf5 reads ok {got}"));
            }
        }
    }
    for path in paths {
        std::fs::remove_file(path).ok();
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
