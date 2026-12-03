//! A path spelled with `.`, `//` or a trailing `/`, a name absolute from a
//! subgroup, and a soft link whose value is empty walk as
//! `H5G__traverse_real` walks them (H5Gtraverse.c:540-555 at eeba6ab8):
//! every open, create and delete lands where libhdf5 lands it, the opened
//! object is named as `H5Iget_name` names it, and the file a create or
//! delete leaves is the one libhdf5 reads back. Each line of
//! `fixtures/path_spellings.txt` is libhdf5's answer (1.14.6 and 2.0.0
//! agree); fixtures from `fixtures/gen_path_spellings.py`.

use std::path::PathBuf;

use rust_hdf5::{H5File, H5Group, LinkClass};

const PLAN: &str = include_str!("fixtures/path_spellings.txt");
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
        .filter(|py| present(py))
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

/// An object reference made from group "g" by a path, one attribute per
/// path and one array of them all, leads where `H5Rcreate` from "g" leads:
/// each attribute is dereferenced by each installed libhdf5. An empty
/// path names nothing, as `H5Rcreate_object` and `H5Lcreate_hard` refuse.
#[test]
fn a_reference_from_a_subgroup_leads_where_libhdf5_leads_it() {
    let mut wrong = Vec::new();
    for libver in ["earliest", "latest"] {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_path_spellings_ref_{libver}_{}.h5",
            std::process::id()
        ));
        std::fs::copy(fixture(libver), &path).unwrap();
        let file = H5File::open_rw(&path).unwrap();
        let g = file.root_group().group("g").unwrap();
        let mut landed = Vec::new();
        for (i, (line, f, want)) in cases(&["gref"]).filter(|c| c.1[0] == libver).enumerate() {
            let got = g.set_attr_object_reference(&format!("r{i}"), f[2]);
            if got.is_ok() != (want != "ERR") {
                wrong.push(format!("{line}: {got:?}"));
            }
            if got.is_ok() {
                landed.push((format!("r{i}"), f[2], line, want));
            }
        }
        let all: Vec<&str> = landed.iter().map(|l| l.1).collect();
        g.set_attr_object_references("all", &all).unwrap();
        assert!(g.set_attr_object_reference("empty", "").is_err());
        assert!(g.link("h", "").is_err());
        drop(g);
        file.close().unwrap();

        let script = "import sys\n\
             sys.dont_write_bytecode = True\n\
             sys.path.insert(0, 'tests/fixtures')\n\
             import h5py\n\
             from gen_path_spellings import show\n\
             with h5py.File(sys.argv[1], 'r') as f:\n\
             \x20   g = f['g']\n\
             \x20   for n in sys.argv[2:]:\n\
             \x20       print(show(f[g.attrs[n]]))\n\
             \x20   for r in g.attrs['all']:\n\
             \x20       print(show(f[r]))\n";
        let names: Vec<&str> = landed.iter().map(|l| l.0.as_str()).collect();
        for py in PYTHONS.iter().filter(|py| present(py)) {
            let out = std::process::Command::new("timeout")
                .args(["15", py, "-I", "-c", script, path.to_str().unwrap()])
                .args(&names)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let out = String::from_utf8(out.stdout).unwrap();
            let got: Vec<&str> = out.lines().collect();
            let wants = landed.iter().chain(&landed).map(|l| (l.2, l.3));
            assert_eq!(got.len(), 2 * landed.len(), "{py}");
            for ((line, want), got) in wants.zip(got) {
                if got != want {
                    wrong.push(format!("{py} {line}: got {got}"));
                }
            }
        }
        std::fs::remove_file(&path).ok();
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A committed type a subgroup's builder names, and a reference written
/// through a subgroup's attribute handle, start at that group as
/// `H5Topen2(loc, name)` and `H5Rcreate_object(loc, name)` start at `loc`.
/// Each installed libhdf5 opens the types by the same names from "g" and
/// reads what the crate wrote.
#[test]
fn a_committed_type_and_a_group_attribute_reference_start_at_the_group() {
    use rust_hdf5::DatatypeMessage;

    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_path_spellings_types_{}.h5",
        std::process::id()
    ));
    let file = H5File::create(&path).unwrap();
    let root = file.root_group();
    root.commit_datatype("rt", DatatypeMessage::f64_type())
        .unwrap();
    let g = root.create_group("g").unwrap();
    g.create_group("sub").unwrap();
    g.commit_datatype("t", DatatypeMessage::i32_type()).unwrap();
    for (name, ty) in [("d", "t"), ("d2", "./t"), ("d3", "/rt"), ("d4", "/g/t")] {
        g.new_dataset::<u8>()
            .committed_type(ty)
            .shape([2])
            .create(name)
            .unwrap();
    }
    let refused = g
        .new_dataset::<u8>()
        .committed_type("rt")
        .shape([2])
        .create("d5");
    assert!(refused.is_err(), "{:?}", refused.map(|_| ()));
    g.set_attr_object_reference("r", "/").unwrap();
    drop((root, g));
    file.close().unwrap();
    // A handle opens a reference attribute once its targets have addresses.
    let file = H5File::open_rw(&path).unwrap();
    let g = file.root_group().group("g").unwrap();
    g.attr("r")
        .unwrap()
        .write_object_references(&["sub"])
        .unwrap();
    drop(g);
    file.close().unwrap();

    let script = "import sys, h5py\n\
         with h5py.File(sys.argv[1], 'r') as f:\n\
         \x20   g = f['g']\n\
         \x20   addr = lambda o: h5py.h5o.get_info(o).addr\n\
         \x20   by = {addr(f[n].id): n for n in ('rt', 'g/t')}\n\
         \x20   for name in ('t', './t', '/rt', '/g/t', 'rt'):\n\
         \x20       try:\n\
         \x20           print(name, by[addr(h5py.h5t.open(g.id, name.encode()))])\n\
         \x20       except (KeyError, RuntimeError):\n\
         \x20           print(name, 'ERR')\n\
         \x20   for d in ('d', 'd2', 'd3', 'd4'):\n\
         \x20       print(d, by[addr(g[d].id.get_type())])\n\
         \x20   print('r', g[g.attrs['r']].name)\n";
    let want = "t g/t\n./t g/t\n/rt rt\n/g/t g/t\nrt ERR\nd g/t\nd2 g/t\nd3 rt\nd4 g/t\nr /g/sub";
    for py in PYTHONS.iter().filter(|py| present(py)) {
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I", "-c", script, path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), want, "{py}");
    }
    std::fs::remove_file(&path).ok();
}
