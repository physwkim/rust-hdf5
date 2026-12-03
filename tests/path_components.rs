//! Object paths with `.`, doubled, leading and trailing `/` components,
//! looked up from the root group and from a group, read-only and read-write.
//! `H5G__traverse_real` starts a path that begins with `/` at the root group
//! and steps over every empty and `.` component; a path whose steps end in
//! `.` opens the object it walked to and names no link, so no link
//! operation acts on it. Each line of `fixtures/path_components.txt` and
//! `fixtures/path_components_ops.txt` is libhdf5's answer (1.14.6 and 2.0.0
//! agree); fixture from `fixtures/gen_path_components.py`.

use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::{H5File, H5Group, LinkClass};

fn named<T>(opened: rust_hdf5::Result<T>, name: impl Fn(&T) -> String) -> String {
    opened.map_or_else(|_| "ERR".to_string(), |o| name(&o))
}

fn link(from: &H5Group, path: &str) -> String {
    match from.link_class(path) {
        Ok(LinkClass::Hard) => "hard".to_string(),
        Ok(LinkClass::Soft { .. }) => "soft".to_string(),
        Ok(other) => format!("{other:?}"),
        Err(_) => "ERR".to_string(),
    }
}

fn check(file: &H5File, writer: bool) -> Vec<String> {
    let mut wrong = Vec::new();
    let plan = std::fs::read_to_string("tests/fixtures/path_components.txt").unwrap();
    for line in plan.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let (start, path, dset, group, dtype, class) = (f[0], f[1], f[2], f[3], f[4], f[5]);
        let from = match start {
            "/" => file.root_group(),
            _ => file.root_group().group(start).unwrap(),
        };
        // A dataset opens from a group only through a write handle; the
        // dataset's own name is not exposed, so only whether it opens is
        // compared.
        let opened = match (start, writer) {
            ("/", _) => Some(file.dataset(path).is_ok()),
            (_, true) => Some(from.dataset_writer(path).is_ok()),
            (_, false) => None,
        };
        if opened.is_some_and(|ok| ok != (dset != "ERR")) {
            wrong.push(format!("{line}: dataset opens: {opened:?}"));
        }
        let got = named(from.group(path), |g| g.name().to_string());
        if got != group {
            wrong.push(format!("{line}: group {got}"));
        }
        let got = named(from.named_datatype(path), |t| t.name().to_string());
        if got != dtype {
            wrong.push(format!("{line}: datatype {got}"));
        }
        let got = link(&from, path);
        if got != class {
            wrong.push(format!("{line}: link {got}"));
        }
    }
    wrong
}

#[test]
fn a_path_walks_as_libhdf5_walks_it_read_only() {
    let file = H5File::open("tests/fixtures/path_components.h5").unwrap();
    let wrong = check(&file, false);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_path_walks_as_libhdf5_walks_it_read_write() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_path_components_{}.h5",
        std::process::id()
    ));
    std::fs::copy("tests/fixtures/path_components.h5", &path).unwrap();
    let wrong = check(&H5File::open_rw(&path).unwrap(), true);
    std::fs::remove_file(&path).ok();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_path_creates_and_deletes_as_libhdf5_does() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_path_components_ops_{}.h5",
        std::process::id()
    ));
    std::fs::copy("tests/fixtures/path_components.h5", &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    let x = file.root_group().group("x").unwrap();
    let mut wrong = Vec::new();
    let plan = std::fs::read_to_string("tests/fixtures/path_components_ops.txt").unwrap();
    for line in plan.lines() {
        let (op, rest) = line.split_once(' ').unwrap();
        let (p, want) = rest.rsplit_once(' ').unwrap();
        let got = match op {
            "group" => file.create_group(p).map(drop),
            "dataset" => file.new_dataset::<i32>().shape([1]).create(p).map(drop),
            "delete" => file.delete_link(p),
            "hard" => x.link(p, "/g/s"),
            "soft" => x.create_soft_link(p, "/g/s"),
            "external" => x.create_external_link(p, "other.h5", "/d"),
            "names" => {
                let got = x.link_names().map(|n| n.join(","));
                if got.as_deref().ok() != Some(want) {
                    wrong.push(format!("{line}: {got:?}"));
                }
                continue;
            }
            _ => {
                let got = link(&file.root_group(), p);
                if got != want {
                    wrong.push(format!("{line}: {got}"));
                }
                continue;
            }
        };
        if got.is_ok() != (want == "ok") {
            wrong.push(format!("{line}: {got:?}"));
        }
    }
    drop((x, file));
    std::fs::remove_file(&path).ok();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn every_path_to_the_root_names_its_attributes_under_swmr() {
    let mut reader = SwmrFileReader::open("tests/fixtures/path_components.h5").unwrap();
    for root in ["/", ".", "/./", "//", "./"] {
        assert_eq!(reader.group_attr_names(root).unwrap(), ["r"], "{root}");
        assert_eq!(
            reader.group_attr_string(root, "r").unwrap(),
            "root",
            "{root}"
        );
    }
    assert_eq!(reader.group_attr_names("./g/").unwrap(), ["a"]);

    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_path_components_swmr_{}.h5",
        std::process::id()
    ));
    let mut writer = SwmrFileWriter::create(&path).unwrap();
    writer.set_group_attr_string("/./", "k", "v").unwrap();
    writer.close().unwrap();
    let read = H5File::open(&path).unwrap().attr_string("k");
    std::fs::remove_file(&path).ok();
    assert_eq!(read.unwrap(), "v");
}
