//! Hard links to the root group: libhdf5 resolves a name to the object it
//! reaches (`H5G_loc_find`), so a path through such a link reads and adds
//! the root group's own attributes. Each line of
//! `fixtures/root_alias_attrs.txt` is libhdf5's answer (1.14.6 and 2.0.0
//! agree); fixture from `fixtures/gen_root_alias_attrs.py`.

use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/root_alias_attrs.h5";

fn plan() -> Vec<Vec<String>> {
    std::fs::read_to_string("tests/fixtures/root_alias_attrs.txt")
        .unwrap()
        .lines()
        .map(|l| l.split(' ').map(str::to_string).collect())
        .collect()
}

#[test]
fn a_path_through_a_hard_link_to_the_root_reads_its_attributes() {
    let mut reader = SwmrFileReader::open(FIXTURE).unwrap();
    for line in plan().iter().filter(|l| l[0] == "read") {
        let (path, count, name) = (&line[1], &line[2], &line[3]);
        let names = reader.group_attr_names(path);
        assert_eq!(
            names.as_ref().map(Vec::len).ok(),
            Some(count.parse().unwrap()),
            "{path}: {names:?}"
        );
        let value = reader.group_attr_string(path, name);
        assert_eq!(value.ok().as_deref(), Some("root"), "{path}");
    }
}

#[test]
fn a_path_through_a_hard_link_to_the_root_adds_to_its_attributes() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_root_alias_attrs_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    let plan = plan();
    let mut writer = SwmrFileWriter::open_append(&path).unwrap();
    let mut wrong = Vec::new();
    for (i, line) in plan.iter().filter(|l| l[0] == "read").enumerate() {
        if let Err(e) = writer.set_group_attr_numeric(&line[1], &format!("k{i}"), &0i32) {
            wrong.push(format!("{}: {e}", line[1]));
        }
    }
    writer.close().unwrap();
    let root = plan.iter().find(|l| l[0] == "root").unwrap();
    let mut names = H5File::open(&path)
        .unwrap()
        .root_group()
        .attr_names()
        .unwrap();
    names.sort();
    std::fs::remove_file(&path).ok();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(names, root[1..]);
}
