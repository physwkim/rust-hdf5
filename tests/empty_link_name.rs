//! A link with an empty name is no link to libhdf5: `H5G__ent_to_link`
//! refuses a symbol table entry with one, and `H5O__link_decode` a link
//! message with one or with an empty soft link value. Every listing that
//! meets such an entry fails, as does a lookup that meets it, while a lookup
//! that does not meet it answers as before. A symbol table soft link with an
//! empty value is a link all the same. Fixtures from
//! `fixtures/gen_empty_link_name.py`; libhdf5 1.14.6 and 2.0 answer alike.

use rust_hdf5::{H5File, Hdf5Error, LinkClass, TargetPath};

const STAB: &str = "tests/fixtures/empty_link_name.h5";
const LATEST: &str = "tests/fixtures/empty_link_name_latest.h5";
fn reads(file: &H5File, path: &str) {
    assert_eq!(
        file.dataset(path).unwrap().read_raw::<i64>().unwrap(),
        [0, 1],
        "{path}"
    );
}

fn refused<T: std::fmt::Debug>(what: &str, got: rust_hdf5::Result<T>) {
    match got {
        Err(Hdf5Error::Unsupported(why)) => assert!(why.contains("empty"), "{what}: {why}"),
        other => panic!("{what}: {other:?}"),
    }
}

fn absent(file: &H5File, path: &str) {
    assert!(
        matches!(file.dataset(path), Err(Hdf5Error::NotFound(_))),
        "{path}"
    );
}

fn refs(file: &H5File) -> Vec<Option<String>> {
    file.root_group()
        .attr("refs")
        .unwrap()
        .read_references()
        .unwrap()
        .iter()
        .map(|r| match r.target_path().unwrap() {
            TargetPath::Named(path) => Some(path.clone()),
            TargetPath::SearchFailed(_) => None,
            other => panic!("{other:?}"),
        })
        .collect()
}

fn assert_stab(file: &H5File) {
    let e = file.root_group().group("e").unwrap();
    assert_eq!(e.link_names().unwrap(), ["a", "v"]);
    assert_eq!(
        e.link_class("v").unwrap(),
        LinkClass::Soft {
            path: String::new()
        }
    );
    reads(file, "e/a");
    let g = file.root_group().group("g").unwrap();
    refused("g link_names", g.link_names());
    // The entry of "a" sorts before the empty name, so the search for "a"
    // passes it by (`H5G__node_found` compares bytes).
    absent(file, "g/a");
    absent(file, "g/m");
    absent(file, "g/zz");
    reads(file, "g/z");
    reads(file, "x");
    refused("dataset_names", file.dataset_names());
    assert_eq!(refs(file), [Some("/e/a".to_string()), None, None, None]);
}

fn assert_latest(file: &H5File) {
    let root = file.root_group();
    for group in ["c", "cs", "d"] {
        refused(group, root.group(group).unwrap().link_names());
    }
    // A compact group's lookup decodes its messages in order up to the
    // name, so one past the empty name fails.
    reads(file, "c/a");
    for name in ["c/z", "c/m", "c/zz"] {
        refused(name, file.dataset(name).map(|_| ()));
    }
    reads(file, "cs/a");
    reads(file, "cs/z");
    for name in ["cs/v", "cs/m", "cs/zz"] {
        refused(name, file.dataset(name).map(|_| ()));
    }
    // A dense group's lookup decodes only the records of the name's hash.
    for name in ["d/a", "d/z", "d/f00"] {
        reads(file, name);
    }
    absent(file, "d/m");
    absent(file, "d/zz");
    refused(
        "d/<H>",
        file.dataset(&format!("d/{}", "m".repeat(4200))).map(|_| ()),
    );
    reads(file, "x");
    refused("dataset_names", file.dataset_names());
    assert_eq!(refs(file), vec![None; 4]);
}

fn both_opens(fixture: &str, check: impl Fn(&H5File)) {
    check(&H5File::open(fixture).unwrap());
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_empty_link_name_{}_{}",
        std::process::id(),
        std::path::Path::new(fixture)
            .file_name()
            .unwrap()
            .to_string_lossy()
    ));
    std::fs::copy(fixture, &path).unwrap();
    let rw = H5File::open_rw(&path).unwrap();
    check(&rw);
    rw.close().unwrap();
    check(&H5File::open(&path).unwrap());
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_symbol_table_entry_with_an_empty_name_fails_its_groups_listing() {
    both_opens(STAB, assert_stab);
}

#[test]
fn a_link_message_with_an_empty_name_or_soft_value_does_not_decode() {
    both_opens(LATEST, assert_latest);
}

#[test]
fn a_soft_link_needs_a_target() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_empty_soft_target_{}.h5",
        std::process::id()
    ));
    let file = H5File::create(&path).unwrap();
    assert!(file.create_soft_link("v", "").is_err());
    assert!(file.root_group().create_soft_link("v", "").is_err());
    file.close().unwrap();
    assert!(H5File::open(&path)
        .unwrap()
        .root_group()
        .link_names()
        .unwrap()
        .is_empty());
    std::fs::remove_file(&path).ok();
}
