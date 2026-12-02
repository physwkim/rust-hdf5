//! A link whose name, or soft link value, is not UTF-8 is compared, listed
//! and followed by libhdf5 by its bytes. This crate looks every other name
//! up as libhdf5 does, whatever stores the group, and fails what would have
//! to present that link — its group's listings, a file listing, a lookup of
//! the soft link — with an error that says so. Fixtures from
//! `fixtures/gen_link_name_bytes.py`; libhdf5 1.14.6 and 2.0 answer alike.

use rust_hdf5::{H5File, Hdf5Error, TargetPath};

const STAB: &str = "tests/fixtures/link_name_bytes.h5";
const LATEST: &str = "tests/fixtures/link_name_bytes_latest.h5";

fn not_utf8<T: std::fmt::Debug>(what: &str, got: rust_hdf5::Result<T>) {
    match got {
        Err(Hdf5Error::Unsupported(why)) => assert!(why.contains("not UTF-8"), "{what}: {why}"),
        other => panic!("{what}: {other:?}"),
    }
}

fn reads(file: &H5File, path: &str) {
    assert_eq!(
        file.dataset(path).unwrap().read_raw::<i64>().unwrap(),
        [0, 1],
        "{path}"
    );
}

/// `group` holds "a", b"caf\xe9" and "z".
fn assert_name_group(file: &H5File, group: &str) {
    reads(file, &format!("{group}/a"));
    reads(file, &format!("{group}/z"));
    let g = file.root_group().group(group).unwrap();
    for name in ["zz", "b"] {
        assert!(
            matches!(g.link_class(name), Err(Hdf5Error::NotFound(_))),
            "{group}/{name}"
        );
        assert!(
            matches!(
                file.dataset(&format!("{group}/{name}")),
                Err(Hdf5Error::NotFound(_))
            ),
            "{group}/{name}"
        );
    }
    not_utf8(&format!("{group} link_names"), g.link_names());
    not_utf8(&format!("{group} dataset_names"), g.dataset_names());
}

/// `group` holds "a", "z" and "v", a soft link whose value is not UTF-8.
fn assert_soft_group(file: &H5File, group: &str) {
    reads(file, &format!("{group}/a"));
    reads(file, &format!("{group}/z"));
    let g = file.root_group().group(group).unwrap();
    not_utf8(&format!("{group}/v link_class"), g.link_class("v"));
    not_utf8(
        &format!("{group}/v"),
        file.dataset(&format!("{group}/v")).map(|_| ()),
    );
    not_utf8(&format!("{group} link_names"), g.link_names());
}

fn assert_file(file: &H5File, names: &[&str], softs: &[&str], refs: &[&str]) {
    for group in names {
        assert_name_group(file, group);
    }
    for group in softs {
        assert_soft_group(file, group);
    }
    reads(file, "x");
    not_utf8("dataset_names", file.dataset_names());
    let got: Vec<String> = file
        .root_group()
        .attr("refs")
        .unwrap()
        .read_references()
        .unwrap()
        .iter()
        .map(|r| match r.target_path().unwrap() {
            TargetPath::Named(path) => path.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(got, refs);
}

fn both_opens(fixture: &str, check: impl Fn(&H5File)) {
    check(&H5File::open(fixture).unwrap());
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_link_name_bytes_{}_{}",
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
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_symbol_table_link_that_is_not_utf8_leaves_the_other_names_found() {
    both_opens(STAB, |file| {
        assert_file(file, &["g"], &["s"], &["/g/a", "/g/z", "/s/a", "/x"])
    });
}

#[test]
fn a_link_message_that_is_not_utf8_leaves_the_other_names_found() {
    both_opens(LATEST, |file| {
        assert_file(
            file,
            &["c", "d"],
            &["cs", "ds"],
            &["/c/a", "/c/z", "/d/a", "/d/z", "/cs/a", "/ds/z", "/x"],
        )
    });
}
