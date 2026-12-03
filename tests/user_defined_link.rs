//! A user-defined link whose class has no registered handler is listed and
//! reported, as `H5Literate` and `H5Lget_info` report it, and following it
//! fails, as `H5G__traverse_ud` fails when `H5L_find_class` finds no class:
//! not as an absence, and not as a dangling soft link that leads to it.
//! Fixture from `fixtures/gen_user_defined_link.py`.

use rust_hdf5::{H5File, Hdf5Error, LinkClass};

const FILE: &str = "tests/fixtures/user_defined_link.h5";

/// Every path that follows `ud` (class 100) or `g/ud2` (class 65), with the
/// class it reaches.
const THROUGH: [(&str, &str); 7] = [
    ("ud", "100"),
    ("ud/x", "100"),
    ("s", "100"),
    ("s2", "100"),
    ("s/x", "100"),
    ("g/ud2", "65"),
    ("g/ud2/y", "65"),
];

fn assert_unregistered(path: &str, class: &str, err: Hdf5Error) {
    match err {
        Hdf5Error::Unsupported(why) => assert!(
            why.contains(&format!(
                "user-defined class {class}, which has no registered handler"
            )),
            "{path}: {why}"
        ),
        other => panic!("{path}: {other:?}"),
    }
}

#[test]
fn an_unregistered_link_is_listed_and_reported() {
    let file = H5File::open(FILE).unwrap();
    let root = file.root_group();
    assert_eq!(root.link_names().unwrap(), ["d", "g", "s", "s2", "ud"]);
    let g = root.group("g").unwrap();
    assert_eq!(g.link_names().unwrap(), ["in", "ud2"]);
    assert_eq!(
        root.link_class("ud").unwrap(),
        LinkClass::UserDefined { link_type: 100 }
    );
    assert_eq!(
        g.link_class("ud2").unwrap(),
        LinkClass::UserDefined { link_type: 65 }
    );
    assert_eq!(
        root.link_class("s").unwrap(),
        LinkClass::Soft { path: "/ud".into() }
    );
    assert_eq!(g.dataset_names().unwrap(), ["in"]);
}

#[test]
fn following_an_unregistered_link_fails_in_read_mode() {
    let file = H5File::open(FILE).unwrap();
    for (path, class) in THROUGH {
        assert_unregistered(path, class, file.dataset(path).err().unwrap());
        let group = file.root_group().group(path).map(|_| ());
        assert_unregistered(path, class, group.unwrap_err());
    }
    assert_eq!(
        file.dataset("d").unwrap().read_raw::<i64>().unwrap(),
        [0, 1, 2, 3]
    );
}

#[test]
fn following_an_unregistered_link_fails_in_write_mode() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_user_defined_link_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FILE, &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    for (name, class) in THROUGH {
        assert_unregistered(name, class, file.dataset(name).err().unwrap());
        let group = file.root_group().group(name).map(|_| ());
        assert_unregistered(name, class, group.unwrap_err());
    }
    assert_eq!(
        file.dataset("d").unwrap().read_raw::<i64>().unwrap(),
        [0, 1, 2, 3]
    );
    drop(file);
    let _ = std::fs::remove_file(&path);
}
