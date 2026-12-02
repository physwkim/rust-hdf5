//! An external link whose value has a version or flag `H5L__extern_query`
//! refuses has no info: its class and every listing of its group fail, as
//! `H5Lget_info` and `H5Literate` do, while its siblings still answer and
//! following it fails; in a write session too, where the group "k" is read
//! as it is kept, by its bytes. Fixture from
//! `fixtures/gen_external_link_query.py`.

use rust_hdf5::{H5File, Hdf5Error, LinkClass};

const FILE: &str = "tests/fixtures/external_link_query.h5";
const VERSION: &str = "bad version number for external link";
const FLAGS: &str = "bad flags for external link";

fn assert_no_info<T: std::fmt::Debug>(what: &str, why: &str, got: rust_hdf5::Result<T>) {
    match got {
        Err(Hdf5Error::Unsupported(msg)) => assert!(msg.contains(why), "{what}: {msg}"),
        other => panic!("{what}: {other:?}"),
    }
}

fn assert_answers(file: &H5File) {
    let root = file.root_group();
    let g = root.group("g").unwrap();
    let k = root.group("k").unwrap();
    for (group, why) in [(&root, VERSION), (&g, FLAGS), (&k, VERSION)] {
        let name = group.name();
        assert_no_info(name, why, group.link_names());
        assert_no_info(name, why, group.dataset_names());
        assert_no_info(name, why, group.group_names());
        assert_no_info(name, why, group.named_datatype_names());
    }
    assert_no_info("bad", VERSION, root.link_class("bad"));
    assert_no_info("g/badf", FLAGS, root.link_class("g/badf"));
    assert_no_info("badf", FLAGS, g.link_class("badf"));
    assert_no_info("badk", VERSION, k.link_class("badk"));
    for path in ["bad", "bad/q", "g/badf", "g/badf/q", "k/badk"] {
        let open = file.dataset(path).map(|_| ());
        assert!(matches!(open, Err(Hdf5Error::Unsupported(_))), "{path}");
    }
    let through = root.link_class("bad/q");
    assert!(
        matches!(through, Err(Hdf5Error::Unsupported(_))),
        "{through:?}"
    );
    assert_eq!(root.link_class("a").unwrap(), LinkClass::Hard);
    assert_eq!(g.link_class("in").unwrap(), LinkClass::Hard);
    assert_eq!(
        file.dataset("z").unwrap().read_raw::<i64>().unwrap(),
        [0, 1, 2]
    );
    for path in ["g/in", "k/in"] {
        assert_eq!(
            file.dataset(path).unwrap().read_raw::<i64>().unwrap(),
            [0, 1]
        );
    }
}

#[test]
fn a_link_with_no_info_fails_its_class_and_its_group_listing() {
    assert_answers(&H5File::open(FILE).unwrap());
}

#[test]
fn a_write_session_answers_the_same_and_keeps_the_link() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_external_link_query_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FILE, &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    assert_answers(&file);
    file.new_dataset::<i32>()
        .shape([1u64])
        .create("added")
        .unwrap()
        .write_raw(&[7])
        .unwrap();
    assert_answers(&file);
    file.close().unwrap();
    let file = H5File::open(&path).unwrap();
    assert_answers(&file);
    assert_eq!(
        file.dataset("added").unwrap().read_raw::<i32>().unwrap(),
        [7]
    );
    drop(file);
    let _ = std::fs::remove_file(&path);
}
