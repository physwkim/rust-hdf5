//! A symbol-table group holding a link whose name is not UTF-8 is searched
//! by the bytes of each name, as `H5G__node_found` compares them, so the
//! other names are found and absent ones absent, in a read-only open and in
//! a write session. Fixture from `fixtures/gen_link_name_bytes.py`.

use rust_hdf5::{H5File, Hdf5Error};

const FIXTURE: &str = "tests/fixtures/link_name_bytes.h5";

fn assert_lookups(file: &H5File) {
    for name in ["g/a", "g/z"] {
        assert_eq!(
            file.dataset(name).unwrap().read_raw::<i64>().unwrap(),
            [0, 1],
            "{name}"
        );
    }
    let g = file.root_group().group("g").unwrap();
    for name in ["zz", "b"] {
        assert!(
            matches!(g.link_class(name), Err(Hdf5Error::NotFound(_))),
            "{name}"
        );
        assert!(
            matches!(
                file.dataset(&format!("g/{name}")),
                Err(Hdf5Error::NotFound(_))
            ),
            "{name}"
        );
    }
}

#[test]
fn a_name_that_is_not_utf8_leaves_the_other_names_found() {
    assert_lookups(&H5File::open(FIXTURE).unwrap());
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_link_name_bytes_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    let rw = H5File::open_rw(&path).unwrap();
    assert_lookups(&rw);
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}
