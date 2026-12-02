//! A classic group whose links an append session leaves alone keeps its
//! symbol table as the file has it, as libhdf5 writes a table only through
//! `H5G__stab_insert` and `H5G__stab_remove` (H5Gstab.c:278, :310 at
//! eeba6ab8): a session that changes nothing leaves a version-0 file byte for
//! byte as it was. Fixtures from `fixtures/gen_reopen_symbol_tables.py`.

use std::path::PathBuf;

use rust_hdf5::H5File;

const FIXTURES: [&str; 3] = ["stab_plain.h5", "stab_groups.h5", "stab_links.h5"];

fn copied(fixture: &str, label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_reopen_stab_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(format!("tests/fixtures/{fixture}"), &path).unwrap();
    path
}

#[test]
fn a_session_that_changes_nothing_leaves_a_classic_file_as_it_was() {
    for name in FIXTURES {
        let path = copied(name, &format!("same_{name}"));
        H5File::open_rw(&path).unwrap().close().unwrap();
        assert!(
            std::fs::read(&path).unwrap()
                == std::fs::read(format!("tests/fixtures/{name}")).unwrap(),
            "{name}"
        );
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn a_write_rebuilds_the_tables_it_changes_and_the_next_session_keeps_them() {
    for (name, at) in [
        ("stab_plain.h5", "e"),
        ("stab_groups.h5", "e"),
        ("stab_groups.h5", "g/e"),
        ("stab_links.h5", "e"),
    ] {
        let label = format!("{name}_{}", at.replace('/', "_"));
        let path = copied(name, &label);
        let file = H5File::open_rw(&path).unwrap();
        file.new_dataset::<i64>()
            .shape([50])
            .create(at)
            .unwrap()
            .write_raw(&(0..50).collect::<Vec<i64>>())
            .unwrap();
        file.close().unwrap();
        let written = std::fs::read(&path).unwrap();
        H5File::open_rw(&path).unwrap().close().unwrap();
        assert!(std::fs::read(&path).unwrap() == written, "{label}");

        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset(at).unwrap().read_raw::<i64>().unwrap(),
            (0..50).collect::<Vec<i64>>(),
            "{label}"
        );
        assert!(
            file.dataset("d").unwrap().read_raw::<i32>().is_ok(),
            "{label}"
        );
        if name == "stab_groups.h5" {
            assert_eq!(
                file.dataset("g/x").unwrap().read_raw::<i32>().unwrap(),
                (0..5).collect::<Vec<i32>>(),
                "{label}"
            );
        }
        std::fs::remove_file(&path).unwrap();
    }
}
