//! A committed datatype's attributes are its own set, as a dataset's are:
//! libhdf5 1.14.6 and 2.0 write one through its handle (`H5O__attr_write`,
//! H5Oattribute.c:853 at eeba6ab8), compact or dense, and an attribute
//! sharing another type counts on it. libhdf5's h5dump and h5ls read each
//! file as libhdf5's own session leaves it. Fixtures from
//! `fixtures/gen_type_attribute_writes.py`.

mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const FIXTURES: [&str; 2] = [
    "tests/fixtures/type_attribute_writes.h5",
    "tests/fixtures/type_attribute_writes_v1.h5",
];

fn copy(fixture: &str, label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_type_attribute_writes_{label}_{}_{}",
        std::process::id(),
        fixture.rsplit('/').next().unwrap()
    ));
    std::fs::copy(fixture, &path).unwrap();
    path
}

fn int(f: &H5File, ty: &str, name: &str) -> i32 {
    let t = f.named_datatype(ty).unwrap();
    t.attr(name).unwrap().read_numeric::<i32>().unwrap()
}

/// What libhdf5's tools read: each attribute's value, and each type's count.
fn libhdf5_reads(path: &Path, values: &[(&str, &str)], links: &[(&str, u32)]) {
    if let Some(h5dump) = common::h5_tool("", "h5dump") {
        for (attr, value) in values {
            let out = std::process::Command::new(&h5dump)
                .args(["-a", attr])
                .arg(path)
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && text.contains(value),
                "{attr}: {text}"
            );
        }
    }
    if let Some(h5ls) = common::h5_tool("", "h5ls") {
        for (ty, count) in links {
            let out = std::process::Command::new(&h5ls)
                .arg("-v")
                .arg(format!("{}/{ty}", path.display()))
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && text.contains(&format!("Links:     {count}\n")),
                "{ty}: {text}"
            );
        }
    }
}

#[test]
fn a_session_that_changes_nothing_leaves_the_file_as_it_was() {
    for fixture in FIXTURES {
        let path = copy(fixture, "same");
        H5File::open_rw(&path).unwrap().close().unwrap();
        assert!(
            std::fs::read(&path).unwrap() == std::fs::read(fixture).unwrap(),
            "{fixture}"
        );
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn an_attribute_of_a_committed_type_is_written_through_its_handle() {
    for fixture in FIXTURES {
        let path = copy(fixture, "write");
        let f = H5File::open_rw(&path).unwrap();
        let write = |ty: &str, name: &str, value: i32| {
            let t = f.named_datatype(ty).unwrap();
            t.attr(name).unwrap().write_numeric(&value).unwrap();
        };
        write("t", "a", 9);
        write("td", "k5", 55);
        write("tt", "y", 2);
        assert_eq!(
            [int(&f, "t", "a"), int(&f, "td", "k5"), int(&f, "tt", "y")],
            [9, 55, 2],
            "{fixture}"
        );
        f.close().unwrap();

        let f = H5File::open(&path).unwrap();
        assert_eq!(
            [int(&f, "t", "a"), int(&f, "td", "k5"), int(&f, "td", "k9")],
            [9, 55, 9],
            "{fixture}"
        );
        assert_eq!([int(&f, "tt", "x"), int(&f, "tt", "y")], [5, 2]);
        let td = f.named_datatype("td").unwrap();
        assert_eq!(td.attr_names().unwrap().len(), 10, "{fixture}");
        assert_eq!(f.dataset("d").unwrap().read_raw::<i32>().unwrap(), [1, 2]);
        drop(f);
        libhdf5_reads(
            &path,
            &[
                ("/t/a", "(0): 9"),
                ("/t/f", "(0): 1.5, 2.5, 3.5"),
                ("/td/k5", "(0): 55"),
                ("/td/k9", "(0): 9"),
                ("/tt/x", "(0): 5"),
                ("/tt/y", "(0): 2"),
            ],
            &[("t", 3), ("td", 1), ("tt", 1)],
        );
        std::fs::remove_file(&path).unwrap();
    }
}
