//! A dense attribute set holding a record libhdf5 cannot decode takes every
//! change a lookup by another name reaches: libhdf5 1.14.6 and 2.0 compare a
//! record by name only on a hash match (H5Abtree2.c:232-238 at eeba6ab8), so
//! they write, create, replace and delete those attributes and fail each
//! lookup of the record's own name. A delete taking the set below
//! `min_dense` reads every record back into the header (H5Oattribute.c:1316)
//! and fails; libhdf5 has removed the attribute by then, this crate refuses
//! first. Fixture from `fixtures/gen_dense_undecoded_attributes.py`.

mod common;

use rust_hdf5::{DatatypeMessage, H5File};

const FIXTURE: &str = "tests/fixtures/dense_undecoded_attributes.h5";

fn copy(label: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_dense_undecoded_attributes_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    path
}

#[test]
fn a_session_that_changes_nothing_leaves_the_file_as_it_was() {
    let path = copy("same");
    H5File::open_rw(&path).unwrap().close().unwrap();
    assert!(std::fs::read(&path).unwrap() == std::fs::read(FIXTURE).unwrap());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_dense_set_takes_every_change_its_lookups_reach() {
    let path = copy("session");
    let f = H5File::open_rw(&path).unwrap();
    let u = f.dataset("u").unwrap();
    u.attr("a5").unwrap().write_numeric(&55i32).unwrap();
    let int = |v: i32| (DatatypeMessage::i32_type(), v.to_le_bytes().to_vec());
    let (dt, v) = int(5);
    u.set_attr_typed("new", dt, v).unwrap();
    let a0 = 2.5f64.to_le_bytes().to_vec();
    u.set_attr_typed("a0", DatatypeMessage::f64_type(), a0)
        .unwrap();
    assert!(u.attr("zq_bad").is_err());
    let (dt, v) = int(3);
    let err = u.set_attr_typed("zq_bad", dt, v).unwrap_err().to_string();
    assert!(err.contains("cannot change attribute 'zq_bad'"), "{err}");
    assert!(u.attr_names().is_err());
    assert_eq!(u.attr("a5").unwrap().read_numeric::<i32>().unwrap(), 55);
    assert_eq!(u.header_attr_count().unwrap(), 13);
    let t = f.root_group().group("t").unwrap();
    let (dt, v) = int(9);
    t.set_attr_typed("tn", dt, v).unwrap();
    t.attr("t3").unwrap().write_numeric(&33i32).unwrap();
    let s = f.dataset("s").unwrap();
    let err = s.set_scale(Some("y")).unwrap_err().to_string();
    assert!(err.contains("below dense storage"), "{err}");
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let u = f.dataset("u").unwrap();
    let int = |name: &str| u.attr(name).unwrap().read_numeric::<i32>().unwrap();
    assert_eq!(
        [int("good"), int("a5"), int("new"), int("a9")],
        [7, 55, 5, 9]
    );
    assert_eq!(u.attr("a0").unwrap().read_numeric::<f64>().unwrap(), 2.5);
    assert!(u.attr("zq_bad").is_err());
    assert!(u.attr_names().is_err());
    assert_eq!(u.header_attr_count().unwrap(), 13);
    let t = f.root_group().group("t").unwrap();
    let int = |name: &str| t.attr(name).unwrap().read_numeric::<i32>().unwrap();
    assert_eq!([int("t3"), int("tn")], [33, 9]);
    assert_eq!(t.header_attr_count().unwrap(), 12);
    let s = f.dataset("s").unwrap();
    assert_eq!(s.header_attr_count().unwrap(), 6);
    assert_eq!(s.attr("NAME").unwrap().read_string().unwrap(), "x");

    if let Some(h5dump) = common::h5_tool("", "h5dump") {
        let dump = |attr: &str| {
            std::process::Command::new(&h5dump)
                .args(["-a", attr])
                .arg(&path)
                .output()
                .unwrap()
        };
        for (attr, value) in [
            ("/u/a5", "(0): 55"),
            ("/u/new", "(0): 5"),
            ("/u/a0", "(0): 2.5"),
            ("/u/good", "(0): 7"),
            ("/t/t3", "(0): 33"),
            ("/t/tn", "(0): 9"),
            ("/s/CLASS", "DIMENSION_SCALE"),
        ] {
            let out = dump(attr);
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && text.contains(value),
                "{attr}: {text}"
            );
        }
        for attr in ["/u/zq_bad", "/t/zq_tbad", "/s/zq_sbad"] {
            assert!(!dump(attr).status.success(), "{attr}");
        }
    }
    std::fs::remove_file(&path).unwrap();
}
