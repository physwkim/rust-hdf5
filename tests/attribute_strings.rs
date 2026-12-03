//! `H5Attribute::read_strings` reads a string attribute of either string
//! class, scalar or array, by `H5Dataset::read_strings`' padding and
//! character-set rules, and `read_strings_lossy` as its lossy counterpart.
//! The fixture's bytes are the ones libhdf5 1.14.6 and 2.0 read alike
//! (`fixtures/gen_attribute_strings.py`).

use rust_hdf5::{H5Attribute, H5File, Hdf5Error};

const FIXTURE: &str = "tests/fixtures/attribute_strings.h5";

const READS: [(&str, &[&str]); 7] = [
    ("fz", &["abc"]),
    ("fn", &["a", "bc", "def", ""]),
    ("fs", &["ab", "cdef"]),
    ("fu", &["é", "żół"]),
    ("vs", &["héllo"]),
    ("va", &["", "x", "日本"]),
    ("empty", &[]),
];

fn refused(what: &str, got: rust_hdf5::Result<Vec<String>>, says: &str) {
    match got {
        Err(Hdf5Error::InvalidState(why)) => assert!(why.contains(says), "{what}: {why}"),
        other => panic!("{what}: {other:?}"),
    }
}

fn check_attr(on: &str, attr: impl Fn(&str) -> H5Attribute) {
    for (name, want) in READS {
        assert_eq!(attr(name).read_strings().unwrap(), want, "{on} {name}");
        assert_eq!(
            attr(name).read_strings_lossy().unwrap(),
            want,
            "{on} {name}"
        );
    }
    refused(on, attr("vb").read_strings(), "string 1 declares the ASCII");
    assert_eq!(
        attr("vb").read_strings_lossy().unwrap(),
        ["ok", "caf\u{FFFD}"],
        "{on}"
    );
    refused(on, attr("fb").read_strings(), "string 0 declares UTF-8");
    assert_eq!(
        attr("fb").read_strings_lossy().unwrap(),
        ["\u{FFFD}\u{FFFD}"],
        "{on}"
    );
    refused(on, attr("int").read_strings(), "only for string attributes");
    assert_eq!(attr("vs").read_string().unwrap(), "héllo", "{on}");
    assert_eq!(attr("fz").read_string().unwrap(), "abc", "{on}");
}

fn check(file: &H5File) {
    check_attr("/", |name| file.attr(name).unwrap());
    let ds = file.dataset("d").unwrap();
    check_attr("/d", |name| ds.attr(name).unwrap());
}

fn temp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("rust_hdf5_{name}_{}.h5", std::process::id()))
}

#[test]
fn a_string_attribute_reads_as_one_string_per_element() {
    check(&H5File::open(FIXTURE).unwrap());
    let path = temp("attribute_strings");
    std::fs::copy(FIXTURE, &path).unwrap();
    let rw = H5File::open_rw(&path).unwrap();
    check(&rw);
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_string_array_attribute_this_crate_writes_reads_back() {
    let path = temp("attribute_strings_written");
    let file = H5File::create(&path).unwrap();
    let ds = file.new_dataset::<i32>().shape([4]).create("d").unwrap();
    let names = ds
        .new_attr::<rust_hdf5::types::VarLenUnicode>()
        .shape([2, 2])
        .create("names")
        .unwrap();
    assert!(names.read_strings().is_err());
    names.write_string_array(&["a", "bé", "", "日"]).unwrap();
    ds.new_attr::<rust_hdf5::types::VarLenUnicode>()
        .shape(())
        .create("one")
        .unwrap()
        .write_string("x")
        .unwrap();
    let check = |ds: &rust_hdf5::H5Dataset| {
        assert_eq!(
            ds.attr("names").unwrap().read_strings().unwrap(),
            ["a", "bé", "", "日"]
        );
        assert_eq!(ds.attr("one").unwrap().read_strings().unwrap(), ["x"]);
    };
    check(&ds);
    file.close().unwrap();
    check(&H5File::open(&path).unwrap().dataset("d").unwrap());
    std::fs::remove_file(&path).ok();
}
