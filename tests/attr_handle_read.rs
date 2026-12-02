//! A read through an attribute handle gives what the handle last wrote, as
//! `H5Aread` gives the value `H5Awrite` left in the handle (H5Aint.c:912-913,
//! 926 and 769, 799 at eeba6ab8): an opened handle, of a dataset, a group
//! or a committed type, reads its write, and a handle from a builder reads
//! the attribute its write created, which a second write converts into.
//! Each read matches what libhdf5 1.14.6 and 2.0 read through their own
//! handles (`fixtures/gen_attr_handle_read.py`).

use rust_hdf5::types::VarLenUnicode;
use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/attr_handle_read.h5";
const GEN: &str = "tests/fixtures/gen_attr_handle_read.py";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn copy(who: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_attr_handle_read_{who}_{}.h5",
            std::process::id()
        ));
        std::fs::copy(FIXTURE, &path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn line<T: ToString>(name: &str, values: impl IntoIterator<Item = T>) -> String {
    let values: Vec<String> = values.into_iter().map(|v| v.to_string()).collect();
    format!("{name} {}\n", values.join(","))
}

fn paths(attr: &rust_hdf5::H5Attribute) -> Vec<String> {
    attr.read_references()
        .unwrap()
        .iter()
        .map(|r| r.path().unwrap().to_string())
        .collect()
}

#[test]
fn a_handle_reads_what_it_wrote() {
    let ours = Scratch::copy("ours");
    let file = H5File::open_rw(&ours.0).unwrap();
    let x = file.dataset("x").unwrap();
    let mut reads = String::new();

    let n = x.attr("n").unwrap();
    n.write_numeric(&7.9f64).unwrap();
    reads += &line("n", [n.read_numeric::<i32>().unwrap()]);
    for (name, values) in [
        ("v", &["new"][..]),
        ("f5", &["hello world"]),
        ("names", &["cd", "e"]),
    ] {
        let attr = x.attr(name).unwrap();
        attr.write_string_array(values).unwrap();
        reads += &line(name, attr.read_strings().unwrap());
    }
    let r = x.attr("ref").unwrap();
    r.write_object_references(&["/"]).unwrap();
    reads += &line("ref", paths(&r));
    let root = file.attr("r").unwrap();
    root.write_numeric(&70000i64).unwrap();
    reads += &line("r", root.read_numeric_as::<i64>().unwrap());
    let ct = file.named_datatype("ct").unwrap();
    let tn = ct.attr("tn").unwrap();
    tn.write_numeric(&7.9f64).unwrap();
    reads += &line("tn", tn.read_numeric_as::<i64>().unwrap());
    let tv = ct.attr("tv").unwrap();
    tv.write_string("new").unwrap();
    reads += &line("tv", [tv.read_string().unwrap()]);

    let c = x.new_attr::<i32>().shape([3u64]).create("c").unwrap();
    c.write_array(&[1i32, 2, 3]).unwrap();
    reads += &line("c", c.read_numeric_as::<i64>().unwrap());
    c.write_array(&[1.5f64, 2.5, -1.7]).unwrap();
    reads += &line("c", c.read_numeric_as::<i64>().unwrap());
    let s = x.new_attr::<VarLenUnicode>().shape(()).create("s").unwrap();
    for value in ["x", "yz"] {
        s.write_string(value).unwrap();
        reads += &line("s", [s.read_string().unwrap()]);
    }
    let bref = x.new_attr::<u64>().shape(()).create("bref").unwrap();
    bref.write_object_references(&["/x"]).unwrap();
    reads += &line("bref", paths(&bref));
    file.close().unwrap();

    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let theirs = Scratch::copy("theirs");
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I", GEN, "probe"])
            .arg(&theirs.0)
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(reads, String::from_utf8(out.stdout).unwrap(), "{py}");
    }
}

/// A reference to an object the write session created has no address
/// until close, so a read through the handle that wrote it refuses with the
/// reason a fresh open gives, instead of the value the write replaced.
#[test]
fn a_handle_refuses_to_read_a_reference_with_no_address_yet() {
    let ours = Scratch::copy("unwritten");
    let file = H5File::open_rw(&ours.0).unwrap();
    file.new_dataset::<i32>()
        .shape([1u64])
        .create("y")
        .unwrap()
        .write_raw(&[0i32])
        .unwrap();
    let x = file.dataset("x").unwrap();
    let r = x.attr("ref").unwrap();
    r.write_object_references(&["/y"]).unwrap();
    let why = "whose address is written when the file is closed";
    let err = r.read_references().unwrap_err().to_string();
    assert!(err.contains(why), "{err}");
    let err = x.attr("ref").err().unwrap().to_string();
    assert!(err.contains(why), "{err}");
    file.close().unwrap();

    let file = H5File::open(&ours.0).unwrap();
    let r = file.dataset("x").unwrap().attr("ref").unwrap();
    assert_eq!(paths(&r), ["/y"]);
}
