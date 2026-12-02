//! A write through an attribute handle writes into the handle's dataspace,
//! the attribute's own or the one its builder gave, one value per element,
//! as `H5Awrite` does (H5Aint.c:853-858 at eeba6ab8); an attribute of no
//! elements, the NULL dataspace's or a zero extent, takes the write and keeps
//! what it has. A file written through the crate's handles reads, under
//! libhdf5 1.14.6 and 2.0, as the same writes through their `H5Awrite` leave
//! `fixtures/gen_attr_handle_space.py`'s fixture.

use rust_hdf5::types::VarLenUnicode;
use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/attr_handle_space.h5";
const GEN: &str = "tests/fixtures/gen_attr_handle_space.py";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn copy(who: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_attr_handle_space_{who}_{}.h5",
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

fn python(py: &str, args: &[&str]) -> String {
    let out = std::process::Command::new("timeout")
        .args(["15", py, "-I", GEN])
        .args(args)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py} {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn a_handle_writes_into_its_dataspace() {
    let ours = Scratch::copy("ours");
    let file = H5File::open_rw(&ours.0).unwrap();
    let x = file.dataset("x").unwrap();
    let refused = |r: rust_hdf5::Result<()>, needs: &str| {
        let err = r.unwrap_err().to_string();
        assert!(err.contains(needs), "{err}");
    };

    let null = x.attr("null").unwrap();
    assert!(null.is_null().unwrap());
    null.write_array(&[1i32, 2, 3]).unwrap();
    null.write_string("x").unwrap();
    x.attr("none").unwrap().write_array::<i32>(&[]).unwrap();
    refused(
        x.attr("three").unwrap().write_numeric(&9i32),
        "needs 3 elements, got 1",
    );

    let one = x
        .new_attr::<VarLenUnicode>()
        .shape([1u64])
        .create("one")
        .unwrap();
    one.write_string("x").unwrap();
    assert_eq!(one.shape().unwrap(), [1]);
    x.new_attr::<i32>()
        .shape([2u64, 3])
        .create("grid")
        .unwrap()
        .write_array(&[0i32, 1, 2, 3, 4, 5])
        .unwrap();
    let bad = x.new_attr::<i32>().shape([3u64]).create("bad").unwrap();
    refused(bad.write_numeric(&1i32), "needs 3 elements, got 1");
    refused(bad.write_string("x"), "needs 3 elements, got 1");
    file.close().unwrap();

    let file = H5File::open(&ours.0).unwrap();
    let x = file.dataset("x").unwrap();
    assert!(x.attr("null").unwrap().is_null().unwrap());
    assert_eq!(x.attr("one").unwrap().read_strings().unwrap(), ["x"]);
    assert!(x.attr("bad").is_err());
    drop(file);

    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let theirs = Scratch::copy("theirs");
        python(py, &["write", theirs.0.to_str().unwrap()]);
        assert_eq!(
            python(py, &["describe", ours.0.to_str().unwrap()]),
            python(py, &["describe", theirs.0.to_str().unwrap()]),
            "{py}"
        );
    }
}
