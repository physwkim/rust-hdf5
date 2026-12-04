//! A write through a handle opened on an attribute keeps the attribute's
//! dataspace, maximum dimensions included, whichever route the value takes:
//! strings, object references or numbers, as `H5Awrite` changes nothing but
//! the value (H5Oattribute.c:805-806 at eeba6ab8). A file written through
//! the crate's handles reads, under libhdf5 1.14.6 and 2.0, as the same
//! writes through their `H5Awrite` leave it
//! (`fixtures/gen_attr_handle_max_dims.py`).

pub mod common;

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/attr_handle_max_dims.h5";
const GEN: &str = "tests/fixtures/gen_attr_handle_max_dims.py";

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn copy(who: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_attr_handle_max_dims_{who}_{}.h5",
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

fn python(py: &std::path::Path, args: &[&str]) -> String {
    common::run_python(py, |c| c.arg(GEN).args(args))
}

#[test]
fn a_handle_write_keeps_the_maximum_dimensions() {
    let ours = Scratch::copy("ours");
    let file = H5File::open_rw(&ours.0).unwrap();
    let x = file.dataset("x").unwrap();
    x.attr("vs")
        .unwrap()
        .write_string_array(&["a", "b"])
        .unwrap();
    x.attr("fs")
        .unwrap()
        .write_string_array(&["cd", "efghij"])
        .unwrap();
    x.attr("rf")
        .unwrap()
        .write_object_references(&["/", "/x"])
        .unwrap();
    x.attr("n").unwrap().write_array(&[1i32, 2]).unwrap();
    file.close().unwrap();

    for py in common::pythons("the libhdf5 write comparison") {
        let theirs = Scratch::copy("theirs");
        python(&py, &["write", theirs.0.to_str().unwrap()]);
        let describe = |path: &Scratch| python(&py, &["describe", path.0.to_str().unwrap()]);
        assert_eq!(describe(&ours), describe(&theirs), "{}", py.display());
    }
}
