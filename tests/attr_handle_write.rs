//! A write through a handle opened on an attribute, of a dataset or of a
//! committed type, converts the value into the attribute's own datatype and
//! changes nothing else, as `H5Awrite` does (H5Aint.c:864-904,
//! H5Oattribute.c:805-806 at eeba6ab8): a committed type stays committed,
//! its reference count unmoved, even where the type's own attributes do not
//! read; strings keep their string type, a fixed-length one cut or padded
//! as it declares. A file written through the crate's handles reads, under
//! libhdf5 1.14.6 and 2.0, as the same writes through their `H5Awrite`
//! leave it (`fixtures/gen_attr_handle_write.py`).

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/attr_handle_write.h5";
const GEN: &str = "tests/fixtures/gen_attr_handle_write.py";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn copy(from: &str, who: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_attr_handle_write_{who}_{}_{}",
            std::process::id(),
            from.rsplit('/').next().unwrap()
        ));
        std::fs::copy(from, &path).unwrap();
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

/// `ours`'s `objects` read under each libhdf5 as its own `write` leaves a
/// copy of `fixture`.
fn twins(fixture: &str, write: &str, ours: &Scratch, objects: &[&str]) {
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let theirs = Scratch::copy(fixture, "theirs");
        python(py, &[write, theirs.0.to_str().unwrap()]);
        let describe = |path: &Scratch| {
            let mut args = vec!["describe", path.0.to_str().unwrap()];
            args.extend(objects);
            python(py, &args)
        };
        assert_eq!(describe(ours), describe(&theirs), "{py} {fixture}");
    }
}

#[test]
fn a_handle_write_converts_into_the_stored_type() {
    let ours = Scratch::copy(FIXTURE, "ours");
    let file = H5File::open_rw(&ours.0).unwrap();
    let x = file.dataset("x").unwrap();
    let a = |name: &str| x.attr(name).unwrap();
    a("i4x3").write_array(&[1.5f64, 2.5, -1.7]).unwrap();
    a("u1").write_numeric(&300i32).unwrap();
    a("u1n").write_numeric(&-5i32).unwrap();
    a("f4").write_numeric(&0.1f64).unwrap();
    a("i2be").write_numeric(&70000i64).unwrap();
    a("committed").write_numeric(&5.9f64).unwrap();
    a("vascii").write_string("hey").unwrap();
    a("vutf8").write_string("héllo").unwrap();
    a("fixedu4").write_string("héllo").unwrap();
    a("fixed5").write_string("hello world").unwrap();
    a("fixed5sp").write_string("hi").unwrap();
    a("fixed5np").write_string("hi").unwrap();
    a("names").write_string_array(&["ab", "cdef"]).unwrap();
    a("vnames").write_string_array(&["x", "yz"]).unwrap();
    a("ref").write_object_references(&["/"]).unwrap();
    let ct = file.named_datatype("ct").unwrap();
    ct.attr("ti").unwrap().write_numeric(&70000i64).unwrap();
    ct.attr("ts").unwrap().write_string("hey").unwrap();

    let refused = |r: rust_hdf5::Result<()>, why: &str| {
        let err = r.unwrap_err().to_string();
        assert!(err.contains(why), "{err}");
    };
    refused(
        a("i4x3").write_string_array(&["1", "2", "3"]),
        "which strings do not convert to",
    );
    refused(a("u1").write_string("7"), "which strings do not convert to");
    refused(a("vascii").write_string("héllo"), "ASCII, which \"héllo\"");
    refused(a("fixed5").write_string("héllo"), "ASCII, which \"héllo\"");
    refused(
        a("u1").write_object_references(&["/x"]),
        "which object references do not convert to",
    );
    file.close().unwrap();

    let file = H5File::open(&ours.0).unwrap();
    let x = file.dataset("x").unwrap();
    assert_eq!(
        x.attr("committed").unwrap().read_numeric::<i32>().unwrap(),
        5
    );
    assert_eq!(x.attr("fixed5").unwrap().read_string().unwrap(), "hell");
    assert_eq!(
        x.attr("names").unwrap().read_strings().unwrap(),
        ["ab", "cde"]
    );
    let ct = file.named_datatype("ct").unwrap();
    assert_eq!(
        ct.attr("ti").unwrap().read_numeric_as::<i64>().unwrap(),
        [32767]
    );
    assert_eq!(ct.attr("ts").unwrap().read_string().unwrap(), "hey");
    drop(file);
    twins(FIXTURE, "write", &ours, &["x", "ct"]);
}

/// The reviewer's case: a committed type whose own attributes do not read,
/// named once more than by the attribute, loses that name; a value written
/// into the attribute leaves the type and its count alone, as libhdf5
/// writes it, where replacing the attribute would free the type.
#[test]
fn a_handle_write_keeps_a_committed_type_it_cannot_free() {
    for fixture in [
        "tests/fixtures/unread_type_free.h5",
        "tests/fixtures/unread_type_free_v1.h5",
    ] {
        let ours = Scratch::copy(fixture, "ours");
        let file = H5File::open_rw(&ours.0).unwrap();
        file.delete_link("tx").unwrap();
        file.dataset("x")
            .unwrap()
            .attr("a")
            .unwrap()
            .write_numeric(&5i32)
            .unwrap();
        file.close().unwrap();
        let file = H5File::open(&ours.0).unwrap();
        assert_eq!(
            file.dataset("x")
                .unwrap()
                .attr("a")
                .unwrap()
                .read_numeric::<i32>()
                .unwrap(),
            5,
            "{fixture}"
        );
        drop(file);
        twins(fixture, "write-committed", &ours, &["x"]);
    }
}

/// A VAX float attribute keeps its type and takes each value converted to
/// the words libhdf5 1.14.6 stores (H5Tconv_float.c:580-594 at
/// hdf5_1.14.6). libhdf5 2.0 reorders only half of each value
/// (H5Tconv_float.c:615-631 at eeba6ab8), so its own write differs; each
/// version reads 1.14.6's write as it reads the crate's.
#[test]
fn a_handle_write_converts_into_a_vax_float() {
    const VALUES: [f64; 6] = [1.0, -2.5, 0.15625, 3.0e30, 0.0, -0.0];
    for fixture in [
        "tests/fixtures/vax_float_v1.h5",
        "tests/fixtures/vax_float_v2.h5",
    ] {
        let ours = Scratch::copy(fixture, "ours");
        let file = H5File::open_rw(&ours.0).unwrap();
        let host = file.dataset("host").unwrap();
        host.attr("f4")
            .unwrap()
            .write_array(&VALUES.map(|v| v as f32))
            .unwrap();
        host.attr("f8").unwrap().write_array(&VALUES).unwrap();
        file.close().unwrap();
        let file = H5File::open(&ours.0).unwrap();
        let host = file.dataset("host").unwrap();
        for (name, want) in [("f4", VALUES.map(|v| f64::from(v as f32))), ("f8", VALUES)] {
            let got = host.attr(name).unwrap().read_numeric_as::<f64>().unwrap();
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.map(f64::to_bits),
                "{fixture} {name}"
            );
        }
        drop(file);

        let [v1_14, v2_0] = PYTHONS;
        if !std::path::Path::new(v1_14).exists() {
            eprintln!("skipping {v1_14}: not present");
            continue;
        }
        let theirs = Scratch::copy(fixture, "theirs");
        python(v1_14, &["write-vax", theirs.0.to_str().unwrap()]);
        for py in PYTHONS {
            if !std::path::Path::new(py).exists() {
                eprintln!("skipping {py}: not present");
                continue;
            }
            let describe =
                |path: &Scratch| python(py, &["describe", path.0.to_str().unwrap(), "host"]);
            assert_eq!(describe(&ours), describe(&theirs), "{py} {fixture}");
        }
        if std::path::Path::new(v2_0).exists() {
            let theirs = Scratch::copy(fixture, "theirs_2_0");
            python(v2_0, &["write-vax", theirs.0.to_str().unwrap()]);
            let describe =
                |path: &Scratch| python(v2_0, &["describe", path.0.to_str().unwrap(), "host"]);
            assert_ne!(describe(&ours), describe(&theirs), "{fixture}");
        } else {
            eprintln!("skipping {v2_0}: not present");
        }
    }
}
