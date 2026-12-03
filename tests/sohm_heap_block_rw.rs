//! A file whose shared-message heap has a block that does not read opens for
//! writing, as libhdf5 1.14.6 and 2.0 open it: the reopen leaves the table
//! and heap as found, and only the attributes in that block fail when read.
//! A session that changes no shared message leaves the file as it found it.
//! A session that changes the table goes into it around that block. Fixture
//! from `fixtures/gen_sohm_heap_block.py`.

use rust_hdf5::{H5File, Hdf5Error};

/// Whether `py` is here to run its libhdf5 check; stderr says when it is not.
fn present(py: &str) -> bool {
    let here = std::path::Path::new(py).exists();
    if !here {
        eprintln!("skipping {py}: not present");
    }
    here
}

type Attrs = Vec<(&'static str, Vec<i64>)>;

#[test]
fn a_shared_message_heap_with_a_block_that_does_not_read_opens_for_writing() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_sohm_heap_block_rw_{}.h5",
        std::process::id()
    ));
    std::fs::copy("tests/fixtures/sohm_heap_block.h5", &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    for i in 0..30 {
        let group = file.root_group().group(&format!("g{i:02}")).unwrap();
        let read = group.attr("a").map(|a| a.read_numeric_as::<i64>().unwrap());
        match read {
            Err(Hdf5Error::Unsupported(_)) if (4..=8).contains(&i) => {}
            Ok(v) if !(4..=8).contains(&i) => {
                assert_eq!(v, (0..16).map(|k| k + 1000 * i).collect::<Vec<i64>>())
            }
            other => panic!("g{i:02}: {other:?}"),
        }
    }
    file.close().unwrap();
    assert!(
        std::fs::read(&path).unwrap()
            == std::fs::read("tests/fixtures/sohm_heap_block.h5").unwrap(),
        "the session changed the file"
    );
    std::fs::remove_file(&path).ok();
}

/// Adding an attribute, a group holding one and deleting a group each change
/// the shared-message table; a reopen goes into the table it found, around the
/// heap block that does not read, as libhdf5 1.14.6 and 2.0 do for the same
/// session (`gen_sohm_heap_block.py` replays it and prints what they read).
#[test]
fn a_session_that_changes_the_table_goes_around_the_block_that_does_not_read() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_sohm_heap_block_session_{}.h5",
        std::process::id()
    ));
    std::fs::copy("tests/fixtures/sohm_heap_block.h5", &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    let root = file.root_group();
    root.group("g00")
        .unwrap()
        .set_attr_array_numeric("b", &[77i64])
        .unwrap();
    let h: Vec<i64> = (0..16).map(|k| k + 99000).collect();
    root.create_group("h")
        .unwrap()
        .set_attr_array_numeric("a", &h)
        .unwrap();
    root.delete_link("g01").unwrap();
    file.close().unwrap();

    let values = |base: i64| -> Vec<i64> { (0..16).map(|k| k + base).collect() };
    let mut expected: Vec<(String, Option<Attrs>)> = (0..30)
        .filter(|&i| i != 1)
        .map(|i| {
            let attrs = (!(4..=8).contains(&i)).then(|| vec![("a", values(1000 * i))]);
            (format!("g{i:02}"), attrs)
        })
        .collect();
    expected[0].1.as_mut().unwrap().push(("b", vec![77]));
    expected.push(("h".into(), Some(vec![("a", h)])));

    let file = H5File::open(&path).unwrap();
    let root = file.root_group();
    for (name, attrs) in &expected {
        let group = root.group(name).unwrap();
        match attrs {
            None => assert!(group.attr("a").is_err(), "{name}"),
            Some(attrs) => {
                for (key, want) in attrs {
                    let got: Vec<i64> = group.attr(key).unwrap().read_numeric_as().unwrap();
                    assert_eq!(&got, want, "{name}/{key}");
                }
            }
        }
    }
    assert!(root.group("g01").is_err());
    drop(file);

    let report: String = expected
        .iter()
        .map(|(name, attrs)| match attrs {
            None => format!("{name} unreadable\n"),
            Some(attrs) => {
                let attrs: Vec<String> = attrs
                    .iter()
                    .map(|(key, v)| format!("('{key}', {v:?})"))
                    .collect();
                format!("{name} [{}]\n", attrs.join(", "))
            }
        })
        .collect();
    let pythons: Vec<String> = match std::env::var("RUST_HDF5_TEST_PYTHON") {
        Ok(p) => vec![p],
        Err(_) => [
            "/home/stevek/micromamba/envs/tomo/bin/python",
            "/home/stevek/micromamba/envs/h5py316/bin/python",
        ]
        .iter()
        .map(|p| p.to_string())
        .collect(),
    };
    for py in pythons.iter().filter(|p| present(p)) {
        let out = std::process::Command::new(py)
            .arg("-I")
            .arg("tests/fixtures/gen_sohm_heap_block.py")
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout), report, "{py}");
    }
    std::fs::remove_file(&path).ok();
}
