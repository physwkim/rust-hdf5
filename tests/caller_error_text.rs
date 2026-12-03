//! A caller's bad argument is refused as a bad request, in words that do
//! not blame the file: a strided read past the extent is refused before its
//! buffer is sized, as libhdf5's read refuses the selection
//! (`fixtures/gen_caller_error_text.py`), and a virtual dataset source name
//! with a format specifier other than `%b` is refused as `H5Pset_virtual` does
//! ("invalid format specifier", H5Dvirtual.c:1691 at eeba6ab8).

use rust_hdf5::{H5File, Hdf5Error, Selection};

const FIXTURE: &str = "tests/fixtures/caller_error_text.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const BLAMES_FILE: [&str; 2] = ["corrupt", "invalid data"];

/// `(count, block)` over a start of 0 and a stride of 1.
const PAST_EXTENT: [(u64, u64); 3] = [(u64::MAX, 1), (1 << 62, 1), (1, u64::MAX)];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn bad_request<T: std::fmt::Debug>(r: rust_hdf5::Result<T>, what: &str, says: &str) {
    match r {
        Err(Hdf5Error::InvalidState(e)) => {
            assert!(e.contains(says), "{what}: {e}");
            for blame in BLAMES_FILE {
                assert!(!e.contains(blame), "{what}: {e}");
            }
        }
        other => panic!("{what}: {other:?}"),
    }
}

/// Each libhdf5's answer to the strided reads, then to the source names.
const LIBHDF5: &str = r#"
import sys, h5py, numpy as np
U = h5py.h5s.UNLIMITED
with h5py.File(sys.argv[1], "r") as f:
    d = f["t"]
    for count, block in [(U, 1), (1 << 62, 1), (1, U)]:
        s = d.id.get_space()
        s.select_hyperslab((0,), (count,), stride=(1,), block=(block,))
        try:
            d.id.read(h5py.h5s.create_simple((4,)), s, np.zeros(4, "<i4"))
            print("read")
        except Exception as e:
            print(e)
for name in [b"src%d.h5", b"plain.h5"]:
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    space = h5py.h5s.create_simple((4,))
    try:
        dcpl.set_virtual(space, name, b"/s", space)
        print("set")
    except Exception as e:
        print(e)
"#;

#[test]
fn a_strided_read_past_the_extent_is_a_bad_request() {
    let d = H5File::open(FIXTURE).unwrap().dataset("t").unwrap();
    for (count, block) in PAST_EXTENT {
        bad_request(
            d.read_hyperslab::<i32>(&[0], &[1], &[count], &[block]),
            &format!("count {count} block {block}"),
            "out of bounds",
        );
    }
    assert_eq!(
        d.read_hyperslab::<i32>(&[0], &[2], &[4], &[1]).unwrap(),
        [0, 2, 4, 6]
    );
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args(["-I", "-c", LIBHDF5, FIXTURE])
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let seen = String::from_utf8(out.stdout).unwrap();
        let seen: Vec<&str> = seen.lines().collect();
        for line in &seen[..3] {
            assert!(line.contains("not within extent"), "{py}: {line}");
        }
        assert!(
            seen[3].contains("invalid format specifier"),
            "{py}: {}",
            seen[3]
        );
        assert_eq!(seen[4], "set", "{py}");
    }
}

#[test]
fn a_source_name_with_a_bad_specifier_is_a_bad_request() {
    let path = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_caller_error_text_{}.h5",
        std::process::id()
    )));
    let file = H5File::create(&path.0).unwrap();
    bad_request(
        file.new_dataset::<i32>()
            .shape([4])
            .virtual_mapping(Selection::All, "src%d.h5", "/s", [4u64], Selection::All)
            .create("v")
            .map(|_| ()),
        "source name",
        "invalid format specifier",
    );
    file.new_dataset::<i32>()
        .shape([4])
        .virtual_mapping(Selection::All, "plain.h5", "/s", [4u64], Selection::All)
        .create("v")
        .unwrap();
    file.close().unwrap();
}
