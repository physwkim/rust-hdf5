//! libhdf5 fixes a dataset's fill value at `H5Dcreate`: it is a creation
//! property, and `H5Z_set_local` runs once there (H5Dint.c:1281 at
//! eeba6ab8), so the stored chunks and the stored fill always agree. A fill
//! value set once the dataset's storage holds elements is refused, whether
//! this writer stored them or the file came with them
//! (`fixtures/gen_fill_value_after_storage.py`, libhdf5 1.14.6 and 2.0), or
//! it placed them at create, and libhdf5 reads back the elements as written.

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::{FileLocking, FilterPipeline, H5File, ScaleType};

const FIXTURE: &str = "tests/fixtures/fill_value_after_storage.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_fill_value_after_storage_{tag}_{}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// What libhdf5 reads of `name`: its elements, then its fill value.
fn libhdf5_reads(path: &std::path::Path, name: &str) -> Vec<String> {
    let script = "import sys, h5py\n\
                  with h5py.File(sys.argv[1], 'r') as f:\n\
                  \x20   d = f[sys.argv[2]]\n\
                  \x20   print(d[()].ravel().tolist(), d.fillvalue)\n";
    let mut seen = Vec::new();
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args(["-I", "-c", script, path.to_str().unwrap(), name])
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        seen.push(String::from_utf8(out.stdout).unwrap().trim().to_string());
    }
    seen
}

fn assert_refused(r: rust_hdf5::Result<()>, what: &str) {
    let err = r.expect_err(what);
    assert!(err.to_string().contains("fill"), "{what}: {err}");
}

#[test]
fn a_fill_value_after_stored_frames_is_refused() {
    let path = Scratch::new("frames");
    let mut w = SwmrFileWriter::create_with_locking(&path.0, FileLocking::Disabled).unwrap();
    let pipeline = FilterPipeline::scaleoffset(ScaleType::Int, 0).unwrap();
    let ds = w
        .create_streaming_dataset_compressed::<i32>("frames", &[4], pipeline)
        .unwrap();
    let frame = |v: [i32; 4]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    w.append_frame(ds, &frame([0, 1, 2, 3])).unwrap();
    w.flush().unwrap();
    assert_refused(w.set_dataset_fill_value(ds, &7i32), "fill after a frame");
    w.append_frame(ds, &frame([0, 5, 6, 7])).unwrap();
    w.close().unwrap();

    let want = [0, 1, 2, 3, 0, 5, 6, 7];
    let file = H5File::open(&path.0).unwrap();
    assert_eq!(
        file.dataset("frames").unwrap().read_raw::<i32>().unwrap(),
        want
    );
    for seen in libhdf5_reads(&path.0, "frames") {
        assert_eq!(seen, "[0, 1, 2, 3, 0, 5, 6, 7] 0");
    }
}

#[test]
fn a_fill_value_after_a_contiguous_write_is_refused() {
    let path = Scratch::new("block");
    let mut w = SwmrFileWriter::create_with_locking(&path.0, FileLocking::Disabled).unwrap();
    let ds = w
        .create_dataset_typed("block", rust_hdf5::DatatypeMessage::i32_type(), &[4])
        .unwrap();
    let bytes: Vec<u8> = [0i32, 1, 2, 3]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    w.write_dataset_raw(ds, &bytes).unwrap();
    assert_refused(w.set_dataset_fill_value(ds, &7i32), "fill after a write");
    w.close().unwrap();

    let file = H5File::open(&path.0).unwrap();
    assert_eq!(
        file.dataset("block").unwrap().read_raw::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
    for seen in libhdf5_reads(&path.0, "block") {
        assert_eq!(seen, "[0, 1, 2, 3] 0");
    }
}

#[test]
fn a_fill_value_after_strings_stored_at_create_is_refused() {
    let path = Scratch::new("strings");
    let mut w = SwmrFileWriter::create_with_locking(&path.0, FileLocking::Disabled).unwrap();
    let ds = w.write_string_dataset("s", &["alpha", "beta"]).unwrap();
    assert_refused(
        w.set_dataset_fill_value_bytes(ds, &[0; 16]),
        "fill after strings",
    );
    w.close().unwrap();

    let file = H5File::open(&path.0).unwrap();
    assert_eq!(
        file.dataset("s").unwrap().read_vlen_strings().unwrap(),
        ["alpha", "beta"]
    );
    let script = "import sys, h5py\n\
                  with h5py.File(sys.argv[1], 'r') as f:\n\
                  \x20   print(f['s'][()].tolist())\n";
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args(["-I", "-c", script, path.0.to_str().unwrap()])
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "[b'alpha', b'beta']",
            "{py}"
        );
    }
}

#[test]
fn a_fill_value_for_a_dataset_libhdf5_wrote_is_refused() {
    let path = Scratch::new("reopened");
    std::fs::copy(FIXTURE, &path.0).unwrap();
    let mut w = SwmrFileWriter::open_append_with_locking(&path.0, FileLocking::Disabled).unwrap();
    for name in ["frames", "block"] {
        let ds = w.dataset_index(name).unwrap().unwrap();
        assert_refused(w.set_dataset_fill_value(ds, &7i32), name);
    }
    w.close().unwrap();

    let file = H5File::open(&path.0).unwrap();
    for name in ["frames", "block"] {
        assert_eq!(
            file.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            [0, 1, 2, 3],
            "{name}"
        );
        for seen in libhdf5_reads(&path.0, name) {
            assert_eq!(seen, "[0, 1, 2, 3] 0", "{name}");
        }
    }
}
