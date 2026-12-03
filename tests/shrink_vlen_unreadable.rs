//! A shrink of a vlen dataset frees the heap objects the elements it strands
//! name, which libhdf5 never does: its prune reads no chunk wholly outside
//! the new extent and fills the rest without freeing anything
//! (`H5D__chunk_prune_fill`, H5Dchunk.c:6165 at eeba6ab8). So neither a heap
//! that does not read nor a stranded chunk that does not decode fails the
//! shrink; what does not free stays. The fixtures
//! (`fixtures/gen_shrink_vlen_unreadable.py`) hold one dataset per chunk
//! index; libhdf5 1.14.6 and 2.0 shrink each of them.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const NAMES: [&str; 4] = ["v1", "ea", "fa", "bt2"];

/// `bt2` is 4 x 16; the others are 16 long. Every shrink is of the last
/// dimension.
fn extent(name: &str, n: u64) -> Vec<u64> {
    if name == "bt2" {
        vec![4, n]
    } else {
        vec![n]
    }
}

/// The first row's elements `from..from + n`.
fn read_row(file: &H5File, name: &str, from: u64, n: u64) -> Vec<String> {
    let (starts, counts) = if name == "bt2" {
        (vec![0, from], vec![1, n])
    } else {
        (vec![from], vec![n])
    };
    file.dataset(name)
        .unwrap()
        .read_strings_slice(&starts, &counts)
        .unwrap()
}

/// The global heap collections, whose signatures are broken.
fn broken_collections(path: &Path) -> Vec<Vec<u8>> {
    let bytes = std::fs::read(path).unwrap();
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(at) = bytes[from..].windows(4).position(|w| w == b"GCOX") {
        let at = from + at;
        let size = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
        found.push(bytes[at..at + size as usize].to_vec());
        from = at + 4;
    }
    found
}

/// Shrink every dataset of the fixture through `steps` to 6, see it at 6
/// after close, and grow it back to 16 with fill past 6, in the crate and in
/// libhdf5. Returns the file, closed.
fn shrink(fixture: &str, steps: &[u64]) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_shrink_vlen_unreadable_{fixture}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture_path(fixture), &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    for name in NAMES {
        let ds = file.dataset(name).unwrap();
        for &n in steps {
            ds.set_extent(&extent(name, n))
                .unwrap_or_else(|e| panic!("{name} to {n}: {e}"));
        }
    }
    file.close().unwrap();
    let file = H5File::open_rw(&path).unwrap();
    for name in NAMES {
        let ds = file.dataset(name).unwrap();
        assert_eq!(ds.shape().unwrap(), extent(name, 6), "{name}");
        ds.set_extent(&extent(name, 16)).unwrap();
        assert_eq!(read_row(&file, name, 6, 10), [""; 10], "{name}");
    }
    file.close().unwrap();
    for py in PYTHONS.iter().filter(|py| Path::new(py).exists()) {
        const SCRIPT: &str = "import h5py, sys\n\
            with h5py.File(sys.argv[1], 'r') as f:\n\
            \x20   print(' '.join(f'{k}={f[k].shape[-1]}:{sorted(set(f[k][..., 6:].ravel().tolist()))}' for k in ('v1', 'ea', 'fa', 'bt2')))\n";
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I", "-c", SCRIPT, path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8(out.stdout).unwrap().trim(),
            "v1=16:[b''] ea=16:[b''] fa=16:[b''] bt2=16:[b'']",
            "{py}"
        );
    }
    path
}

fn fixture_path(fixture: &str) -> String {
    format!("tests/fixtures/shrink_vlen_unreadable_{fixture}.h5")
}

/// Every element a shrink strands names an object of a heap that does not
/// read: the first shrink only cuts through the last chunk, the second also
/// leaves two wholly outside. The collections stay as they were.
#[test]
fn a_vlen_shrink_over_a_heap_that_does_not_read_succeeds() {
    let path = shrink("heap", &[14, 6]);
    let kept = broken_collections(Path::new(&fixture_path("heap")));
    assert!(!kept.is_empty());
    assert_eq!(broken_collections(&path), kept);
    std::fs::remove_file(&path).unwrap();
}

/// The chunk a shrink to 6 leaves wholly outside does not inflate, so the
/// heap objects it names cannot be found; libhdf5 never reads it.
#[cfg(feature = "deflate")]
#[test]
fn a_vlen_shrink_past_a_chunk_that_does_not_decode_succeeds() {
    let path = shrink("chunk", &[6]);
    let file = H5File::open(&path).unwrap();
    for name in NAMES {
        assert_eq!(
            read_row(&file, name, 0, 6),
            ["s00", "s01", "s02", "s03", "s04", "s05"],
            "{name}"
        );
    }
    drop(file);
    std::fs::remove_file(&path).unwrap();
}
