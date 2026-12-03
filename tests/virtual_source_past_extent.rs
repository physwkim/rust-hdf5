//! A bounded mapping reads more of its source than the source's extent
//! holds once the source shrank, while it is empty, or when the mapping
//! says it is larger. libhdf5 keeps the source selection where the mapping
//! puts it (`H5S_extent_copy`, H5Dvirtual.c:1453-1457 at eeba6ab8) and
//! reads it through the source's storage (`H5D__virtual_read_one_src`,
//! :3286-3302): each chunk the selection meets is looked up and read whole,
//! past the extent too, and an external file is read on past it along the
//! slowest dimension up to the end of its slots. Where libhdf5 reads bytes
//! no element at that place holds (after a contiguous or compact block,
//! past an array index's slots, another element's bytes), the crate
//! refuses. Past the chunk grid in a faster dimension libhdf5 fails
//! ("can't insert duplicate key") and the crate reads the index there.
//! Answers of libhdf5 1.14.6 and 2.0.0 (alike) from
//! `fixtures/gen_virtual_source_past_extent.py`.

use rust_hdf5::{ChunkIndex, H5File, Hyperslab, RegularHyperslab, Selection};
use std::path::{Path, PathBuf};

const FIXTURES: [&str; 2] = [
    "tests/fixtures/virtual_source_past_extent.h5",
    "tests/fixtures/virtual_source_past_extent_v1.h5",
];

/// The fixtures beside the external files their sources name.
struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Dir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_virtual_source_past_extent_{tag}_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for f in FIXTURES {
            std::fs::copy(f, dir.join(Path::new(f).file_name().unwrap())).unwrap();
        }
        for (name, from, n) in [
            ("past_unlim.bin", 200, 10),
            ("past_exact.bin", 100, 10),
            ("past_rows.bin", 300, 20),
            ("past_part.bin", 700, 12),
        ] {
            let bytes: Vec<u8> = (from..from + n).flat_map(i32::to_le_bytes).collect();
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        Self(dir)
    }

    fn path(&self, i: usize) -> PathBuf {
        self.0.join(Path::new(FIXTURES[i]).file_name().unwrap())
    }
}

const READS: [(&str, &[i32]); 13] = [
    ("v1", &[1, 2, 7, 7]),
    ("v3", &[1, 2, 3, 7]),
    ("v0", &[7, 7, 7, 7]),
    ("vzc", &[0, 0, 0, 0]),
    ("v16", &[1, 2, 7, 7]),
    ("vimp", &[1, 2, 7, 7]),
    ("outer", &[5, 6, 9, 9]),
    ("vd", &[20, 21, 22, 99, 7, 7, 7, 7]),
    ("vnever", &[1, 2, 3, 4, 5, 7, 7, 7]),
    ("vdflt", &[1, 2, 3, 4, 5, 0, 0, 0]),
    ("vfa", &[1, 2, 3, 7, 7, 7, 7, 7]),
    ("vimp8", &[1, 2, 3, 7, 0, 0, 0, 0]),
    ("v2d", &[0, 1, 2, 7, 4, 5, 6, 7, 7, 7, 7, 7]),
];

/// libhdf5 reads bytes no element at that place holds, or fails.
const REFUSED: [(&str, &str); 6] = [
    ("vc", "exceeds extent 2"),
    ("vcp", "exceeds extent 2"),
    (
        "vimp10",
        "chunk coordinate 4 in dimension 0 is outside the chunk grid",
    ),
    ("vsingle", "single-chunk index"),
    (
        "vfixed",
        "chunk coordinate 2 in dimension 0 is outside the chunk grid",
    ),
    (
        "vea2",
        "chunk coordinate 2 in dimension 1 is outside the chunk grid",
    ),
];

fn reads_as_libhdf5_does(file: &H5File, how: &str) {
    for (name, want) in READS {
        let ds = file.dataset(name).unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), want, "{how} {name}");
        assert_eq!(
            ds.read_numeric_as::<i64>().unwrap(),
            want.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
            "{how} {name} as i64"
        );
        if ds.shape().unwrap().len() == 1 {
            let n = want.len() as u64;
            assert_eq!(
                ds.read_slice::<i32>(&[1], &[2]).unwrap(),
                want[1..3],
                "{how} {name}[1:3]"
            );
            assert_eq!(
                ds.read_slice::<i32>(&[n - 1], &[1]).unwrap(),
                want[want.len() - 1..],
                "{how} {name}[-1]"
            );
        }
    }
    let v2d = file.dataset("v2d").unwrap();
    assert_eq!(
        v2d.read_slice::<i32>(&[1, 2], &[2, 2]).unwrap(),
        [6, 7, 7, 7],
        "{how} v2d[1:3, 2:4]"
    );
    let vd = file.dataset("vd").unwrap();
    assert_eq!(
        vd.read_slice::<i32>(&[3], &[1]).unwrap(),
        [99],
        "{how} vd[3]"
    );
    let vstride = file.dataset("vstride").unwrap();
    assert_eq!(vstride.read_raw::<i32>().unwrap(), [1, 7], "{how} vstride");

    for (name, why) in REFUSED {
        let ds = file.dataset(name).unwrap();
        let err = ds.read_raw::<i32>().unwrap_err().to_string();
        assert!(err.contains(why), "{how} {name}: {err}");
    }

    // libhdf5 fails both reads; the crate reads the index, which holds no
    // chunk past column 3 after the shrink.
    let row = |r: i32| [100 * r, 100 * r + 1, 100 * r + 2, 7, 7, 7];
    let vcols = file.dataset("vcols").unwrap();
    assert_eq!(
        vcols.read_raw::<i32>().unwrap(),
        (0..4).flat_map(row).collect::<Vec<_>>(),
        "{how} vcols"
    );
    let vcols_stride = file.dataset("vcols_stride").unwrap();
    assert_eq!(
        vcols_stride.read_raw::<i32>().unwrap(),
        (0..4)
            .flat_map(|r| [100 * r, 100 * r + 2, 7])
            .collect::<Vec<_>>(),
        "{how} vcols_stride"
    );
}

#[test]
fn a_source_smaller_than_its_mapping_reads_past_its_extent_as_libhdf5_does() {
    let dir = Dir::new("main");
    let file = H5File::open(dir.path(0)).unwrap();
    assert_eq!(
        file.dataset("simp").unwrap().chunk_index().unwrap(),
        Some(ChunkIndex::Implicit)
    );
    reads_as_libhdf5_does(&file, "read-only");
    drop(file);

    let file = H5File::open_rw(dir.path(0)).unwrap();
    reads_as_libhdf5_does(&file, "read-write");
    file.close().unwrap();
}

/// An external file is read on past the extent along the slowest dimension,
/// as far as its slots reach, a row they hold only part of included. The files lie beside the fixture copy, found
/// through `HDF5_EXTFILE_PREFIX=${ORIGIN}`, which only a process this test
/// starts can have: neither libhdf5 nor the crate hands a virtual dataset's
/// own prefix property to its sources.
#[test]
fn an_external_source_reads_on_past_its_extent_along_rows() {
    const TEST: &str = "an_external_source_reads_on_past_its_extent_along_rows";
    const ROOT: &str = "RUST_HDF5_PAST_EXTENT_DIR";
    let Some(root) = std::env::var_os(ROOT) else {
        let dir = Dir::new("external");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([TEST, "--exact"])
            .env(ROOT, &dir.0)
            .env("HDF5_EXTFILE_PREFIX", "${ORIGIN}")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("test result: ok. 1 passed"),
            "{stdout}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    };
    let path = Path::new(&root).join(Path::new(FIXTURES[0]).file_name().unwrap());
    for how in ["read-only", "read-write"] {
        let file = match how {
            "read-only" => H5File::open(&path).unwrap(),
            _ => H5File::open_rw(&path).unwrap(),
        };
        let vxu = file.dataset("vxu").unwrap();
        assert_eq!(
            vxu.read_raw::<i32>().unwrap(),
            (200..210).collect::<Vec<_>>(),
            "{how}"
        );
        assert_eq!(
            vxu.read_slice::<i32>(&[2], &[4]).unwrap(),
            [202, 203, 204, 205]
        );
        assert_eq!(
            file.dataset("vx2rows").unwrap().read_raw::<i32>().unwrap(),
            (300..309).collect::<Vec<_>>(),
            "{how}"
        );
        assert_eq!(
            file.dataset("vx2part").unwrap().read_raw::<i32>().unwrap(),
            [706, 707],
            "{how}"
        );
        for (name, why) in [
            ("vxe", "read past the logical end of the external file list"),
            (
                "vx2full",
                "read past the logical end of the external file list",
            ),
            ("vx2cols", "dimension 1: start 0 + count 4 exceeds extent 3"),
        ] {
            let err = file.dataset(name).unwrap().read_raw::<i32>().unwrap_err();
            assert!(err.to_string().contains(why), "{how} {name}: {err}");
        }
        file.close().unwrap();
    }
}

/// A version 1 B-tree keys chunks by their coordinates: one past a bounded
/// maximum is simply not there, and chunks past a stored extent patched
/// smaller are read as stored.
#[test]
fn a_version_1_b_tree_answers_past_the_extent_by_coordinates() {
    let dir = Dir::new("v1");
    let tail = [1, 2, 3, 7, 7, 7, 7, 7, 7, 7];
    for how in ["read-only", "read-write"] {
        let file = match how {
            "read-only" => H5File::open(dir.path(1)).unwrap(),
            _ => H5File::open_rw(dir.path(1)).unwrap(),
        };
        assert_eq!(file.dataset("s").unwrap().shape().unwrap(), [3], "{how}");
        let v = file.dataset("v").unwrap();
        assert_eq!(
            v.read_raw::<i32>().unwrap(),
            (1..=8).collect::<Vec<_>>(),
            "{how}"
        );
        assert_eq!(v.read_slice::<i32>(&[5], &[2]).unwrap(), [6, 7], "{how}");
        for name in ["vfix", "vmax"] {
            let ds = file.dataset(name).unwrap();
            assert_eq!(ds.read_raw::<i32>().unwrap(), tail, "{how} {name}");
        }
        file.close().unwrap();
    }
}

/// The same read of a source a write session shrank, over a mapping it made.
#[test]
fn a_source_shrunk_in_session_reads_past_its_extent() {
    let dir = Dir::new("session");
    let path = dir.0.join("session.h5");
    let file = H5File::create(&path).unwrap();
    let s = file
        .new_dataset::<i32>()
        .shape([4u64])
        .chunk(&[2])
        .max_shape(&[None])
        .fill_value(7i32)
        .create("s")
        .unwrap();
    s.write_raw(&[1, 2, 3, 4]).unwrap();
    s.set_extent(&[2]).unwrap();
    let first_four = || Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0],
            stride: vec![1],
            count: vec![1],
            block: vec![4],
        }),
    };
    let v = file
        .new_dataset::<i32>()
        .shape([4u64])
        .fill_value(-1i32)
        .virtual_mapping(first_four(), ".", "s", [4u64], first_four())
        .create("v")
        .unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), [1, 2, 7, 7]);
    assert_eq!(v.read_slice::<i32>(&[2], &[2]).unwrap(), [7, 7]);
    drop(v);
    file.close().unwrap();
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("v").unwrap().read_raw::<i32>().unwrap(),
        [1, 2, 7, 7]
    );
}
