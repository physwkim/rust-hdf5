//! A dataset created under `H5Pset_chunk_opts(H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS)`
//! stores each partial edge chunk raw under a recorded mask of 0, and which
//! chunks are partial follows the current extent: `H5D__chunk_lock` reads and
//! writes them unfiltered, a grow refilters the chunks it completes
//! (`H5D__chunk_update_old_edge_chunks`) and a shrink stores the chunks it
//! cuts raw (`H5D__chunk_prune_fill`). Fixture from
//! `fixtures/gen_dont_filter_partial_chunks.py`; every file the crate writes
//! is read back by libhdf5 1.14.6 and 2.0.

#![cfg(feature = "deflate")]

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/dont_filter_partial.h5";
const INDEXED: [&str; 3] = ["fa", "ea", "bt2"];
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

/// The fixture's `arange(70)` as 10x7, seen through extent `dims`: 0, the
/// fill value, past the rows and columns it was written with.
fn grid(dims: [usize; 2]) -> Vec<i32> {
    (0..dims[0])
        .flat_map(|r| {
            (0..dims[1]).map(move |c| {
                if r < 10 && c < 7 {
                    (r * 7 + c) as i32
                } else {
                    0
                }
            })
        })
        .collect()
}

fn strings(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("s{i}")).collect()
}

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_dont_filter_partial_{label}_{}.h5",
            std::process::id()
        ));
        std::fs::copy(FIXTURE, &path).unwrap();
        Self(path)
    }

    fn read(&self, name: &str) -> Vec<i32> {
        H5File::open(&self.0)
            .unwrap()
            .dataset(name)
            .unwrap()
            .read_raw::<i32>()
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// libhdf5 reads each named dataset as `(dims, data)` (strings for `vlen`),
/// and finds every stored chunk raw exactly when it is a partial edge chunk
/// of the current extent, under mask 0.
const CHECK: &str = r#"
import json, sys
import h5py, numpy as np
path, expect = sys.argv[1], json.loads(sys.argv[2])
with h5py.File(path, "r") as f:
    for name, (dims, want) in expect.items():
        d = f[name]
        got = d[...]
        assert list(d.shape) == dims, (name, d.shape)
        if d.dtype.kind == "O":
            assert [s.decode() for s in got] == want, (name, got)
        else:
            assert got.ravel().tolist() == want, (name, got)
        for i in range(d.id.get_num_chunks()):
            c = d.id.get_chunk_info(i)
            mask, raw = d.id.read_direct_chunk(c.chunk_offset)
            assert mask == 0, (name, c)
            edge = any(o + k > n for o, k, n in zip(c.chunk_offset, d.chunks, d.shape))
            if d.dtype.kind == "O":
                assert (len(raw) == 64) == edge, (name, c)
                continue
            part = got[tuple(slice(o, o + k) for o, k in zip(c.chunk_offset, d.chunks))]
            tile = np.zeros(d.chunks, d.dtype)
            tile[tuple(slice(0, s) for s in part.shape)] = part
            assert (raw == tile.tobytes()) == edge, (name, c, edge)
"#;

fn libhdf5_reads(path: &std::path::Path, expect: &[(&str, Vec<usize>, String)]) {
    let json = expect
        .iter()
        .map(|(name, dims, data)| format!("\"{name}\": [{dims:?}, {data}]"))
        .collect::<Vec<_>>()
        .join(", ");
    let found: Vec<_> = PYTHONS
        .iter()
        .filter(|p| std::path::Path::new(p).exists())
        .collect();
    if found.is_empty() {
        eprintln!("skipping the libhdf5 read-back: no pinned python present");
    }
    for py in found {
        let out = std::process::Command::new(py)
            .args(["-I", "-c", CHECK])
            .arg(path)
            .arg(format!("{{{json}}}"))
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn ints(dims: [usize; 2], data: &[i32]) -> (Vec<usize>, String) {
    (dims.to_vec(), format!("{data:?}"))
}

#[test]
fn partial_edge_chunks_are_read_without_the_filters() {
    let file = H5File::open(FIXTURE).unwrap();
    let all = grid([10, 7]);
    for name in INDEXED {
        let ds = file.dataset(name).unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), all, "{name}");
        assert_eq!(
            ds.read_slice::<i32>(&[8, 0], &[2, 7]).unwrap(),
            all[56..],
            "{name}"
        );
        let column: Vec<i32> = (0..10).map(|r| r * 7 + 6).collect();
        assert_eq!(
            ds.read_slice::<i32>(&[0, 6], &[10, 1]).unwrap(),
            column,
            "{name}"
        );
        // Rows 1, 5, 9 and columns 0, 2, 4, 6: interior and edge chunks both.
        let strided: Vec<i32> = [1, 5, 9]
            .iter()
            .flat_map(|r| [0, 2, 4, 6].map(|c| r * 7 + c))
            .collect();
        assert_eq!(
            ds.read_hyperslab::<i32>(&[1, 0], &[4, 2], &[3, 4], &[1, 1])
                .unwrap(),
            strided,
            "{name}"
        );
        // `H5Dread_chunk` hands back an edge chunk as stored: raw, mask 0.
        let tile: Vec<u8> = [62i32, 0, 0, 69, 0, 0, 0, 0, 0, 0, 0, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(ds.read_chunk_raw_at(&[2, 2]).unwrap(), (tile, 0), "{name}");
    }
    assert_eq!(
        file.dataset("single").unwrap().read_raw::<i32>().unwrap(),
        [0, 1, 2, 7, 8, 9, 14, 15, 16, 21, 22, 23]
    );
    assert_eq!(
        file.dataset("vlen").unwrap().read_vlen_strings().unwrap(),
        strings(10)
    );
}

#[test]
fn a_write_stores_edge_chunks_raw_and_interior_chunks_filtered() {
    let copy = Scratch::new("write");
    let file = H5File::open_rw(&copy.0).unwrap();
    for name in INDEXED {
        let ds = file.dataset_writer(name).unwrap();
        ds.write_slice(&[9, 5], &[1, 2], &[-1i32, -2]).unwrap();
        ds.write_slice(&[1, 1], &[2, 2], &[-3i32, -4, -5, -6])
            .unwrap();
        let whole: Vec<i32> = (100..112).collect();
        ds.write_slice(&[4, 3], &[4, 3], &whole).unwrap();
    }
    file.close().unwrap();

    let mut want = grid([10, 7]);
    for (at, v) in [(68, -1), (69, -2), (8, -3), (9, -4), (15, -5), (16, -6)] {
        want[at] = v;
    }
    for (i, v) in (100..112).enumerate() {
        want[(4 + i / 3) * 7 + 3 + i % 3] = v;
    }
    let mut expect = Vec::new();
    for name in INDEXED {
        assert_eq!(copy.read(name), want, "{name}");
        let (dims, data) = ints([10, 7], &want);
        expect.push((name, dims, data));
    }
    libhdf5_reads(&copy.0, &expect);
}

#[test]
fn a_whole_dataset_write_stores_edge_chunks_raw() {
    let copy = Scratch::new("whole");
    let file = H5File::open_rw(&copy.0).unwrap();
    let want: Vec<i32> = (1000..1070).collect();
    for name in INDEXED {
        file.dataset_writer(name).unwrap().write_raw(&want).unwrap();
    }
    file.close().unwrap();

    let mut expect = Vec::new();
    for name in INDEXED {
        assert_eq!(copy.read(name), want, "{name}");
        let (dims, data) = ints([10, 7], &want);
        expect.push((name, dims, data));
    }
    libhdf5_reads(&copy.0, &expect);
}

#[test]
fn growing_filters_the_chunks_it_completes() {
    let copy = Scratch::new("grow");
    let file = H5File::open_rw(&copy.0).unwrap();
    let grown = [("fa", [12, 9]), ("ea", [12, 7]), ("bt2", [12, 9])];
    for (name, dims) in grown {
        file.dataset_writer(name)
            .unwrap()
            .set_extent(&dims)
            .unwrap();
    }
    file.close().unwrap();

    let mut expect = Vec::new();
    for (name, dims) in grown {
        assert_eq!(copy.read(name), grid(dims), "{name}");
        let (dims, data) = ints(dims, &grid(dims));
        expect.push((name, dims, data));
    }
    libhdf5_reads(&copy.0, &expect);
}

#[test]
fn appending_filters_the_chunks_it_completes() {
    let copy = Scratch::new("append");
    let file = H5File::open_rw(&copy.0).unwrap();
    let rows: Vec<i32> = (1..=14).map(|v| -v).collect();
    file.dataset_writer("ea").unwrap().append(&rows).unwrap();
    file.close().unwrap();

    let mut want = grid([10, 7]);
    want.extend(&rows);
    assert_eq!(copy.read("ea"), want);
    let (dims, data) = ints([12, 7], &want);
    libhdf5_reads(&copy.0, &[("ea", dims, data)]);
}

#[test]
fn shrinking_stores_the_chunks_it_cuts_raw() {
    let copy = Scratch::new("shrink");
    let file = H5File::open_rw(&copy.0).unwrap();
    let shrunk = [
        ("fa", [6, 5]),
        ("ea", [6, 7]),
        ("bt2", [6, 5]),
        ("single", [3, 2]),
    ];
    for (name, dims) in shrunk {
        file.dataset_writer(name)
            .unwrap()
            .set_extent(&dims)
            .unwrap();
    }
    file.dataset_writer("vlen")
        .unwrap()
        .set_extent(&[3])
        .unwrap();
    file.close().unwrap();

    let mut expect = Vec::new();
    for (name, dims) in shrunk {
        assert_eq!(copy.read(name), grid(dims), "{name}");
        let (dims, data) = ints(dims, &grid(dims));
        expect.push((name, dims, data));
    }
    let back = H5File::open(&copy.0).unwrap();
    assert_eq!(
        back.dataset("vlen").unwrap().read_vlen_strings().unwrap(),
        strings(3)
    );
    expect.push(("vlen", vec![3], format!("{:?}", strings(3))));
    libhdf5_reads(&copy.0, &expect);
}
