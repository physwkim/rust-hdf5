//! `dont_filter_partial_chunks` is `H5Pset_chunk_opts(dcpl,
//! H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS)`: the layout carries flag 0x01 at
//! version 4 or above whatever the low bound, so a v1.10 index is chosen even
//! at earliest (H5Pdcpl.c:2639-2647, H5Dchunk.c:910, :938); an unfiltered
//! single chunk keeps no flag (H5Dsingle.c:135), and a layout that is not
//! chunked is refused (H5Pdcpl.c:2635). Each layout message is byte-compared
//! with a libhdf5 twin from `fixtures/gen_chunk_opts_twins.py` but for the
//! index address, which this crate allocates at create and libhdf5 at the
//! first write; the written datasets are read back by libhdf5 1.14.6 and 2.0.

#![cfg(feature = "deflate")]

use rust_hdf5::{H5File, LibverBound};

const LAYOUTS: &str = "tests/fixtures/layout_messages.py";
const H5PY_1_14: &str = "/home/stevek/micromamba/envs/tomo/bin/python";
const H5PY_2_0: &str = "/home/stevek/micromamba/envs/h5py316/bin/python";

/// Each low bound, the twin libhdf5 made at it, and whether libhdf5 1.14.6
/// reads it (2.0's latest row stores a filtered layout at version 5).
const BOUNDS: [(LibverBound, &str, bool); 4] = [
    (LibverBound::Earliest, "chunk_opts_twin_earliest.h5", true),
    (LibverBound::V110, "chunk_opts_twin_v110.h5", true),
    (LibverBound::V114, "chunk_opts_twin_latest_1_14.h5", true),
    (LibverBound::V200, "chunk_opts_twin_latest_2_0.h5", false),
];

/// Name, shape, max shape, deflate, early allocation.
type Spec = (&'static str, [u64; 2], [Option<u64>; 2], bool, bool);
const DATASETS: [Spec; 8] = [
    ("ea", [10, 7], [None, Some(7)], true, false),
    ("ea_n", [10, 7], [None, Some(7)], false, false),
    ("bt2", [10, 7], [None, None], true, false),
    ("fa", [10, 7], [Some(10), Some(7)], true, false),
    ("fa_n", [10, 7], [Some(10), Some(7)], false, false),
    ("single", [4, 3], [Some(4), Some(3)], true, false),
    ("single_n", [4, 3], [Some(4), Some(3)], false, false),
    ("implicit", [10, 7], [Some(10), Some(7)], false, true),
];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "rust_hdf5_chunk_opts_{label}_{}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn values(shape: [u64; 2]) -> Vec<i32> {
    (0..(shape[0] * shape[1]) as i32).collect()
}

fn create(path: &std::path::Path, bound: LibverBound, write: bool) {
    let file = H5File::options().libver(bound).create(path).unwrap();
    for (name, shape, max, deflate, early) in DATASETS {
        let mut b = file
            .new_dataset::<i32>()
            .shape(shape)
            .chunk(&[4, 3])
            .max_shape(&max)
            .dont_filter_partial_chunks();
        if deflate {
            b = b.deflate(6);
        }
        if early {
            b = b.early_allocation();
        }
        let ds = b.create(name).unwrap();
        if write {
            ds.write_raw(&values(shape)).unwrap();
        }
    }
    file.close().unwrap();
}

fn python(py: &str, args: &[&str]) -> String {
    let out = std::process::Command::new(py)
        .arg("-I")
        .args(args)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn present(py: &str) -> bool {
    let here = std::path::Path::new(py).exists();
    if !here {
        eprintln!("skipping {py}: not present");
    }
    here
}

/// Each dataset's layout message as hex, its index address zeroed.
fn layouts(py: &str, path: &str) -> Vec<(String, String)> {
    let mut args = vec![LAYOUTS, path];
    args.extend(DATASETS.map(|d| d.0));
    let json = python(py, &args);
    DATASETS
        .iter()
        .map(|(name, ..)| {
            let key = format!("\"{name}\": \"");
            let at = json.find(&key).unwrap() + key.len();
            let hex = &json[at..at + json[at..].find('"').unwrap()];
            let mut body: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect();
            // Version, class, flags, rank, dimension width, dimensions, then
            // the index type and its parameters before the address.
            let index = 5 + body[3] as usize * body[4] as usize;
            let params = match body[index] {
                1 if body[2] & 0x02 != 0 => 12,
                3 => 1,
                4 => 5,
                5 => 6,
                _ => 0,
            };
            body[index + 1 + params..index + 9 + params].fill(0);
            (name.to_string(), format!("{body:02x?}"))
        })
        .collect()
}

#[test]
fn each_layout_matches_its_libhdf5_twin() {
    let Some(py) = [H5PY_2_0, H5PY_1_14].into_iter().find(|p| present(p)) else {
        return;
    };
    for (bound, twin, _) in BOUNDS {
        let ours = Scratch::new(&format!("layout_{bound:?}"));
        create(&ours.0, bound, false);
        assert_eq!(
            layouts(py, ours.0.to_str().unwrap()),
            layouts(py, &format!("tests/fixtures/{twin}")),
            "{bound:?}"
        );
    }
}

/// libhdf5 reads each dataset and finds each stored chunk of a filtered one
/// raw exactly when it is a partial edge chunk, under mask 0.
const CHECK: &str = r#"
import json, sys
import h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    for name, (filtered,) in json.loads(sys.argv[2]).items():
        d = f[name]
        got = d[...]
        assert got.ravel().tolist() == list(range(got.size)), name
        for i in range(d.id.get_num_chunks()):
            c = d.id.get_chunk_info(i)
            mask, raw = d.id.read_direct_chunk(c.chunk_offset)
            assert mask == 0, (name, c)
            edge = any(o + k > n for o, k, n in zip(c.chunk_offset, d.chunks, d.shape))
            part = got[tuple(slice(o, o + k) for o, k in zip(c.chunk_offset, d.chunks))]
            tile = np.zeros(d.chunks, d.dtype)
            tile[tuple(slice(0, s) for s in part.shape)] = part
            assert (raw == tile.tobytes()) == (edge or not filtered), (name, c, edge)
"#;

#[test]
fn libhdf5_reads_what_the_builder_wrote() {
    let expect = DATASETS
        .map(|(name, _, _, deflate, _)| format!("\"{name}\": [{}]", deflate as u8))
        .join(", ");
    for (bound, _, old_reads) in BOUNDS {
        let ours = Scratch::new(&format!("read_{bound:?}"));
        create(&ours.0, bound, true);
        let readers = [(H5PY_1_14, old_reads), (H5PY_2_0, true)];
        for (py, reads) in readers {
            if reads && present(py) {
                python(
                    py,
                    &[
                        "-c",
                        CHECK,
                        ours.0.to_str().unwrap(),
                        &format!("{{{expect}}}"),
                    ],
                );
            }
        }
    }
}

/// libhdf5 takes chunk options only on a chunked creation property list, and
/// a chunked one cannot create a scalar dataset, filtered or not.
const NO_SCALAR_CHUNK_OPTS: &str = r#"
import ctypes, sys, h5py
lib = ctypes.CDLL(next(line.split()[-1] for line in open("/proc/self/maps")
                       if "libhdf5" in line and "libhdf5_hl" not in line))
lib.H5Pset_chunk_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
dcpl.set_deflate(6)
assert lib.H5Pset_chunk_opts(dcpl.id, 2) < 0
dcpl.set_chunk((1,))
assert lib.H5Pset_chunk_opts(dcpl.id, 2) >= 0
with h5py.File(sys.argv[1], "w") as f:
    try:
        h5py.h5d.create(f.id, b"s", h5py.h5t.STD_I32LE, h5py.h5s.create(h5py.h5s.SCALAR), dcpl=dcpl)
    except Exception as e:
        assert "dimensionality of chunks" in str(e), e
    else:
        raise SystemExit("a scalar took a chunked layout")
"#;

#[test]
fn a_layout_that_is_not_chunked_is_refused() {
    let ours = Scratch::new("refused");
    for py in [H5PY_1_14, H5PY_2_0] {
        if present(py) {
            python(py, &["-c", NO_SCALAR_CHUNK_OPTS, ours.0.to_str().unwrap()]);
        }
    }
    let file = H5File::create(&ours.0).unwrap();
    let contiguous = file
        .new_dataset::<i32>()
        .shape([4])
        .dont_filter_partial_chunks()
        .create("contiguous");
    let compact = file
        .new_dataset::<i32>()
        .shape([4])
        .compact()
        .dont_filter_partial_chunks()
        .create("compact");
    let scalar = file
        .new_dataset::<i32>()
        .scalar()
        .deflate(6)
        .dont_filter_partial_chunks()
        .create("scalar");
    for refused in [contiguous.err(), compact.err(), scalar.err()] {
        let err = refused.expect("a layout that is not chunked took chunk options");
        assert!(err.to_string().contains("chunked layout"), "{err}");
    }
    assert!(file.dataset_names().unwrap().is_empty());
}
