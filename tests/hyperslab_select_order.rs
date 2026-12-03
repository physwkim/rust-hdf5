//! A regular hyperslab is checked one dimension at a time, as
//! `H5S_select_hyperslab` checks it (H5Shyper.c:10035-10077 at eeba6ab8):
//! overlapping blocks are refused, a zero count or block makes the selection
//! none whatever the later dimensions hold, and a second unlimited dimension,
//! or one unlimited in both count and block, is refused. A caller's stride of
//! 0 is refused first, as `H5Sselect_hyperslab` does. The rules hold for a
//! caller's selection — a region reference, a virtual dataset mapping, a
//! strided read — and for one a file stores
//! (`fixtures/gen_hyperslab_select_order.py`), and libhdf5 1.14.6 and 2.0
//! answer each case alike.

use rust_hdf5::{H5File, Hyperslab, RegularHyperslab, Selection};

const FIXTURE: &str = "tests/fixtures/hyperslab_select_order.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const U: u64 = u64::MAX;

type Case = (&'static str, [[u64; 2]; 4], Option<&'static str>);

/// `(name, [start, stride, count, block], refusal)` over an (8, 8) extent;
/// no refusal means the selection is none.
const CALLER: [Case; 8] = [
    (
        "stride0",
        [[0, 0], [0, 1], [1, 1], [1, 1]],
        Some("invalid stride==0 value"),
    ),
    (
        "zero_stride0",
        [[0, 0], [1, 0], [0, 1], [1, 1]],
        Some("invalid stride==0 value"),
    ),
    (
        "two_unlim",
        [[0, 0], [2, 2], [U, U], [1, 1]],
        Some("cannot have more than one unlimited dimension"),
    ),
    (
        "unlim_overlap",
        [[0, 0], [2, 1], [U, 1], [U, 1]],
        Some("hyperslab blocks overlap"),
    ),
    (
        "both_unlim",
        [[0, 0], [U, 1], [U, 1], [U, 1]],
        Some("count and block cannot both be unlimited"),
    ),
    ("zero_overlap", [[0, 0], [1, 1], [0, 2], [1, 2]], None),
    (
        "overlap_zero",
        [[0, 0], [1, 1], [2, 0], [2, 1]],
        Some("hyperslab blocks overlap"),
    ),
    ("zero_unlim", [[0, 0], [1, 2], [0, U], [1, 1]], None),
];

/// What a libhdf5 makes of each of `CALLER`: the selection's refusal, or,
/// for one it takes, its type, what a read through it gives, whether a
/// region reference is made of it, and whether a mapping of it onto a source
/// selecting none is set.
const LIBHDF5_CALLER: &str = r#"
import sys, json, h5py, numpy as np
U = h5py.h5s.UNLIMITED
cases = json.loads(sys.argv[1])
f = h5py.File(sys.argv[2], "w")
d = f.create_dataset("t", data=np.arange(64, dtype="<i4").reshape(8, 8))
for name, (st, sd, c, b) in cases:
    s = d.id.get_space()
    to = lambda v: tuple(U if x == -1 else x for x in v)
    try:
        s.select_hyperslab(to(st), to(c), stride=to(sd), block=to(b))
    except Exception as e:
        print(name, "refused", e)
        continue
    out = np.zeros(s.get_select_npoints(), "<i4")
    d.id.read(h5py.h5s.create_simple(out.shape), s, out)
    h5py.h5r.create(d.id, b".", h5py.h5r.DATASET_REGION, s)
    src = h5py.h5s.create_simple((8, 8))
    src.select_none()
    h5py.h5p.create(h5py.h5p.DATASET_CREATE).set_virtual(s, b"src.h5", b"/s", src)
    print(name, "type", s.get_select_type(), out.tolist())
"#;

/// `(dataset, refusal)` of the fixture; no refusal means the stored
/// selection reads as `[0, 4, 32, 36]` for "plain" and as none otherwise.
const STORED: [(&str, Option<&str>); 5] = [
    ("plain", None),
    ("zero_overlap", None),
    ("overlap_zero", Some("hyperslab blocks overlap")),
    (
        "two_unlim",
        Some("cannot have more than one unlimited dimension"),
    ),
    ("zero_unlim", None),
];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_hyperslab_select_order_{tag}_{}.h5",
        std::process::id()
    )))
}

fn regular([start, stride, count, block]: [[u64; 2]; 4]) -> RegularHyperslab {
    RegularHyperslab {
        start: start.to_vec(),
        stride: stride.to_vec(),
        count: count.to_vec(),
        block: block.to_vec(),
    }
}

fn selection(h: &RegularHyperslab) -> Selection {
    Selection::Hyperslab {
        rank: 2,
        form: Hyperslab::Regular(h.clone()),
    }
}

fn python(py: &str, script: &str, args: &[&str]) -> Vec<String> {
    let out = std::process::Command::new(py)
        .args(["-I", "-c", script])
        .args(args)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

fn refused<T: std::fmt::Debug>(r: rust_hdf5::Result<T>, what: &str, says: &str) {
    match r {
        Err(e) => assert!(e.to_string().contains(says), "{what}: {e}"),
        Ok(v) => panic!("{what}: took it, {v:?}"),
    }
}

#[test]
fn a_callers_hyperslab_is_checked_dimension_by_dimension() {
    let ours = scratch("caller");
    let file = H5File::create(&ours.0).unwrap();
    let t = file.new_dataset::<i32>().shape([8, 8]).create("t").unwrap();
    t.write_raw(&(0..64).collect::<Vec<i32>>()).unwrap();
    for (i, (name, fields, refusal)) in CALLER.iter().enumerate() {
        let h = regular(*fields);
        let refs = file
            .new_dataset::<u64>()
            .region_references()
            .shape([1])
            .create(&format!("r{i}"))
            .unwrap();
        let region = refs.write_region_references(&[("/t", selection(&h))]);
        let vds = file
            .new_dataset::<i32>()
            .shape([8, 8])
            .virtual_mapping(selection(&h), "src.h5", "/s", [8u64, 8], Selection::None)
            .create(&format!("v{i}"))
            .map(|_| ());
        let read = t.read_hyperslab::<i32>(&h.start, &h.stride, &h.count, &h.block);
        match refusal {
            Some(says) => {
                refused(region, &format!("{name} region"), says);
                refused(vds, &format!("{name} mapping"), says);
                refused(read, &format!("{name} read"), says);
            }
            None => {
                region.unwrap_or_else(|e| panic!("{name} region: {e}"));
                vds.unwrap_or_else(|e| panic!("{name} mapping: {e}"));
                assert_eq!(read.unwrap(), Vec::<i32>::new(), "{name} read");
            }
        }
    }
    file.close().unwrap();

    let cases: Vec<String> = CALLER
        .iter()
        .map(|(name, fields, _)| {
            let f = fields.map(|v| v.map(|x| if x == U { -1 } else { x as i64 }));
            format!("[\"{name}\", {f:?}]")
        })
        .collect();
    let cases = format!("[{}]", cases.join(", "));
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let theirs = scratch("caller_libhdf5");
        let seen = python(py, LIBHDF5_CALLER, &[&cases, theirs.0.to_str().unwrap()]);
        assert_eq!(seen.len(), CALLER.len(), "{py}: {seen:?}");
        for ((name, _, refusal), line) in CALLER.iter().zip(&seen) {
            match refusal {
                Some(says) => assert!(
                    line.starts_with(&format!("{name} refused")) && line.contains(says),
                    "{py}: {line}"
                ),
                None => assert_eq!(line, &format!("{name} type 0 []"), "{py}"),
            }
        }
    }
}

/// What a libhdf5 makes of dereferencing and reading through each stored
/// region of the fixture.
const LIBHDF5_STORED: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
from region_refs import dereference
for name in sys.argv[2:]:
    ((stage, seen),) = dereference(sys.argv[1], "t", name)
    print(name, stage, seen)
"#;

#[test]
fn a_stored_hyperslab_is_checked_dimension_by_dimension() {
    let file = H5File::open(FIXTURE).unwrap();
    let t: Vec<i32> = file.dataset("t").unwrap().read_raw().unwrap();
    for (name, refusal) in STORED {
        let refs = file.dataset(name).unwrap().read_references();
        match refusal {
            Some(says) => refused(refs, name, says),
            None => {
                let refs = refs.unwrap_or_else(|e| panic!("{name}: {e}"));
                let boxes = refs[0].selection().unwrap().to_boxes(&[8, 8]).unwrap();
                let mut seen = Vec::new();
                for (start, count) in boxes {
                    for r in start[0]..start[0] + count[0] {
                        for c in start[1]..start[1] + count[1] {
                            seen.push(t[usize::try_from(r * 8 + c).unwrap()]);
                        }
                    }
                }
                let expected: &[i32] = if name == "plain" {
                    &[0, 4, 32, 36]
                } else {
                    &[]
                };
                assert_eq!(seen, expected, "{name}");
            }
        }
    }

    let names: Vec<&str> = STORED.iter().map(|(name, _)| *name).collect();
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let mut args = vec![FIXTURE];
        args.extend(&names);
        let seen = python(py, LIBHDF5_STORED, &args);
        for ((name, refusal), line) in STORED.iter().zip(&seen) {
            match refusal {
                Some(says) => assert!(
                    line.starts_with(&format!("{name} get_region")) && line.contains(says),
                    "{py}: {line}"
                ),
                None => {
                    let expected = if *name == "plain" {
                        "[0, 4, 32, 36]"
                    } else {
                        "[]"
                    };
                    assert_eq!(line, &format!("{name} read {expected}"), "{py}");
                }
            }
        }
    }
}
