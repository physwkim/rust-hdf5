//! A hyperslab given as a list of blocks selects their union: libhdf5 ORs
//! each block into its span tree, counting only the elements not selected
//! yet (`H5S__fill_in_new_space`, H5Shyper.c:9546 at eeba6ab8), so blocks
//! that overlap count their overlap once. A virtual mapping's element-count
//! check (`H5D_virtual_check_mapping_pre`, H5Dvirtual.c:245), a read through
//! a stored mapping (`fixtures/gen_block_list_union.py`) and the boxes of a
//! region all see the union; libhdf5 1.14.6 and 2.0 answer each case alike.

use rust_hdf5::{H5File, Hyperslab, HyperslabBlock, RegularHyperslab, Selection};

const FIXTURE: &str = "tests/fixtures/block_list_union.h5";
const SOURCE: &str = "tests/fixtures/block_list_union_src.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_block_list_union_{tag}_{}.h5",
        std::process::id()
    )))
}

fn blocks(list: &[(&[u64], &[u64])]) -> Selection {
    Selection::Hyperslab {
        rank: list[0].0.len(),
        form: Hyperslab::Blocks(
            list.iter()
                .map(|(start, end)| HyperslabBlock {
                    start: start.to_vec(),
                    end: end.to_vec(),
                })
                .collect(),
        ),
    }
}

/// Blocks [0..3] and [2..5]: 8 elements listed, 6 selected.
fn overlap() -> Selection {
    blocks(&[(&[0], &[3]), (&[2], &[5])])
}

/// Blocks (0,0)-(1,1) and (1,1)-(2,2) of a (4, 4) extent.
fn lshape() -> Selection {
    blocks(&[(&[0, 0], &[1, 1]), (&[1, 1], &[2, 2])])
}

fn first(n: u64) -> Selection {
    Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0],
            stride: vec![1],
            count: vec![1],
            block: vec![n],
        }),
    }
}

/// What a libhdf5 makes of each case: reading the fixture's stored mapping,
/// a mapping of `overlap` onto 6 and onto 8 source elements, reading the
/// crate's virtual dataset, and the blocks of, and the elements read
/// through, each of the crate's regions.
const LIBHDF5: &str = r#"
import sys, h5py, numpy as np
fixture, vds, regions = sys.argv[1:4]
with h5py.File(fixture, "r") as f:
    print("fixture", f["v"][()].tolist())
for n in [6, 8]:
    v = h5py.h5s.create_simple((8,))
    v.select_hyperslab((0,), (4,))
    v.select_hyperslab((2,), (4,), op=h5py.h5s.SELECT_OR)
    s = h5py.h5s.create_simple((10,))
    s.select_hyperslab((0,), (n,))
    try:
        h5py.h5p.create(h5py.h5p.DATASET_CREATE).set_virtual(v, b"src.h5", b"/s", s)
        print("map", n, "set")
    except Exception as e:
        print("map", n, "refused", e)
with h5py.File(vds, "r") as f:
    print("vds", f["v"][()].tolist())
with h5py.File(regions, "r") as f:
    for i, (ref, target) in enumerate(zip(f["r"][()], ["t", "t2"])):
        t = f[target]
        space = h5py.h5r.get_region(ref, t.id)
        out = np.zeros(space.get_select_npoints(), "<i4")
        t.id.read(h5py.h5s.create_simple(out.shape), space, out)
        print("region", i, space.get_select_hyper_blocklist().tolist(), out.tolist())
"#;

#[test]
fn a_block_list_selects_the_union_of_its_blocks() {
    let expected_read: Vec<i32> = vec![10, 11, 12, 13, 14, 15, 0, 0];

    // A stored mapping whose blocks overlap reads its union.
    let fixture = H5File::open(FIXTURE).unwrap();
    let v: Vec<i32> = fixture.dataset("v").unwrap().read_raw().unwrap();
    assert_eq!(v, expected_read, "fixture");
    drop(fixture);

    // A mapping counts the union: 6 source elements are taken, 8 refused.
    let source = std::fs::canonicalize(SOURCE).unwrap();
    let source = source.to_str().unwrap();
    let vds = scratch("vds");
    let file = H5File::create(&vds.0).unwrap();
    file.new_dataset::<i32>()
        .shape([8])
        .virtual_mapping(overlap(), source, "/s", [10u64], first(6))
        .create("v")
        .unwrap_or_else(|e| panic!("mapping onto 6 elements: {e}"));
    let refused = file
        .new_dataset::<i32>()
        .shape([8])
        .virtual_mapping(overlap(), source, "/s", [10u64], first(8))
        .create("v8");
    match refused {
        Err(e) => assert!(
            e.to_string()
                .contains("virtual and source space selections have different numbers of elements"),
            "{e}"
        ),
        Ok(_) => panic!("mapping onto 8 elements was taken"),
    }
    file.close().unwrap();
    let back = H5File::open(&vds.0).unwrap();
    let v: Vec<i32> = back.dataset("v").unwrap().read_raw().unwrap();
    assert_eq!(v, expected_read, "crate's virtual dataset");
    drop(back);

    // A region's boxes are the blocks of its union, each element once.
    let regions = scratch("regions");
    let file = H5File::create(&regions.0).unwrap();
    file.new_dataset::<i32>()
        .shape([8])
        .create("t")
        .unwrap()
        .write_raw(&(0..8).collect::<Vec<i32>>())
        .unwrap();
    file.new_dataset::<i32>()
        .shape([4, 4])
        .create("t2")
        .unwrap()
        .write_raw(&(0..16).collect::<Vec<i32>>())
        .unwrap();
    file.new_dataset::<u64>()
        .region_references()
        .shape([2])
        .create("r")
        .unwrap()
        .write_region_references(&[("/t", overlap()), ("/t2", lshape())])
        .unwrap();
    file.close().unwrap();
    let back = H5File::open(&regions.0).unwrap();
    let refs = back.dataset("r").unwrap().read_references().unwrap();
    let mut ours = Vec::new();
    for (i, (r, dims)) in refs.iter().zip([&[8u64][..], &[4, 4]]).enumerate() {
        let boxes = r.selection().unwrap().to_boxes(dims).unwrap();
        let blocklist: Vec<[Vec<u64>; 2]> = boxes
            .iter()
            .map(|(start, count)| {
                let end = start.iter().zip(count).map(|(s, c)| s + c - 1).collect();
                [start.clone(), end]
            })
            .collect();
        let mut values = Vec::new();
        for (start, count) in &boxes {
            if dims.len() == 1 {
                values.extend(start[0]..start[0] + count[0]);
            } else {
                for row in start[0]..start[0] + count[0] {
                    values.extend((start[1]..start[1] + count[1]).map(|c| row * 4 + c));
                }
            }
        }
        values.sort_unstable();
        ours.push(format!("region {i} {blocklist:?} {values:?}"));
    }
    assert_eq!(
        ours,
        [
            "region 0 [[[0], [5]]] [0, 1, 2, 3, 4, 5]",
            "region 1 [[[0, 0], [0, 1]], [[1, 0], [1, 2]], [[2, 1], [2, 2]]] [0, 1, 4, 5, 6, 9, 10]",
        ]
    );
    drop(back);

    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args([
                "-I",
                "-c",
                LIBHDF5,
                FIXTURE,
                vds.0.to_str().unwrap(),
                regions.0.to_str().unwrap(),
            ])
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let seen: Vec<String> = String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        let mut expected = vec![
            format!("fixture {expected_read:?}"),
            "map 6 set".to_owned(),
            "map 8 refused Invalid mapping selections (virtual and source space selections \
             have different numbers of elements)"
                .to_owned(),
            format!("vds {expected_read:?}"),
        ];
        expected.extend(ours.iter().cloned());
        assert_eq!(seen, expected, "{py}");
    }
}
