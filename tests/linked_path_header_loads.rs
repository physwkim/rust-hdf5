//! A group a lookup passes through before a soft link or a hard link to a
//! group takes it elsewhere is written back where loading it for writing
//! changed it, and a group above the name this writer keeps for that link's
//! target is not, as libhdf5 loads only each group `H5G__traverse_real` looks
//! a name up in (H5Gtraverse.c:572, H5Ocache.c:1541-1549 at eeba6ab8). Each fixture comes with the file
//! libhdf5 1.14.6 and 2.0 leave byte for byte; from
//! `fixtures/gen_linked_path_header_loads.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

type Blocks = &'static [(usize, usize)];

const V1: [(&str, Blocks); 9] = [
    ("a", &[(800, 40), (1832, 280)]),
    ("g", &[(2112, 40), (2816, 280)]),
    ("g/d", &[(7360, 272)]),
    ("b", &[(3096, 40), (3800, 280)]),
    ("p", &[(4080, 40), (4784, 280)]),
    ("p/q", &[(5064, 40), (6096, 280)]),
    ("p/q/e", &[(10008, 272)]),
    ("untouched", &[(6376, 40), (7080, 280)]),
    ("untouched/u", &[(10608, 272)]),
];

const V2: [(&str, Blocks); 9] = [
    ("a", &[(179, 285)]),
    ("g", &[(464, 285)]),
    ("g/d", &[(1889, 268)]),
    ("b", &[(749, 285)]),
    ("p", &[(1034, 285)]),
    ("p/q", &[(1319, 285)]),
    ("p/q/e", &[(4205, 287)]),
    ("untouched", &[(1604, 285)]),
    ("untouched/u", &[(4492, 287)]),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

#[test]
fn a_group_a_lookup_passes_before_a_link_is_written_back_as_libhdf5_writes_it() {
    for (stem, table) in [
        ("linked_path_header_loads_v1", V1),
        ("linked_path_header_loads_v2", V2),
    ] {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_linked_path_header_loads_{stem}_{}.h5",
            std::process::id()
        ));
        std::fs::copy(fixture(stem), &path).unwrap();
        let f = H5File::open_rw(&path).unwrap();
        for name in ["a/s/d", "p/q/e"] {
            assert_eq!(
                f.dataset(name).unwrap().read_raw::<i32>().unwrap(),
                [0, 1, 2, 3]
            );
        }
        f.close().unwrap();
        let ours = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let libhdf5 = std::fs::read(fixture(&format!("{stem}_libhdf5"))).unwrap();
        for (name, blocks) in table {
            for &(at, len) in blocks {
                let block = at..at + len;
                assert_eq!(ours[block.clone()], libhdf5[block], "{stem} {name} @{at}");
            }
        }
    }
}
