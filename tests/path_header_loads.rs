//! A group a write session reaches only by looking a name up through it,
//! to a dataset, a committed type or an object the reopen kept by its
//! bytes, or opens by name, is written back where loading it for writing
//! changed it, as libhdf5 loads each group `H5G__traverse_real` passes and the
//! object `H5Oopen` names (H5Gtraverse.c:572, H5Ocache.c:1541-1549 at
//! eeba6ab8). Each fixture comes with the file libhdf5 1.14.6 and 2.0 leave
//! byte for byte; from `fixtures/gen_path_header_loads.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

type Blocks = &'static [(usize, usize)];

const V1: [(&str, Blocks); 10] = [
    ("g", &[(800, 40), (1832, 280)]),
    ("g/d", &[(2112, 272)]),
    ("g2", &[(4760, 40), (5464, 280)]),
    ("g2/e", &[(5744, 272)]),
    ("g3", &[(6344, 40), (7048, 280)]),
    ("g3/t", &[(7328, 48)]),
    ("g4", &[(7704, 40), (8408, 280)]),
    ("g4/tm", &[(8688, 272)]),
    ("untouched", &[(9288, 40), (9992, 280)]),
    ("untouched/u", &[(10272, 272)]),
];

const V2: [(&str, Blocks); 10] = [
    ("g", &[(179, 285)]),
    ("g/d", &[(464, 287)]),
    ("g2", &[(751, 285)]),
    ("g2/e", &[(1036, 287)]),
    ("g3", &[(1323, 285)]),
    ("g3/t", &[(1608, 51)]),
    ("g4", &[(1659, 285)]),
    ("g4/tm", &[(4096, 295)]),
    ("untouched", &[(4391, 285)]),
    ("untouched/u", &[(4676, 287)]),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

#[test]
fn a_group_a_lookup_passes_or_an_open_names_is_written_back_as_libhdf5_writes_it() {
    for (stem, table) in [("path_header_loads_v1", V1), ("path_header_loads_v2", V2)] {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_path_header_loads_{stem}_{}.h5",
            std::process::id()
        ));
        std::fs::copy(fixture(stem), &path).unwrap();
        let f = H5File::open_rw(&path).unwrap();
        assert_eq!(
            f.dataset("g/d").unwrap().read_raw::<i32>().unwrap(),
            [0, 1, 2, 3]
        );
        f.root_group().group("g2").unwrap();
        f.named_datatype("g3/t").unwrap();
        // libhdf5 opens a time type, which this crate does not read; the
        // open still loads what libhdf5's loads.
        assert!(f.dataset("g4/tm").is_err());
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
