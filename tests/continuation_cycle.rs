//! A continuation message naming a chunk the header already loaded. One
//! naming chunk 0 asks the metadata cache for a chunk where it holds the
//! header itself, which it refuses (H5Centry.c:3021 at hdf5_1.14.6); one
//! naming a continuation chunk gets that chunk back, loaded once, in 1.14.6,
//! whose check on it is an assert (H5Oint.c:1032).

use std::path::Path;

use rust_hdf5::H5File;

fn read(stem: &str, rw: bool) -> Result<(Vec<i32>, Vec<String>), String> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("tests/fixtures/continuation_cycle_{stem}.h5"));
    let session = |f: &H5File| -> rust_hdf5::Result<_> {
        let d = f.dataset("d")?;
        Ok((d.read_raw::<i32>()?, d.attr_names()?))
    };
    let got = if rw {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_continuation_cycle_{stem}_{}.h5",
            std::process::id()
        ));
        std::fs::copy(&fixture, &path).unwrap();
        let got = H5File::open_rw(&path).and_then(|f| {
            let got = session(&f);
            f.close()?;
            got
        });
        std::fs::remove_file(&path).unwrap();
        got
    } else {
        H5File::open(&fixture).and_then(|f| session(&f))
    };
    got.map_err(|e| e.to_string())
}

#[test]
fn a_continuation_back_to_a_loaded_chunk_loads_it_once_and_one_to_chunk_0_fails() {
    let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    for rw in [false, true] {
        for (stem, want) in [
            ("v1_dup", Some(names(&["big0"]))),
            ("v1_back", Some(names(&["big0", "big1", "big2"]))),
            ("v1_chunk0", None),
            ("v2_dup", Some(names(&["big0", "big1", "big2"]))),
            ("v2_back", Some(names(&["big0", "big1", "big2"]))),
            ("v2_chunk0", None),
        ] {
            match (read(stem, rw), want) {
                (Ok((data, attrs)), Some(want)) => {
                    assert_eq!(data, [0, 1, 2, 3], "{stem} rw={rw}");
                    assert_eq!(attrs, want, "{stem} rw={rw}");
                }
                (Err(e), None) => {
                    assert!(
                        e.contains("incorrect cache entry type"),
                        "{stem} rw={rw}: {e}"
                    )
                }
                (got, want) => panic!("{stem} rw={rw}: want {want:?}, got {got:?}"),
            }
        }
    }
}
