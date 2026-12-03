//! A virtual dataset whose stored extent is smaller than its mappings'
//! bounded dimensions reach does not open: `H5D__virtual_init` checks it
//! (H5Dvirtual.c:2722-2726 at eeba6ab8), leaving each mapping's unlimited
//! dimension out of the minimum (:363-374). Only the open is refused: a
//! link to it is deleted (`H5L__delete_cb`, H5Lint.c:1175-1199) or made
//! without opening it. libhdf5 1.14.6 and 2.0.0 both refuse "bounded",
//! "cols" and "grp/held" read-only and read-write, open "rows", and in a
//! read-write session hard-link "alias" to "cols" and delete "bounded" and
//! "grp". "outer" maps all of "bounded": 1.14.6 reads that source as
//! missing (H5Dvirtual.c:900-910 at hdf5_1.14.6), 2.0.0 fails the read; the
//! crate reads as 1.14.6. Fixture from
//! `fixtures/gen_virtual_min_dims_open.py`.

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/virtual_min_dims_open.h5";
const PINNED_PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/h5py316/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn refuses(file: &H5File, names: &[&str], how: &str) {
    for name in names {
        let err = match file.dataset(name) {
            Ok(ds) => panic!("{how} {name} opened at {:?}", ds.shape()),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("virtual dataset dimensions not large enough"),
            "{how} {name}: {err}"
        );
        assert!(!err.contains("cannot read"), "{how} {name}: {err}");
    }
}

fn reads_rows(file: &H5File, how: &str) {
    let outer = file.dataset("outer").unwrap();
    assert_eq!(outer.read_raw::<i32>().unwrap(), [-1; 13], "{how}");
    let rows = file.dataset("rows").unwrap();
    assert_eq!(rows.shape().unwrap(), [7, 11], "{how}");
    let want: Vec<i32> = (0..7)
        .flat_map(|r| (0..11).map(move |c| 100 * r + c))
        .collect();
    assert_eq!(rows.read_raw::<i32>().unwrap(), want, "{how}");
}

/// A name-based read opens the dataset as `H5Dopen` would; libhdf5 1.14.6
/// and 2.0.0 refuse "bounded" and "cols" in a SWMR-read open of the file.
#[test]
fn a_swmr_read_by_name_refuses_it_too() {
    let mut r = rust_hdf5::swmr::SwmrFileReader::open(FIXTURE).unwrap();
    for name in ["bounded", "cols", "grp/held"] {
        let errs = [
            r.dataset_shape(name).map(drop),
            r.read_dataset::<i32>(name).map(drop),
            r.read_dataset::<u8>(name).map(drop),
            r.read_slice::<i32>(name, &[0], &[1]).map(drop),
            r.read_slice::<u8>(name, &[0], &[1]).map(drop),
            r.dataset_filters(name).map(drop),
            r.dataset_element_size(name).map(drop),
            r.read_chunk_raw(name, &[0]).map(drop),
        ];
        for err in errs {
            let err = err.expect_err(name).to_string();
            assert!(
                err.contains("virtual dataset dimensions not large enough"),
                "{name}: {err}"
            );
        }
    }
    assert_eq!(r.read_dataset::<i32>("outer").unwrap(), [-1; 13]);
    assert_eq!(r.dataset_shape("rows").unwrap(), [7, 11]);
}

/// A write by name opens the dataset first, as `H5Dopen` does: the SWMR
/// writer's index lookup and a vlen append refuse it, and leave the file as
/// it was.
#[test]
fn a_write_by_name_refuses_it_too() {
    let copy = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_virtual_min_dims_write_{}.h5",
        std::process::id()
    )));
    let refused = |err: rust_hdf5::Hdf5Error, what: &str| {
        let err = err.to_string();
        assert!(
            err.contains("virtual dataset dimensions not large enough"),
            "{what}: {err}"
        );
    };
    std::fs::copy(FIXTURE, &copy.0).unwrap();
    let w = rust_hdf5::swmr::SwmrFileWriter::open_append(&copy.0).unwrap();
    for name in ["bounded", "cols", "grp/held"] {
        refused(w.dataset_index(name).unwrap_err(), name);
    }
    assert!(w.dataset_index("rows").unwrap().is_some());
    w.close().unwrap();

    std::fs::copy(FIXTURE, &copy.0).unwrap();
    let file = H5File::open_rw(&copy.0).unwrap();
    for name in ["bounded", "cols", "grp/held"] {
        refused(file.append_vlen_strings(name, &["x"]).unwrap_err(), name);
    }
    let grp = file.root_group().group("grp").unwrap();
    refused(grp.append_vlen_strings("held", &["x"]).unwrap_err(), "held");
    drop(grp);
    file.close().unwrap();
    let file = H5File::open(&copy.0).unwrap();
    reads_rows(&file, "after the refused writes");
}

#[test]
fn a_virtual_extent_short_of_a_bounded_mapping_does_not_open() {
    let file = H5File::open(FIXTURE).unwrap();
    refuses(&file, &["bounded", "cols", "grp/held"], "read-only");
    reads_rows(&file, "read-only");
    drop(file);

    let copy = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_virtual_min_dims_open_{}.h5",
        std::process::id()
    )));
    std::fs::copy(FIXTURE, &copy.0).unwrap();
    let file = H5File::open_rw(&copy.0).unwrap();
    refuses(&file, &["bounded", "cols", "grp/held"], "read-write");
    reads_rows(&file, "read-write");
    file.root_group().link("alias", "cols").unwrap();
    file.delete_dataset("bounded").unwrap();
    file.delete_group("grp").unwrap();
    refuses(&file, &["alias"], "read-write");
    file.close().unwrap();

    let file = H5File::open(&copy.0).unwrap();
    let mut names = file.root_group().link_names().unwrap();
    names.sort();
    assert_eq!(names, ["alias", "cols", "outer", "rows", "src", "src2"]);
    refuses(&file, &["alias", "cols"], "after read-write");
    reads_rows(&file, "after read-write");
    drop(file);

    let py = std::env::var("RUST_HDF5_TEST_PYTHON").ok().or_else(|| {
        PINNED_PYTHONS
            .iter()
            .find(|p| std::path::Path::new(p).exists())
            .map(|p| p.to_string())
    });
    let Some(py) = py else {
        eprintln!("skipping the libhdf5 read-back: no pinned python present");
        return;
    };
    let script = format!(
        "import h5py\n\
         with h5py.File(r'{}', 'r') as f:\n\
         \x20   assert sorted(f) == ['alias', 'cols', 'outer', 'rows', 'src', 'src2'], sorted(f)\n\
         \x20   for n in ('alias', 'cols'):\n\
         \x20       try:\n\
         \x20           f[n]\n\
         \x20           raise SystemExit(n + ' opened')\n\
         \x20       except KeyError as e:\n\
         \x20           assert 'not large enough' in str(e), e\n\
         \x20   assert f['rows'].shape == (7, 11)\n\
         \x20   assert f['rows'][6, 10] == 610\n",
        copy.0.display()
    );
    let status = std::process::Command::new(&py)
        .arg("-I")
        .arg("-c")
        .arg(&script)
        .status()
        .expect("failed to spawn python");
    assert!(
        status.success(),
        "libhdf5 read-back of the closed copy failed"
    );
}
