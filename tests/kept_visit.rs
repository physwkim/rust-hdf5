//! A write session's file listing takes in what a group the reopen keeps by
//! its bytes holds, and fails where `H5Ovisit` fails inside it, as a
//! read-only open's does, while what the kept group holds still reads.
//! Fixtures from `fixtures/gen_kept_visit.py`.

use rust_hdf5::{H5File, Hdf5Error};

const FIXTURE: &str = "tests/fixtures/kept_visit.h5";
const LISTING: &str = "tests/fixtures/kept_listing.h5";

fn work_copy(fixture: &str, tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_kept_visit_{tag}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture, &path).unwrap();
    path
}

#[test]
fn a_write_session_lists_what_a_kept_group_holds() {
    let ro = H5File::open(LISTING).unwrap();
    assert_eq!(ro.dataset_names().unwrap(), ["K/d", "K/sub/y", "x"]);
    assert_eq!(ro.named_datatype_names().unwrap(), ["K/t"]);
    let path = work_copy(LISTING, "listing");
    let rw = H5File::open_rw(&path).unwrap();
    assert_eq!(rw.dataset_names().unwrap(), ro.dataset_names().unwrap());
    assert_eq!(
        rw.named_datatype_names().unwrap(),
        ro.named_datatype_names().unwrap()
    );
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}

fn assert_visit_fails(file: &H5File) {
    for listing in [file.dataset_names(), file.named_datatype_names()] {
        match listing {
            Err(Hdf5Error::Unsupported(why)) => {
                assert!(why.starts_with("links of '/K/w'"), "{why}")
            }
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(
        file.dataset("K/w/n07").unwrap().read_raw::<i64>().unwrap(),
        [0]
    );
    assert!(matches!(
        file.dataset("K/w/n08"),
        Err(Hdf5Error::NotFound(_))
    ));
}

#[test]
fn a_file_listing_fails_inside_a_kept_group_in_a_write_session_too() {
    assert_visit_fails(&H5File::open(FIXTURE).unwrap());
    let path = work_copy(FIXTURE, "visit");
    let rw = H5File::open_rw(&path).unwrap();
    assert!(rw.root_group().group("K").is_ok());
    assert_visit_fails(&rw);
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}
