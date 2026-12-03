//! Objects carrying the pre-1.6 `H5O_MTIME` message. The fixtures are
//! upstream's `test/testfiles/{tmtimeo,fill_old}.h5`.

use rust_hdf5::H5File;

const MSG_MOD_TIME_OLD: u16 = 0x0E;
const MSG_MOD_TIME: u16 = 0x12;

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn work_copy(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_legacy_mtime_{}_{name}",
        std::process::id()
    ));
    std::fs::copy(fixture(name), &path).unwrap();
    path
}

fn time_messages(f: &H5File, path: &str) -> Vec<u16> {
    f.object_message_flags(path)
        .unwrap()
        .into_iter()
        .map(|(t, _)| t)
        .filter(|t| matches!(*t, MSG_MOD_TIME_OLD | MSG_MOD_TIME))
        .collect()
}

#[test]
fn an_old_modification_time_is_a_recorded_time() {
    let f = H5File::open(fixture("tmtimeo.h5")).unwrap();
    assert!(f.object_records_times("Dataset1").unwrap());
}

/// `H5O_touch_oh` updates the message a version-1 header has in the form it
/// has, so a rewrite neither drops it nor turns it into `H5O_MTIME_NEW`.
#[test]
fn a_rewrite_keeps_the_old_message_form() {
    let path = work_copy("tmtimeo.h5");
    {
        let f = H5File::open_rw(&path).unwrap();
        let d = f.dataset("Dataset1").unwrap();
        d.write_raw(&[7i32]).unwrap();
        d.new_attr::<u64>()
            .shape(())
            .create("n")
            .unwrap()
            .write_numeric(&3u64)
            .unwrap();
        f.close().unwrap();
    }
    let f = H5File::open(&path).unwrap();
    let d = f.dataset("Dataset1").unwrap();
    assert_eq!(d.read_raw::<i32>().unwrap(), [7]);
    assert_eq!(d.attr("n").unwrap().read_numeric::<u64>().unwrap(), 3);
    assert_eq!(time_messages(&f, "Dataset1"), [MSG_MOD_TIME_OLD]);
    assert!(f.object_records_times("Dataset1").unwrap());
    drop(f);
    std::fs::remove_file(&path).ok();

    let path = work_copy("fill_old.h5");
    {
        let f = H5File::open_rw(&path).unwrap();
        f.dataset("dset2")
            .unwrap()
            .write_slice(&[1, 2], &[1, 3], &[5i32; 3])
            .unwrap();
        f.close().unwrap();
    }
    let f = H5File::open(&path).unwrap();
    let mut expect = vec![4444i32; 64];
    expect[10..13].fill(5);
    assert_eq!(
        f.dataset("dset2").unwrap().read_raw::<i32>().unwrap(),
        expect
    );
    assert_eq!(
        f.dataset("dset1").unwrap().read_raw::<i32>().unwrap(),
        vec![0; 64]
    );
    assert_eq!(time_messages(&f, "dset2"), [MSG_MOD_TIME_OLD]);
    drop(f);
    std::fs::remove_file(&path).ok();
}
