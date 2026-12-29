//! A disk that is really full: a tmpfs of 1 MiB, in a mount namespace of its
//! own, or the folder `RUST_HDF5_SMALL_DISK` names, where a user may have no
//! such namespace. `src/io/full_disk.rs` refuses each write in turn, on a
//! model of a disk.
#![cfg(target_os = "linux")]

pub mod common;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::H5File;

const DIR: &str = "RUST_HDF5_SMALL_DISK";
const PAGE: u64 = 4096;

/// Runs `check` with a folder on a small disk: the one there is, else one
/// that a second run of the test named `test` has.
fn on_small_disk(test: &str, check: impl FnOnce(&Path)) {
    static DISK: Mutex<()> = Mutex::new(());
    if let Some(dir) = std::env::var_os(DIR) {
        let _one = DISK.lock().unwrap_or_else(|e| e.into_inner());
        return check(Path::new(&dir));
    }
    let namespace = || {
        let mut unshare = Command::new("unshare");
        unshare.args(["--map-root-user", "--mount"]);
        unshare
    };
    let allowed = namespace().arg("true").output();
    if !allowed.is_ok_and(|out| out.status.success()) {
        eprintln!("skipping {test}: no mount namespace, and {DIR} is not set");
        return;
    }
    let dir = scratch(test);
    let out = common::run_with_limit(
        namespace()
            .args(["sh", "-c"])
            .arg("mount -t tmpfs -o size=1m none \"$0\" && exec \"$1\" --exact \"$2\"")
            .arg(&dir)
            .arg(std::env::current_exe().unwrap())
            .arg(test)
            .env(DIR, &dir),
    );
    std::fs::remove_dir(&dir).unwrap();
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A new folder for `test`, on a disk with room.
fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rust_hdf5_{test}_{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    dir
}

/// Takes the disk of `dir` up to `pages` pages.
fn fill(dir: &Path, pages: u64) -> PathBuf {
    let path = dir.join("filler");
    let mut filler = std::fs::File::create(&path).unwrap();
    let mut len = 0;
    while filler.write_all(&[1; PAGE as usize]).is_ok() {
        len += PAGE;
    }
    assert!(len >= pages * PAGE, "the disk has {len} bytes left");
    filler.set_len(len - pages * PAGE).unwrap();
    path
}

fn noise(len: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    let step = || {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (x >> 24) as u8
    };
    std::iter::repeat_with(step).take(len).collect()
}

fn read(path: &Path, dataset: &str) -> Vec<u8> {
    let file = H5File::open(path).unwrap();
    file.dataset(dataset).unwrap().read_raw::<u8>().unwrap()
}

/// What `script` prints for the files in `dir` under each installed libhdf5.
fn libhdf5(dir: &Path, script: &str) -> Vec<String> {
    let run = |py: &PathBuf| common::run_python(py, |c| c.args(["-c", script]).arg(dir));
    common::pythons("the libhdf5 check")
        .iter()
        .map(run)
        .collect()
}

/// Frames refused by a full disk take no room in the file, and the close
/// writes the others.
#[test]
fn refused_frames_take_no_room() {
    on_small_disk("refused_frames_take_no_room", |disk| {
        const FRAME: usize = 100_000;
        let path = disk.join("frames.h5");
        let mut w = SwmrFileWriter::create(&path).unwrap();
        let i = w
            .create_streaming_dataset::<u8>("frames", &[FRAME as u64])
            .unwrap();
        let mut frames = Vec::new();
        for n in 0..60 {
            let frame = noise(FRAME, n);
            if w.append_frame(i, &frame).is_ok() {
                frames.extend(frame);
            }
        }
        assert_eq!(frames.len(), 10 * FRAME);
        w.try_close().unwrap();
        assert!(w.append_frame(i, &frames[..FRAME]).is_err());
        let len = std::fs::metadata(&path).unwrap().len();
        assert!(len < 1 << 20, "the file is {len} bytes long");
        assert!(read(&path, "frames") == frames);
        std::fs::remove_file(path).unwrap();
    });
}

/// Whatever room a close finds, the file is readable after it with what it
/// had before the session, and has the whole session when a close after it
/// finds room.
#[test]
fn a_file_a_full_disk_did_not_let_close_is_readable() {
    let test = "a_file_a_full_disk_did_not_let_close_is_readable";
    on_small_disk(test, |disk| {
        let kept = scratch("closed");
        let (made, path) = (kept.join("made"), disk.join("f.h5"));
        let old = noise(40_000, 1);
        let new = noise(30_000, 2);
        let file = H5File::create(&made).unwrap();
        for name in ["old", "other"] {
            file.new_dataset::<u8>()
                .shape([old.len() as u64])
                .chunk(&[1000])
                .create(name)
                .unwrap()
                .write_raw(&old)
                .unwrap();
        }
        for i in 0..40 {
            let group = file.create_group(&format!("group {i}")).unwrap();
            group.set_attr_string("note", "made").unwrap();
            group.set_attr_numeric("number", &1).unwrap();
        }
        file.close().unwrap();

        let session = |pages| {
            std::fs::copy(&made, &path).unwrap();
            let file = H5File::open_rw(&path).unwrap();
            file.delete_dataset("other").unwrap();
            file.new_dataset::<u8>()
                .shape([new.len() as u64])
                .chunk(&[1000])
                .create("new")
                .unwrap()
                .write_raw(&new)
                .unwrap();
            for i in 0..80 {
                let name = format!("group {i}");
                let group = match i {
                    0..40 => file.root_group().group(&name),
                    _ => file.create_group(&name),
                };
                group.unwrap().set_attr_numeric("number", &2).unwrap();
            }
            (file, fill(disk, pages))
        };
        let mut refused = 0;
        for pages in 0.. {
            let (file, filler) = session(pages);
            let closed = file.try_close();
            std::fs::remove_file(&filler).unwrap();
            if closed.is_err() {
                file.try_close().unwrap();
            }
            assert!(read(&path, "old") == old, "{pages} pages");
            assert!(read(&path, "new") == new, "{pages} pages");
            if closed.is_ok() {
                break;
            }
            refused += 1;

            let (file, filler) = session(pages);
            file.close().unwrap_err();
            assert!(read(&path, "old") == old, "{pages} pages");
            std::fs::copy(&path, kept.join(format!("{pages}.h5"))).unwrap();
            std::fs::remove_file(filler).unwrap();
        }
        assert!(refused > 1);
        let script = "import h5py, pathlib, sys\n\
            made = h5py.File(pathlib.Path(sys.argv[1]) / 'made')['old'][...]\n\
            for path in sorted(pathlib.Path(sys.argv[1]).glob('*.h5')):\n\
            \x20   with h5py.File(path) as f:\n\
            \x20       assert (f['old'][...] == made).all(), path\n\
            \x20       for i in range(40):\n\
            \x20           attrs = f[f'group {i}'].attrs\n\
            \x20           assert attrs['note'] == 'made', path\n\
            \x20           assert attrs['number'] in (1, 2), path\n\
            \x20       print(path.name)\n";
        for read in libhdf5(&kept, script) {
            assert_eq!(read.lines().count(), refused);
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir_all(kept).unwrap();
    });
}
