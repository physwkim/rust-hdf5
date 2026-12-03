//! Cross-process file-locking integration tests.
//!
//! These tests open the same HDF5 file twice from the same process to verify
//! that the OS-level advisory lock actually blocks conflicting opens. On Unix
//! `flock(2)` and `fcntl(F_OFD_SETLK)` (which is what Rust's std uses
//! internally on Linux/macOS) treat each open file description independently,
//! so two opens within the same process can still conflict — exactly what we
//! want to verify here.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::{FileLocking, H5File};

/// Force `FileLocking::Enabled` regardless of the shell's
/// `HDF5_USE_FILE_LOCKING` setting. Each integration test below uses
/// `enabled().{create,open,open_rw}` instead of the bare `H5File::create`
/// helpers so that the test outcome doesn't depend on the operator's env.
fn enabled() -> rust_hdf5::H5FileOptions {
    H5File::options().locking(FileLocking::Enabled)
}

/// Per-test unique temp path. Avoids collisions when cargo runs tests in
/// parallel.
fn unique_tmp(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_lock_{}_{}_{}",
        label,
        std::process::id(),
        n
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{label}.h5"))
}

#[test]
fn second_writer_open_is_blocked() {
    let path = unique_tmp("two_writers");
    let _file1 = enabled().create(&path).unwrap();

    let err = enabled().open_rw(&path);
    assert!(
        err.is_err(),
        "expected second writer open to fail with lock conflict"
    );
}

#[test]
fn reader_blocks_writer() {
    let path = unique_tmp("reader_blocks_writer");
    enabled().create(&path).unwrap().close().unwrap();
    let _reader = enabled().open(&path).unwrap();
    let err = enabled().open_rw(&path);
    assert!(
        err.is_err(),
        "expected writer open to be blocked by reader's shared lock"
    );
}

#[test]
fn writer_blocks_reader() {
    let path = unique_tmp("writer_blocks_reader");
    let _writer = enabled().create(&path).unwrap();
    let err = enabled().open(&path);
    assert!(
        err.is_err(),
        "expected reader open to be blocked by writer's exclusive lock"
    );
}

#[test]
fn multiple_readers_coexist() {
    let path = unique_tmp("multi_readers");
    enabled().create(&path).unwrap().close().unwrap();
    let _r1 = enabled().open(&path).unwrap();
    let _r2 = enabled().open(&path).unwrap();
    let _r3 = enabled().open(&path).unwrap();
}

#[test]
fn disabled_locking_bypasses_conflict() {
    let path = unique_tmp("disabled");
    // Materialize a valid file first (close so the superblock is written).
    enabled().create(&path).unwrap().close().unwrap();

    let _w1 = H5File::options().no_locking().open_rw(&path).unwrap();
    // With locking disabled the second writer should succeed.
    let w2 = H5File::options().no_locking().open_rw(&path);
    assert!(
        w2.is_ok(),
        "expected disabled-locking second open to succeed: {:?}",
        w2.err()
    );
}

// Unix-only: this test relies on advisory-lock semantics. On Windows
// `LockFileEx` is mandatory, so a second opener cannot read the file
// while the first holder has an exclusive lock — even when the second
// opener uses BestEffort and skips its own lock acquisition. The
// HDF5 C library has the same limitation on Windows.
#[cfg(unix)]
#[test]
fn best_effort_does_not_error_on_conflict() {
    let path = unique_tmp("best_effort");
    enabled().create(&path).unwrap().close().unwrap();

    // First holder takes a real exclusive lock.
    let _w1 = enabled().open_rw(&path).unwrap();
    // Best-effort opener should not error even though the lock is contended.
    let w2 = H5File::options().best_effort_locking().open_rw(&path);
    assert!(
        w2.is_ok(),
        "expected best-effort open to succeed despite conflict: {:?}",
        w2.err()
    );
}

#[test]
fn lock_releases_on_drop() {
    let path = unique_tmp("release_on_drop");
    // create()+close() leaves a valid file with no lingering lock.
    enabled().create(&path).unwrap().close().unwrap();
    {
        let _w1 = enabled().open_rw(&path).unwrap();
    } // _w1 dropped — lock released
      // Now another writer should be able to open without error.
    let w2 = enabled().open_rw(&path);
    assert!(
        w2.is_ok(),
        "expected reopen after drop to succeed: {:?}",
        w2.err()
    );
}

#[test]
fn create_with_lock_conflict_does_not_truncate_existing_file() {
    // Regression: H5File::create used to call OpenOptions::truncate(true)
    // before acquiring the lock, so a lock conflict on an existing file
    // would destroy its contents while still returning an error.
    let path = unique_tmp("preserve_on_conflict");

    // Stage 1: create a real file with a known dataset and close it.
    {
        let f = enabled().create(&path).unwrap();
        let ds = f.new_dataset::<u8>().shape([4]).create("data").unwrap();
        ds.write_raw(&[1u8, 2, 3, 4]).unwrap();
        f.close().unwrap();
    }
    let original_size = std::fs::metadata(&path).unwrap().len();
    assert!(original_size > 0, "fixture file should be non-empty");

    // Stage 2: hold the file open with an exclusive lock.
    let _holder = enabled().open_rw(&path).unwrap();

    // Stage 3: a second create() must error AND must not have truncated
    // the file on disk.
    let conflict = enabled().create(&path);
    assert!(conflict.is_err(), "second create should fail under lock");
    let size_after = std::fs::metadata(&path).unwrap().len();
    assert_eq!(
        size_after, original_size,
        "file must not be truncated when create() loses the lock race"
    );
}

#[test]
fn lock_releases_on_close() {
    let path = unique_tmp("release_on_close");
    let w1 = enabled().create(&path).unwrap();
    w1.close().unwrap();
    // After explicit close(), another writer must succeed.
    let w2 = enabled().open_rw(&path);
    assert!(
        w2.is_ok(),
        "expected reopen after close to succeed: {:?}",
        w2.err()
    );
}

#[test]
fn options_locking_overrides_env_enabled_blocks() {
    // Cross-platform: with Enabled policy, a second open_rw must error.
    // We don't mutate HDF5_USE_FILE_LOCKING here because cargo runs tests
    // in parallel and that would race with other tests. Instead we use
    // `options().locking(Enabled)` to be explicit.
    let path = unique_tmp("options_override_enabled");
    enabled().create(&path).unwrap().close().unwrap();

    let _w1 = enabled().open_rw(&path).unwrap();
    let conflict = enabled().open_rw(&path);
    assert!(conflict.is_err(), "Enabled policy should block second open");
}

// Unix-only: a second opener with `Disabled` cannot read the file on
// Windows while the first holder owns the exclusive `LockFileEx` range
// — Windows locks are mandatory, not advisory.
#[cfg(unix)]
#[test]
fn options_locking_disabled_bypasses_real_lock() {
    let path = unique_tmp("options_override_disabled");
    enabled().create(&path).unwrap().close().unwrap();

    let _w1 = enabled().open_rw(&path).unwrap();
    let bypass = H5File::options()
        .locking(FileLocking::Disabled)
        .open_rw(&path);
    assert!(bypass.is_ok(), "Disabled policy should bypass the lock");
}

#[test]
fn swmr_reader_attaches_after_start_swmr() {
    let path = unique_tmp("swmr_attach");

    // Writer holds an exclusive lock.
    let mut writer = SwmrFileWriter::create_with_locking(&path, FileLocking::Enabled).unwrap();
    let _ds = writer
        .create_streaming_dataset::<f32>("frames", &[4, 4])
        .unwrap();

    // Before start_swmr, the writer's exclusive lock blocks readers.
    let too_early = SwmrFileReader::open_with_locking(&path, FileLocking::Enabled);
    assert!(
        too_early.is_err(),
        "SWMR reader should be blocked before start_swmr"
    );

    // After start_swmr the writer releases its exclusive lock so a SWMR
    // reader (which takes a shared lock) can attach. The SWMR protocol
    // itself assumes a single writer — we don't enforce that via OS
    // locks here because Windows `LockFileEx` semantics make the
    // exclusive→shared downgrade unsafe for subsequent writes through
    // the same handle.
    writer.start_swmr().unwrap();
    let reader = SwmrFileReader::open_with_locking(&path, FileLocking::Enabled);
    assert!(
        reader.is_ok(),
        "SWMR reader should attach after start_swmr: {:?}",
        reader.err()
    );
    drop(reader);
    writer.close().unwrap();
}

#[test]
fn swmr_disabled_locking_allows_concurrent_writer() {
    let path = unique_tmp("swmr_no_lock");
    let mut writer = SwmrFileWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
    let _ds = writer
        .create_streaming_dataset::<f32>("frames", &[2, 2])
        .unwrap();
    writer.start_swmr().unwrap();

    // With locking disabled, a second SWMR reader still attaches (it would
    // even with locking enabled because of the shared-lock downgrade), and
    // a second writer with locking disabled is also allowed (no enforcement).
    let _r = SwmrFileReader::open_with_locking(&path, FileLocking::Disabled).unwrap();
    let other_writer = H5File::options().no_locking().open_rw(&path);
    assert!(
        other_writer.is_ok(),
        "disabled-locking second writer should succeed: {:?}",
        other_writer.err()
    );
}

/// A virtual dataset's source file is opened under the *virtual* file's
/// locking policy, not under one of its own. `H5D__virtual_open_source_dset`
/// hands `H5F_prefix_open_file` `source_fapl` (H5Dvirtual.c:877-882), which
/// `H5D__virtual_init` made as a copy of the virtual file's own file-access
/// property list (H5Dvirtual.c:2193-2194) — and `H5F_get_access_plist` copies
/// `use_file_locking` into it verbatim (H5Fint.c:389). Measured against
/// libhdf5 1.14.6 by watching `flock` on the source across a VDS read: locked
/// under the default, unlocked under `HDF5_USE_FILE_LOCKING=FALSE`.
///
/// The source is opened lazily, on the read that needs it — libhdf5 opens it
/// in `H5D__virtual_read_one`'s path, not at `H5Dopen`, and the same
/// measurement shows the source's descriptor appearing only after the read.
#[test]
fn a_virtual_source_takes_the_virtual_file_s_lock() {
    use rust_hdf5::Selection;
    let src = unique_tmp("vds_source");
    let vds = src.parent().unwrap().join("vds_holder.h5");
    enabled()
        .create(&src)
        .unwrap()
        .new_dataset::<i32>()
        .shape([2u64, 4])
        .create("data")
        .unwrap()
        .write_raw(&(0..8i32).collect::<Vec<_>>())
        .unwrap();
    {
        let file = enabled().create(&vds).unwrap();
        file.new_dataset::<i32>()
            .shape([2u64, 4])
            .fill_value(-9i32)
            .virtual_mapping(
                Selection::All,
                src.to_str().unwrap(),
                "data",
                [2u64, 4],
                Selection::All,
            )
            .create("v")
            .unwrap();
        file.close().unwrap();
    }

    let want: Vec<i32> = (0..8).collect();
    {
        let reader = enabled().open(&vds).unwrap();
        let ds = reader.dataset("v").unwrap();
        assert!(
            enabled().open_rw(&src).is_ok(),
            "the source is not opened until the read that needs it"
        );
        assert_eq!(ds.read_raw::<i32>().unwrap(), want);
        assert!(
            enabled().open_rw(&src).is_err(),
            "expected the source to be locked by the virtual file's reader"
        );
    }
    assert!(
        enabled().open_rw(&src).is_ok(),
        "expected the source lock to go with the handles that took it"
    );

    // The same read under a virtual file opened with locking off leaves the
    // source unlocked, because the source inherits that policy too.
    {
        let reader = H5File::options().no_locking().open(&vds).unwrap();
        let ds = reader.dataset("v").unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), want);
        assert!(
            enabled().open_rw(&src).is_ok(),
            "expected no lock on the source when the virtual file disabled locking"
        );
    }
    let _ = std::fs::remove_dir_all(src.parent().unwrap());
}

/// A virtual dataset's source file is held by the *dataset's* open, not by
/// the virtual file's.
///
/// `H5D__virtual_open_source_dset` leaves the source dataset open in the
/// virtual dataset's shared layout (H5Dvirtual.c:901-902); the source file
/// it was opened from is released back to the (by default absent) external
/// file cache immediately (:927, H5Fefc.c:420-426, `H5F_ACS_EFC_SIZE_DEF` 0
/// at H5Pfapl.c:191), so what keeps the file open is that source dataset —
/// and `H5D__virtual_reset_layout` closes it at the last `H5Dclose` of the
/// virtual dataset (H5Dvirtual.c:709-710, :955).
///
/// Measured against libhdf5 1.14.6 / h5py 3.15.1 by watching
/// `/proc/self/fd` across the same sequence: the source appears at the read,
/// is gone after `H5Dclose`, and reappears on the next read — while the
/// virtual file stays open throughout.
#[test]
fn a_virtual_source_is_unlocked_by_the_last_dataset_handle() {
    use rust_hdf5::Selection;
    let src = unique_tmp("vds_handle_source");
    let vds = src.parent().unwrap().join("vds_handle_holder.h5");
    enabled()
        .create(&src)
        .unwrap()
        .new_dataset::<i32>()
        .shape([2u64, 4])
        .create("data")
        .unwrap()
        .write_raw(&(0..8i32).collect::<Vec<_>>())
        .unwrap();
    {
        let file = enabled().create(&vds).unwrap();
        file.new_dataset::<i32>()
            .shape([2u64, 4])
            .fill_value(-9i32)
            .virtual_mapping(
                Selection::All,
                src.to_str().unwrap(),
                "data",
                [2u64, 4],
                Selection::All,
            )
            .create("v")
            .unwrap();
        file.close().unwrap();
    }

    let want: Vec<i32> = (0..8).collect();
    let reader = enabled().open(&vds).unwrap();
    let ds = reader.dataset("v").unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), want);
    assert!(
        enabled().open_rw(&src).is_err(),
        "expected the read to leave the source locked"
    );

    // The virtual file is still open; only the dataset handle goes.
    drop(ds);
    assert!(
        enabled().open_rw(&src).is_ok(),
        "expected the source to be released by the last handle on the virtual \
         dataset, not by the virtual file's close"
    );

    // A later open of the same virtual dataset takes the source again, the
    // way libhdf5 reopens it on the next read.
    let ds = reader.dataset("v").unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), want);
    assert!(
        enabled().open_rw(&src).is_err(),
        "expected a later read to take the source lock again"
    );
    drop(ds);
    drop(reader);
    let _ = std::fs::remove_dir_all(src.parent().unwrap());
}

/// In a write session the source is held the same way: from one read to
/// the next while a handle on the virtual dataset lives, and released with
/// the last one.
#[test]
fn a_virtual_source_read_in_a_write_session_is_held_by_its_handles() {
    use rust_hdf5::Selection;
    let src = unique_tmp("vds_session_source");
    let vds = src.parent().unwrap().join("vds_session_holder.h5");
    enabled()
        .create(&src)
        .unwrap()
        .new_dataset::<i32>()
        .shape([2u64, 4])
        .create("data")
        .unwrap()
        .write_raw(&(0..8i32).collect::<Vec<_>>())
        .unwrap();

    let want: Vec<i32> = (0..8).collect();
    let file = enabled().create(&vds).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .shape([2u64, 4])
        .fill_value(-9i32)
        .virtual_mapping(
            Selection::All,
            src.to_str().unwrap(),
            "data",
            [2u64, 4],
            Selection::All,
        )
        .create("v")
        .unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), want);
    assert!(
        enabled().open_rw(&src).is_err(),
        "expected the source to stay open between reads"
    );
    assert_eq!(ds.read_raw::<i32>().unwrap(), want);

    drop(ds);
    assert!(
        enabled().open_rw(&src).is_ok(),
        "expected the last handle to release the source"
    );

    let ds = file.dataset("v").unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), want);
    assert!(
        enabled().open_rw(&src).is_err(),
        "expected the next read to take the source again"
    );
    drop(ds);
    drop(file);
    let _ = std::fs::remove_dir_all(src.parent().unwrap());
}

/// Which virtual dataset closed decides which source is released: two
/// virtual datasets in one file, one source each. Measured against libhdf5
/// 1.14.6 — closing the first drops only its own source's descriptor.
#[test]
fn each_virtual_dataset_releases_only_its_own_source() {
    use rust_hdf5::Selection;
    let a = unique_tmp("vds_two_a");
    let dir = a.parent().unwrap().to_path_buf();
    let b = dir.join("vds_two_b.h5");
    let vds = dir.join("vds_two_holder.h5");
    for p in [&a, &b] {
        enabled()
            .create(p)
            .unwrap()
            .new_dataset::<i32>()
            .shape([4u64])
            .create("data")
            .unwrap()
            .write_raw(&[1i32, 2, 3, 4])
            .unwrap();
    }
    {
        let file = enabled().create(&vds).unwrap();
        for (name, src) in [("va", &a), ("vb", &b)] {
            file.new_dataset::<i32>()
                .shape([4u64])
                .fill_value(-1i32)
                .virtual_mapping(
                    Selection::All,
                    src.to_str().unwrap(),
                    "data",
                    [4u64],
                    Selection::All,
                )
                .create(name)
                .unwrap();
        }
        file.close().unwrap();
    }

    let reader = enabled().open(&vds).unwrap();
    let da = reader.dataset("va").unwrap();
    let db = reader.dataset("vb").unwrap();
    assert_eq!(da.read_raw::<i32>().unwrap(), vec![1, 2, 3, 4]);
    assert_eq!(db.read_raw::<i32>().unwrap(), vec![1, 2, 3, 4]);
    assert!(enabled().open_rw(&a).is_err(), "source a should be locked");
    assert!(enabled().open_rw(&b).is_err(), "source b should be locked");

    drop(da);
    assert!(
        enabled().open_rw(&a).is_ok(),
        "closing va should release its own source"
    );
    assert!(
        enabled().open_rw(&b).is_err(),
        "closing va must not release vb's source"
    );
    drop(db);
    assert!(
        enabled().open_rw(&b).is_ok(),
        "closing vb should release its source"
    );
    drop(reader);
    let _ = std::fs::remove_dir_all(&dir);
}

/// One source named by two virtual datasets stays open until *both* are
/// closed — libhdf5 shares the one `H5F_shared_t` between the two source
/// datasets (H5Fint.c:1906-1918), so its descriptor survives the first
/// `H5Dclose` and goes with the second. Measured against libhdf5 1.14.6.
#[test]
fn a_shared_virtual_source_waits_for_the_last_of_its_readers() {
    use rust_hdf5::Selection;
    let src = unique_tmp("vds_shared_src");
    let dir = src.parent().unwrap().to_path_buf();
    let vds = dir.join("vds_shared_holder.h5");
    enabled()
        .create(&src)
        .unwrap()
        .new_dataset::<i32>()
        .shape([4u64])
        .create("data")
        .unwrap()
        .write_raw(&[5i32, 6, 7, 8])
        .unwrap();
    {
        let file = enabled().create(&vds).unwrap();
        for name in ["va", "vb"] {
            file.new_dataset::<i32>()
                .shape([4u64])
                .fill_value(-1i32)
                .virtual_mapping(
                    Selection::All,
                    src.to_str().unwrap(),
                    "data",
                    [4u64],
                    Selection::All,
                )
                .create(name)
                .unwrap();
        }
        file.close().unwrap();
    }

    let reader = enabled().open(&vds).unwrap();
    let da = reader.dataset("va").unwrap();
    let db = reader.dataset("vb").unwrap();
    assert_eq!(da.read_raw::<i32>().unwrap(), vec![5, 6, 7, 8]);
    assert_eq!(db.read_raw::<i32>().unwrap(), vec![5, 6, 7, 8]);
    drop(da);
    assert!(
        enabled().open_rw(&src).is_err(),
        "the source is still named by vb's open"
    );
    drop(db);
    assert!(
        enabled().open_rw(&src).is_ok(),
        "the last of the two opens should release the shared source"
    );
    drop(reader);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A file holding the 4-element dataset `data`.
fn four_element_source(label: &str) -> PathBuf {
    let src = unique_tmp(label);
    enabled()
        .create(&src)
        .unwrap()
        .new_dataset::<i32>()
        .shape([4u64])
        .create("data")
        .unwrap()
        .write_raw(&[1i32, 2, 3, 4])
        .unwrap();
    src
}

fn add_virtual_of(file: &H5File, src: &std::path::Path) {
    file.new_dataset::<i32>()
        .shape([4u64])
        .fill_value(-1i32)
        .virtual_mapping(
            rust_hdf5::Selection::All,
            src.to_str().unwrap(),
            "data",
            [4u64],
            rust_hdf5::Selection::All,
        )
        .create("v")
        .unwrap();
}

/// The SWMR reader's `read_dataset` opens, reads and closes, as
/// `H5Dopen`/`H5Dread`/`H5Dclose` do, so the source goes with the read.
#[test]
fn a_virtual_read_with_no_handle_releases_its_source() {
    let src = four_element_source("vds_swmr_source");
    let vds = src.parent().unwrap().join("vds_swmr_holder.h5");
    let file = enabled().create(&vds).unwrap();
    add_virtual_of(&file, &src);
    file.close().unwrap();

    let mut reader = SwmrFileReader::open_with_locking(&vds, FileLocking::Enabled).unwrap();
    assert_eq!(reader.read_dataset::<i32>("v").unwrap(), vec![1, 2, 3, 4]);
    assert!(
        enabled().open_rw(&src).is_ok(),
        "expected the read to release the source it opened"
    );
    drop(reader);
    let _ = std::fs::remove_dir_all(src.parent().unwrap());
}

/// Whether another open holds a lock on `path`, asked once: `open_rw`
/// retries a conflict for about 100 ms, long enough for a lock released
/// late to read as released on time.
#[cfg(all(feature = "threadsafe", feature = "deflate"))]
fn locked(path: &std::path::Path) -> bool {
    std::fs::File::open(path).unwrap().try_lock().is_err()
}

/// The last handle's drop releases the source while another thread is in
/// the middle of a read of the same file.
#[cfg(all(feature = "threadsafe", feature = "deflate"))]
#[test]
fn a_virtual_source_is_released_while_another_thread_reads_the_file() {
    let src = four_element_source("vds_busy_source");
    let file = enabled()
        .create(src.parent().unwrap().join("vds_busy_holder.h5"))
        .unwrap();
    add_virtual_of(&file, &src);
    let busy = file
        .new_dataset::<i32>()
        .shape([1u64 << 20])
        .chunk(&[1 << 10])
        .deflate(9)
        .create("busy")
        .unwrap();
    busy.write_raw(
        &(0..1 << 20)
            .map(|i: i32| i.wrapping_mul(-1_640_531_535))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    busy.read_raw::<i32>().unwrap();
    let v = file.dataset("v").unwrap();
    assert_eq!(v.read_raw::<i32>().unwrap(), vec![1, 2, 3, 4]);

    let started = std::sync::Barrier::new(2);
    let checked = std::sync::atomic::AtomicBool::new(false);
    let outcome = std::thread::scope(|s| {
        s.spawn(|| {
            started.wait();
            while !checked.load(Ordering::Relaxed) {
                busy.read_raw::<i32>().unwrap();
            }
        });
        started.wait();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let held = locked(&src);
        drop(v);
        let released = !locked(&src);
        checked.store(true, Ordering::Relaxed);
        (held, released)
    });
    assert_eq!(
        outcome,
        (true, true),
        "expected the source held until the last handle, then released by it during the other read"
    );
    drop(busy);
    drop(file);
    let _ = std::fs::remove_dir_all(src.parent().unwrap());
}

/// Descriptors this process holds open on `path`'s file.
#[cfg(target_os = "linux")]
fn descriptors_on(path: &std::path::Path) -> usize {
    use std::os::unix::fs::MetadataExt;
    let want = std::fs::metadata(path).unwrap();
    std::fs::read_dir("/proc/self/fd")
        .unwrap()
        .filter_map(|e| std::fs::metadata(e.ok()?.path()).ok())
        .filter(|m| m.dev() == want.dev() && m.ino() == want.ino())
        .count()
}

/// A file reached under several names is opened once. `H5F_open` compares a
/// newly opened file with every file already open (`H5F__sfile_search`), by
/// device and inode under sec2 (`H5FD__sec2_cmp`), and reads through the one
/// it finds; measured against libhdf5 1.14.6 and 2.0.0 by watching
/// `/proc/self/fd`, external links to `src.h5`, `sub/../src.h5`, a symlink
/// and a hard link to it leave one descriptor on it. An open here can hold
/// more than one, so the names past the first must add none.
#[cfg(target_os = "linux")]
#[test]
fn a_file_reached_under_several_names_is_opened_once() {
    use rust_hdf5::Selection;
    let src = four_element_source("one_file_four_names");
    let dir = src.parent().unwrap();
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::os::unix::fs::symlink(src.file_name().unwrap(), dir.join("alias.h5")).unwrap();
    std::fs::hard_link(&src, dir.join("hard.h5")).unwrap();
    let names = [
        src.file_name().unwrap().to_str().unwrap().to_string(),
        format!("sub/../{}", src.file_name().unwrap().to_str().unwrap()),
        "alias.h5".to_string(),
        "hard.h5".to_string(),
    ];
    let main = dir.join("main.h5");
    {
        let file = enabled().create(&main).unwrap();
        for (i, name) in names.iter().enumerate() {
            file.create_external_link(&format!("e{i}"), name, "/data")
                .unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .fill_value(-1i32)
                .virtual_mapping(
                    Selection::All,
                    dir.join(name).to_str().unwrap(),
                    "data",
                    [4u64],
                    Selection::All,
                )
                .create(&format!("v{i}"))
                .unwrap();
        }
        file.close().unwrap();
    }

    let file = enabled().open(&main).unwrap();
    let mut held = Vec::new();
    let mut one_open = 0;
    for i in 0..names.len() {
        for name in [format!("e{i}"), format!("v{i}")] {
            let ds = file.dataset(&name).unwrap();
            assert_eq!(ds.read_raw::<i32>().unwrap(), [1, 2, 3, 4], "{name}");
            held.push(ds);
            if one_open == 0 {
                one_open = descriptors_on(&src);
            }
        }
    }
    assert!(one_open > 0);
    assert_eq!(descriptors_on(&src), one_open);
    drop(held);
    drop(file);
    let _ = std::fs::remove_dir_all(dir);
}

/// An open holds one descriptor on its file, as libhdf5's sec2 driver does,
/// whether it reads through a map or reads back what a write session wrote.
#[cfg(target_os = "linux")]
#[test]
fn an_open_holds_one_descriptor() {
    let src = four_element_source("one_descriptor");
    {
        let file = enabled().open(&src).unwrap();
        let ds = file.dataset("data").unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), [1, 2, 3, 4]);
        assert_eq!(descriptors_on(&src), 1);
    }
    {
        let file = enabled().open_rw(&src).unwrap();
        let ds = file.dataset("data").unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), [1, 2, 3, 4]);
        assert_eq!(descriptors_on(&src), 1);
    }
    assert_eq!(descriptors_on(&src), 0);
    let _ = std::fs::remove_dir_all(src.parent().unwrap());
}

/// An external link back to its own file reads through the file already
/// open, which `H5F__sfile_search` finds; libhdf5 1.14.6 and 2.0.0 open no
/// second descriptor on it.
#[cfg(target_os = "linux")]
#[test]
fn an_external_link_to_its_own_file_opens_it_once() {
    let main = four_element_source("self_linked");
    {
        let file = enabled().open_rw(&main).unwrap();
        file.create_external_link("self", main.file_name().unwrap().to_str().unwrap(), "/data")
            .unwrap();
        file.close().unwrap();
    }
    let file = enabled().open(&main).unwrap();
    let one_open = descriptors_on(&main);
    let ds = file.dataset("self").unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), [1, 2, 3, 4]);
    assert_eq!(descriptors_on(&main), one_open);
    drop(ds);
    drop(file);
    let _ = std::fs::remove_dir_all(main.parent().unwrap());
}

/// A chain of files that leads back to the first one reads it through the
/// open already there: measured against libhdf5 1.14.6 and 2.0.0, following
/// `to_b/back` (an external link in `b.h5`) or `to_b/v` (a virtual dataset in
/// `b.h5` sourced from `a.h5`) from an open `a.h5` adds no descriptor on it.
#[cfg(target_os = "linux")]
#[test]
fn a_chain_back_to_the_first_file_opens_it_once() {
    let a = four_element_source("chain_back");
    let dir = a.parent().unwrap();
    {
        let b = enabled().create(dir.join("b.h5")).unwrap();
        b.create_external_link("back", a.file_name().unwrap().to_str().unwrap(), "/data")
            .unwrap();
        add_virtual_of(&b, &a);
        b.close().unwrap();
        let file = enabled().open_rw(&a).unwrap();
        file.create_external_link("to_b", "b.h5", "/").unwrap();
        file.close().unwrap();
    }
    for name in ["to_b/back", "to_b/v"] {
        let file = enabled().open(&a).unwrap();
        let one_open = descriptors_on(&a);
        let ds = file.dataset(name).unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), [1, 2, 3, 4], "{name}");
        assert_eq!(descriptors_on(&a), one_open, "{name}");
        drop(ds);
        drop(file);
        assert_eq!(descriptors_on(&a), 0, "{name}");
        assert_eq!(descriptors_on(&dir.join("b.h5")), 0, "{name}");
    }
    let _ = std::fs::remove_dir_all(dir);
}
