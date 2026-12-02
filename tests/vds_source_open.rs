//! A virtual dataset's open keeps the sources it opened, as
//! `source_dset.dset` does (H5Dvirtual.c:1441), and nothing it keeps
//! outlives what could change the source under it.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, Hyperslab, RegularHyperslab, Selection};

fn tmp_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_vds_source_open_{tag}_{}_{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn block(start: u64, len: u64) -> Selection {
    Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![start],
            stride: vec![len],
            count: vec![1],
            block: vec![len],
        }),
    }
}

fn seq(n: usize, base: i32) -> Vec<i32> {
    (0..n as i32).map(|i| base + i).collect()
}

fn make_source(path: &Path, base: i32) {
    let f = H5File::create(path).unwrap();
    f.new_dataset::<i32>()
        .shape([8])
        .create("s")
        .unwrap()
        .write_raw(&seq(8, base))
        .unwrap();
    f.close().unwrap();
}

/// Measured with h5py under libhdf5 1.14.6 and 2.0.0: with the source file
/// replaced by a rename between reads, the handle that read it and a second
/// handle opened while it lives read the old file, and a handle opened
/// after both closed reads the new one: the last close closes the sources
/// (`H5D__virtual_reset_source_dset`, H5Dvirtual.c:1491).
#[test]
fn a_virtual_dataset_reads_the_source_file_it_opened_until_its_last_handle_closes() {
    let dir = tmp_dir("replaced");
    make_source(&dir.join("src.h5"), 0);
    {
        let f = H5File::create(dir.join("vds.h5")).unwrap();
        drop(
            f.new_dataset::<i32>()
                .shape([8])
                .fill_value(-1)
                .virtual_mapping(Selection::All, "src.h5", "s", [8u64], Selection::All)
                .create("v")
                .unwrap(),
        );
        f.close().unwrap();
    }

    let file = H5File::open(dir.join("vds.h5")).unwrap();
    let v = file.dataset("v").unwrap();
    assert_eq!(v.read_slice::<i32>(&[0], &[3]).unwrap(), [0, 1, 2]);
    assert_eq!(v.read_slice::<i32>(&[0], &[3]).unwrap(), [0, 1, 2]);

    make_source(&dir.join("new.h5"), 100);
    std::fs::rename(dir.join("new.h5"), dir.join("src.h5")).unwrap();
    assert_eq!(
        v.read_slice::<i32>(&[0], &[3]).unwrap(),
        [0, 1, 2],
        "the handle that opened the source"
    );
    let second = file.dataset("v").unwrap();
    assert_eq!(
        second.read_slice::<i32>(&[0], &[3]).unwrap(),
        [0, 1, 2],
        "a handle opened while the first lives"
    );
    drop((v, second));
    assert_eq!(
        file.dataset("v")
            .unwrap()
            .read_slice::<i32>(&[0], &[3])
            .unwrap(),
        [100, 101, 102],
        "a handle opened after every handle closed"
    );
    drop(file);
    std::fs::remove_dir_all(&dir).ok();
}

/// A session's write to a source reaches the virtual dataset's next read,
/// however many reads of it came before, whether the session created the
/// source or the reopen found it.
#[test]
fn a_session_write_to_a_source_reaches_the_next_virtual_read() {
    let dir = tmp_dir("rw");
    let path = dir.join("main.h5");
    {
        let f = H5File::create(&path).unwrap();
        f.new_dataset::<i32>()
            .shape([4])
            .create("contig")
            .unwrap()
            .write_raw(&seq(4, 0))
            .unwrap();
        f.new_dataset::<i32>()
            .shape([4])
            .chunk(&[2])
            .create("chunked")
            .unwrap()
            .write_raw(&seq(4, 10))
            .unwrap();
        drop(
            f.new_dataset::<i32>()
                .shape([12])
                .fill_value(-1)
                .virtual_mapping(block(0, 4), ".", "contig", [4u64], Selection::All)
                .virtual_mapping(block(4, 4), ".", "chunked", [4u64], Selection::All)
                .virtual_mapping(block(8, 4), ".", "made", [4u64], Selection::All)
                .create("v")
                .unwrap(),
        );
        f.close().unwrap();
    }

    let file = H5File::open_rw(&path).unwrap();
    let v = file.dataset("v").unwrap();
    let mut want = seq(4, 0);
    want.extend(seq(4, 10));
    want.extend([-1; 4]);
    for _ in 0..2 {
        assert_eq!(v.read_raw::<i32>().unwrap(), want);
    }

    let contig = file.dataset("contig").unwrap();
    contig.write_slice(&[1], &[2], &[-5, -6]).unwrap();
    want[1..3].copy_from_slice(&[-5, -6]);
    for _ in 0..2 {
        assert_eq!(v.read_raw::<i32>().unwrap(), want, "after the contig write");
    }

    let chunked = file.dataset("chunked").unwrap();
    chunked.write_slice(&[2], &[2], &[-7, -8]).unwrap();
    want[6..8].copy_from_slice(&[-7, -8]);
    for _ in 0..2 {
        assert_eq!(
            v.read_raw::<i32>().unwrap(),
            want,
            "after the chunked write"
        );
    }

    file.new_dataset::<i32>()
        .shape([4])
        .create("made")
        .unwrap()
        .write_raw(&seq(4, 20))
        .unwrap();
    want[8..].copy_from_slice(&seq(4, 20));
    assert_eq!(
        v.read_raw::<i32>().unwrap(),
        want,
        "after the session made the third source"
    );
    let made = file.dataset("made").unwrap();
    made.write_slice(&[0], &[1], &[-9]).unwrap();
    want[8] = -9;
    assert_eq!(v.read_raw::<i32>().unwrap(), want, "after the made write");

    drop((v, contig, chunked, made));
    file.close().unwrap();
    let closed = H5File::open(&path).unwrap();
    assert_eq!(
        closed.dataset("v").unwrap().read_raw::<i32>().unwrap(),
        want
    );
    drop(closed);
    std::fs::remove_dir_all(&dir).ok();
}

/// Measured with h5py under libhdf5 1.14.6 and 2.0.0: a printf mapping's
/// source file that appears between two reads of one handle extends the
/// extent the next space query gives it, and the read after that reads the
/// new source beside the ones the first read opened.
#[test]
fn a_printf_source_file_that_appears_between_reads_is_read_by_the_next() {
    let dir = tmp_dir("printf");
    let source = |i: i32| {
        let f = H5File::create(dir.join(format!("src{i}.h5"))).unwrap();
        f.new_dataset::<i32>()
            .shape([2])
            .create("s")
            .unwrap()
            .write_raw(&seq(2, 100 * i))
            .unwrap();
        f.close().unwrap();
    };
    source(0);
    {
        let rows = Selection::Hyperslab {
            rank: 2,
            form: Hyperslab::Regular(RegularHyperslab {
                start: vec![0, 0],
                stride: vec![1, 1],
                count: vec![u64::MAX, 1],
                block: vec![1, 2],
            }),
        };
        let f = H5File::create(dir.join("vds.h5")).unwrap();
        drop(
            f.new_dataset::<i32>()
                .shape([1u64, 2])
                .max_shape(&[None, Some(2)])
                .fill_value(-1)
                .virtual_mapping(rows, "src%b.h5", "s", [2u64], Selection::All)
                .create("v")
                .unwrap(),
        );
        f.close().unwrap();
    }

    let file = H5File::open(dir.join("vds.h5")).unwrap();
    let v = file.dataset("v").unwrap();
    let mut want = seq(2, 0);
    assert_eq!(v.read_raw::<i32>().unwrap(), want);
    for i in 1..3 {
        source(i);
        want.extend(seq(2, 100 * i));
        assert_eq!(v.shape().unwrap(), [i as u64 + 1, 2]);
        assert_eq!(v.read_raw::<i32>().unwrap(), want, "after src{i}.h5");
    }
    drop((v, file));
    std::fs::remove_dir_all(&dir).ok();
}
