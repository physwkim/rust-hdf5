//! What a dataset of the implicit chunk index holds once its extent has moved
//! (`H5D__set_extent`): no chunk of it is dropped, so a shrink fills what it
//! cuts off a chunk (`H5D__chunk_prune_fill`) and a grow the chunks it covers
//! anew (`H5D__chunk_allocate`), which hold what was cut, or nothing yet.

pub mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::{ChunkIndex, FillTime, H5File, LibverBound};

const FILL: i32 = 7;

fn scratch(case: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("rust_hdf5_implicit_{case}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("d.h5")
}

/// 12 x 8 elements 100.. in chunks of 4 x 4, every one of them stored, under
/// the index libhdf5 has for `kind`.
fn create(path: &Path, kind: ChunkIndex, early: bool, time: FillTime) {
    let libver = match kind {
        ChunkIndex::BtreeV1 => LibverBound::Earliest,
        _ => LibverBound::V114,
    };
    let f = H5File::options().libver(libver).create(path).unwrap();
    let chunk = match kind {
        ChunkIndex::SingleChunk => [12, 8],
        _ => [4, 4],
    };
    let max = match kind {
        ChunkIndex::ExtensibleArray => [None, Some(8)],
        ChunkIndex::BtreeV2 => [None, None],
        _ => [Some(12), Some(8)],
    };
    let mut b = f
        .new_dataset::<i32>()
        .shape([12u64, 8])
        .max_shape(&max)
        .chunk(&chunk)
        .fill_value(FILL)
        .fill_time(time);
    if early {
        b = b.early_allocation();
    }
    let d = b.create("d").unwrap();
    d.write_raw(&(100..196).collect::<Vec<i32>>()).unwrap();
    assert_eq!(d.chunk_index().unwrap(), Some(kind));
    f.close().unwrap();
}

fn create_implicit(path: &Path, time: FillTime) {
    create(path, ChunkIndex::Implicit, true, time);
}

/// The elements of 12 x 8 no extent of `steps` left out, and the fill value.
fn kept(steps: &[[usize; 2]]) -> Vec<i32> {
    let inside = |at: usize| (steps.iter()).all(|s| at / 8 < s[0] && at % 8 < s[1]);
    (0..96)
        .map(|at| if inside(at) { 100 + at as i32 } else { FILL })
        .collect()
}

fn read(path: &Path) -> Vec<i32> {
    let f = H5File::open(path).unwrap();
    f.dataset("d").unwrap().read_raw().unwrap()
}

/// `path`'s dataset as each installed libhdf5 reads it.
fn libhdf5_reads(path: &Path) -> Vec<Vec<i32>> {
    let script = "import h5py, sys\n\
         with h5py.File(sys.argv[1], 'r') as f:\n\
         \x20   d = f['d']\n\
         \x20   assert d.id.get_create_plist().get_layout() == h5py.h5d.CHUNKED\n\
         \x20   print(*d[...].ravel().tolist())\n";
    common::pythons("the libhdf5 read-back")
        .iter()
        .map(|py| {
            numbers(&common::run_python(py, |c| {
                c.args(["-c", script]).arg(path)
            }))
        })
        .collect()
}

fn numbers(line: &str) -> Vec<i32> {
    (line.split_whitespace())
        .map(|n| n.parse().unwrap())
        .collect()
}

const MOVES: [(&str, &[[usize; 2]]); 6] = [
    ("whole_chunks", &[[4, 8], [12, 8]]),
    ("inside_a_chunk", &[[6, 8], [12, 8]]),
    ("both_dimensions", &[[5, 3], [12, 8]]),
    ("one_grows_as_one_shrinks", &[[5, 8], [12, 3], [12, 8]]),
    ("nothing_left", &[[0, 8], [12, 8]]),
    ("in_steps", &[[3, 8], [7, 8], [9, 5], [12, 8]]),
];

/// Each chunk index, and whether its chunks are allocated early.
const KINDS: [(ChunkIndex, bool); 10] = [
    (ChunkIndex::Implicit, true),
    (ChunkIndex::SingleChunk, false),
    (ChunkIndex::SingleChunk, true),
    (ChunkIndex::FixedArray, false),
    (ChunkIndex::ExtensibleArray, false),
    (ChunkIndex::ExtensibleArray, true),
    (ChunkIndex::BtreeV2, false),
    (ChunkIndex::BtreeV2, true),
    (ChunkIndex::BtreeV1, false),
    (ChunkIndex::BtreeV1, true),
];

fn a_grow_shows_nothing_a_shrink_cut(kinds: &[(ChunkIndex, bool)]) {
    for ((case, steps), &(kind, early)) in
        (MOVES.iter()).flat_map(|m| kinds.iter().map(move |k| (m, k)))
    {
        for reopened in [false, true] {
            let at = format!("{case}, {kind:?}, early {early}, reopened {reopened}");
            let path = scratch(&format!("{case}_{kind:?}_{early}"));
            create(&path, kind, early, FillTime::IfSet);
            let mut f = H5File::open_rw(&path).unwrap();
            for step in *steps {
                if reopened {
                    f.close().unwrap();
                    f = H5File::open_rw(&path).unwrap();
                }
                let d = f.dataset_writer("d").unwrap();
                d.set_extent(&step.map(|n| n as u64)).unwrap();
            }
            f.close().unwrap();
            let want = kept(steps);
            assert_eq!(read(&path), want, "{at}");
            // One run of each libhdf5 per index and place of the close.
            if *case == "one_grows_as_one_shrinks" {
                for got in libhdf5_reads(&path) {
                    assert_eq!(got, want, "{at}: libhdf5 reads");
                }
            }
        }
    }
}

#[test]
fn a_grow_shows_nothing_a_shrink_cut_from_an_implicit_index() {
    a_grow_shows_nothing_a_shrink_cut(&KINDS[..1]);
}

#[test]
fn a_grow_shows_nothing_a_shrink_cut_from_any_other_index() {
    a_grow_shows_nothing_a_shrink_cut(&KINDS[1..]);
}

/// The same moves made by libhdf5 end in the same elements.
#[test]
fn libhdf5_leaves_the_same() {
    let script = "import h5py, json, sys\n\
         with h5py.File(sys.argv[1], 'r+', libver='latest') as f:\n\
         \x20   for step in json.loads(sys.argv[2]):\n\
         \x20       f['d'].id.set_extent(tuple(step))\n\
         \x20   print(*f['d'][...].ravel().tolist())\n";
    for (case, steps) in MOVES {
        for py in common::pythons("libhdf5's own moves") {
            let path = scratch(&format!("c_{case}"));
            create_implicit(&path, FillTime::IfSet);
            let steps_json = format!("{steps:?}");
            let got =
                common::run_python(&py, |c| c.args(["-c", script]).arg(&path).arg(&steps_json));
            assert_eq!(numbers(&got), kept(steps), "{case}");
        }
    }
}

/// Fill time NEVER: a shrink still fills the chunks it cuts through, and a
/// grow writes nothing, as in libhdf5.
#[test]
fn without_fill_time_a_grow_writes_nothing() {
    let path = scratch("never");
    create_implicit(&path, FillTime::Never);
    let f = H5File::open_rw(&path).unwrap();
    let d = f.dataset_writer("d").unwrap();
    d.set_extent(&[6, 8]).unwrap();
    d.set_extent(&[12, 8]).unwrap();
    drop(d);
    f.close().unwrap();
    let mut want: Vec<i32> = (100..196).collect();
    want[6 * 8..8 * 8].fill(FILL);
    assert_eq!(read(&path), want);
}

/// libhdf5 allocates the chunks of the maximum extent and fills those of the
/// extent; the grow has the rest to fill.
#[test]
fn a_file_of_libhdf5_with_room_is_filled_as_it_grows() {
    let script = "import h5py, numpy as np, sys\n\
         from h5py import h5d, h5p, h5s, h5t\n\
         with h5py.File(sys.argv[1], 'w', libver='latest') as f:\n\
         \x20   pl = h5p.create(h5p.DATASET_CREATE)\n\
         \x20   pl.set_chunk((4, 4))\n\
         \x20   pl.set_alloc_time(h5d.ALLOC_TIME_EARLY)\n\
         \x20   pl.set_fill_value(np.array(7, '<i4'))\n\
         \x20   s = h5s.create_simple((6, 8), (12, 8))\n\
         \x20   d = h5py.Dataset(h5d.create(f.id, b'd', h5t.STD_I32LE, s, pl))\n\
         \x20   d[...] = np.arange(100, 148).reshape(6, 8)\n";
    for py in common::pythons("a libhdf5 file with room") {
        let path = scratch("room");
        common::run_python(&py, |c| c.args(["-c", script]).arg(&path));
        let f = H5File::open_rw(&path).unwrap();
        let d = f.dataset_writer("d").unwrap();
        d.append(&[1i32; 24]).unwrap();
        d.set_extent(&[12, 8]).unwrap();
        drop(d);
        f.close().unwrap();
        let mut want = kept(&[[6, 8]]);
        want[6 * 8..9 * 8].fill(1);
        assert_eq!(read(&path), want);
        for got in libhdf5_reads(&path) {
            assert_eq!(got, want, "libhdf5 reads");
        }
    }
}

/// An append stores its rows before the extent counts them, and the extent
/// that follows them fills none.
#[test]
fn appended_rows_stay_in_the_grow_that_counts_them() {
    for (left, rows) in [(6, 5), (4, 8), (4, 1), (2, 7), (0, 12), (5, 3)] {
        for flushed in [false, true] {
            let path = scratch("append");
            create_implicit(&path, FillTime::IfSet);
            let f = H5File::open_rw(&path).unwrap();
            let d = f.dataset_writer("d").unwrap();
            d.set_extent(&[left as u64, 8]).unwrap();
            for row in 0..rows as i32 {
                d.append(&[row; 8]).unwrap();
                if flushed {
                    d.flush().unwrap();
                }
            }
            let mut want = kept(&[[left, 8]]);
            for (row, at) in (left..left + rows).enumerate() {
                want[at * 8..][..8].fill(row as i32);
            }
            assert_eq!(d.read_raw::<i32>().unwrap(), want[..(left + rows) * 8]);
            d.set_extent(&[12, 8]).unwrap();
            assert_eq!(d.read_raw::<i32>().unwrap(), want);
            drop(d);
            f.close().unwrap();
            assert_eq!(read(&path), want, "{left} and {rows}, flushed {flushed}");
        }
    }
}

/// A chunk written ahead of the extent is there when the extent reaches it,
/// as with every other index, unless a shrink came in between.
#[test]
fn a_chunk_written_ahead_of_the_extent_outlives_the_grow() {
    for shrunk in [false, true] {
        let path = scratch("ahead");
        create_implicit(&path, FillTime::IfSet);
        let f = H5File::open_rw(&path).unwrap();
        let d = f.dataset_writer("d").unwrap();
        d.set_extent(&[4, 8]).unwrap();
        d.write_chunk_at(&[2, 1], &5i32.to_le_bytes().repeat(16))
            .unwrap();
        if shrunk {
            d.set_extent(&[3, 8]).unwrap();
        }
        d.set_extent(&[8, 8]).unwrap();
        d.set_extent(&[12, 8]).unwrap();
        let mut want = kept(&[[if shrunk { 3 } else { 4 }, 8]]);
        if !shrunk {
            for row in 8..12 {
                want[row * 8 + 4..][..4].fill(5);
            }
        }
        assert_eq!(d.read_raw::<i32>().unwrap(), want, "shrunk {shrunk}");
        drop(d);
        f.close().unwrap();
        assert_eq!(read(&path), want, "shrunk {shrunk}, reopened");
    }
}
