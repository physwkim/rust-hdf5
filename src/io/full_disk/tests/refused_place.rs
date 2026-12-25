//! One place of the disk that refuses every write of a close, while all others
//! take theirs.

use super::*;

/// A dataset of a chunk to a row, and what a session does to it.
struct Rows {
    width: u64,
    /// The bytes of each row that are no zeros.
    first: Vec<usize>,
    /// The rows it writes again, in order.
    again: Vec<(u64, usize)>,
    /// The rows it leaves.
    keep: u64,
}

impl Rows {
    fn name(&self) -> String {
        self.width.to_string()
    }

    fn row(&self, seed: u64, filled: usize) -> Vec<u8> {
        let mut row = noise(seed, filled);
        row.resize(self.width as usize, 0);
        row
    }

    fn had(&self, at: u64) -> Vec<u8> {
        self.row(at, self.first[at as usize])
    }

    fn writes(&self) -> impl Iterator<Item = (u64, Vec<u8>)> + '_ {
        let seeds = self.first.len() as u64..;
        (self.again.iter().zip(seeds)).map(|(&(at, filled), seed)| (at, self.row(seed, filled)))
    }
}

/// The index and the chunks are smaller after the session: they move to blocks
/// that others gave back.
fn few_large_rows() -> Vec<Rows> {
    vec![Rows {
        width: 24_000,
        first: vec![
            13982, 14464, 7028, 9724, 23102, 19332, 19248, 7684, 13138, 9304, 14932, 20110,
        ],
        again: vec![
            (1, 17738),
            (4, 10494),
            (6, 7616),
            (9, 8006),
            (10, 19902),
            (11, 13158),
        ],
        keep: 6,
    }]
}

/// Enough rows for an index of several leaves.
fn many_rows() -> Vec<Rows> {
    let rows = |width: u64, rows: u64, keep: u64| {
        let filled =
            |at: u64, s: u64| (width / 4 + (at * 7919 + s * 104_729) % (width * 3 / 4)) as usize;
        Rows {
            width,
            first: (0..rows).map(|at| filled(at, 0)).collect(),
            again: (1..3)
                .flat_map(|s| (1..rows).step_by(3).map(move |at| (at, s)))
                .map(|(at, s)| (at, filled(at, s)))
                .collect(),
            keep,
        }
    };
    vec![rows(300, 150, 120), rows(12_000, 40, 10)]
}

fn create(path: &Path, kind: &str, sets: &[Rows]) {
    let bound = match kind {
        "bt1" => LibverBound::Earliest,
        _ => LibverBound::V110,
    };
    let f = H5File::options().libver(bound).create(path).unwrap();
    for d in sets {
        let (rows, width) = (d.first.len() as u64, d.width);
        let max = match kind {
            "fixed" => [Some(2 * rows), Some(width)],
            "bt2" => [None, None],
            _ => [None, Some(width)],
        };
        let made = (f.new_dataset::<u8>().shape([rows, width]))
            .chunk(&[1, width])
            .max_shape(&max)
            .deflate(1)
            .create(&d.name())
            .unwrap();
        for at in 0..rows {
            (made.write_slice(&[at, 0], &[1, d.width], &d.had(at))).unwrap();
        }
    }
    f.close().unwrap();
}

/// Each row the session leaves has a value it had.
fn kept(path: &Path, sets: &[Rows], what: &str) {
    let r = Hdf5Reader::open(path).unwrap_or_else(|e| panic!("{what}: {e}"));
    for d in sets {
        for at in 0..d.keep {
            let got = r.read_slice(&d.name(), &[at, 0], &[1, d.width]);
            let got = got.unwrap_or_else(|e| panic!("{what}: {}, row {at}: {e}", d.name()));
            let known = got == d.had(at) || d.writes().any(|(a, row)| a == at && got == row);
            assert!(known, "{what}: {}, row {at}", d.name());
        }
    }
}

fn session(path: &Path, sets: &[Rows]) -> H5File {
    let f = H5File::open_rw(path).unwrap();
    for d in sets {
        let writer = f.dataset_writer(&d.name()).unwrap();
        for (at, row) in d.writes() {
            writer.write_slice(&[at, 0], &[1, d.width], &row).unwrap();
        }
        writer.set_extent(&[d.keep, d.width]).unwrap();
    }
    f
}

/// What is given back is not written over before the file has what replaces
/// it: whichever write of a close is refused, and its place from then on, each
/// row the session leaves has a value it had.
fn a_refused_place_costs_no_row(kind: &str, sets: &[Rows]) {
    unlimited();
    let dir = TmpDir::new(&format!("refused-place-{kind}-{}", sets.len()));
    let path = &dir.file();
    create(path, kind, sets);
    let had = std::fs::read(path).unwrap();
    for writes in 0.. {
        std::fs::write(path, &had).unwrap();
        let f = session(path, sets);
        spoil_after(writes);
        let closed = f.close();
        let refused = SOUND.get().is_none();
        unlimited();
        if !refused {
            return closed.unwrap();
        }
        kept(path, sets, &format!("{kind}, write {writes} refused"));
    }
}

/// So does the version-1 B-tree, whose entries go from leaf to leaf: a kill at
/// any write of a session costs none.
fn a_kill_costs_no_row(kind: &str, sets: &[Rows]) {
    unlimited();
    let dir = TmpDir::new(&format!("kill-{kind}-{}", sets.len()));
    let path = &dir.file();
    create(path, kind, sets);
    let had = std::fs::read(path).unwrap();
    remember();
    session(path, sets).close().unwrap();
    kills(had, |n, file| {
        std::fs::write(path, file).unwrap();
        kept(path, sets, &format!("{kind}, {n} writes"));
    });
}

macro_rules! kinds {
    ($($kind:ident)*) => {$(
        mod $kind {
            use super::*;

            #[test]
            fn a_refused_place_costs_no_row() {
                super::a_refused_place_costs_no_row(stringify!($kind), &few_large_rows());
                super::a_refused_place_costs_no_row(stringify!($kind), &many_rows());
            }

            #[test]
            fn a_kill_costs_no_row() {
                super::a_kill_costs_no_row(stringify!($kind), &few_large_rows());
                super::a_kill_costs_no_row(stringify!($kind), &many_rows());
            }
        }
    )*};
}

kinds! { fixed ea bt2 bt1 }
