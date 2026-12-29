//! Random operations on a disk whose room runs out at random moments, held
//! against a model of what each element may read as.

use super::*;
use crate::dataset::H5Dataset;
use crate::error::{Hdf5Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

/// The largest extent of a dimension.
const SIDE: u64 = 24;

const SEEDS: u64 = 1200;

/// Of the first seeds libhdf5 reads the files too.
const SEEDS_FOR_PYTHON: u64 = 150;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn within(&mut self, below: [u64; 2]) -> [u64; 2] {
        [self.below(below[0]), self.below(below[1])]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Single,
    Fixed,
    Implicit,
    Extensible,
    BtreeV2,
    BtreeV1,
    Contiguous,
    Strings,
}

const LATEST: [Kind; 7] = [
    Kind::Single,
    Kind::Fixed,
    Kind::Implicit,
    Kind::Extensible,
    Kind::BtreeV2,
    Kind::Contiguous,
    Kind::Strings,
];

/// What one element may read as.
#[derive(Clone)]
struct Element<T> {
    now: BTreeSet<T>,
    /// The values of the last close, and the fill value where an accepted
    /// operation has put it back since.
    was: BTreeSet<T>,
    /// Values written since the last close, accepted or not.
    wrote: BTreeSet<T>,
    /// `was` holds after an accepted write too: the file as last closed has
    /// this element, or it was cut since.
    stays: bool,
    /// What a chunk written whole left past the extent of the last close: a
    /// grow of that file shows it.
    past: BTreeSet<T>,
}

impl<T: Ord + Clone> Element<T> {
    fn new(now: BTreeSet<T>) -> Self {
        Element {
            was: now.clone(),
            now,
            wrote: BTreeSet::new(),
            stays: false,
            past: BTreeSet::new(),
        }
    }

    fn write(&mut self, v: T, accepted: bool) {
        self.wrote.insert(v.clone());
        if accepted {
            self.now.clear();
            if !self.stays {
                self.was.clear();
            }
        }
        self.now.insert(v);
    }

    fn cut(&mut self, fill: T, accepted: bool) {
        if accepted {
            self.now.clear();
        }
        self.now.insert(fill.clone());
        self.was.insert(fill);
        self.stays = true;
    }

    fn ever(&self) -> BTreeSet<T> {
        self.was.union(&self.wrote).cloned().collect()
    }

    /// The file now holds one of `now`, inside its extent or not.
    fn close(&mut self, inside: bool) {
        self.was = self.now.clone();
        self.wrote.clear();
        self.stays = inside;
        self.past = match inside {
            true => BTreeSet::new(),
            false => self.now.clone(),
        };
    }
}

#[derive(Clone)]
struct Set {
    kind: Kind,
    dims: [u64; 2],
    max: [u64; 2],
    chunk: [u64; 2],
    fill: u8,
    cells: Vec<Element<u8>>,
    /// The extents since the last close.
    shapes: Vec<[u64; 2]>,
    /// Cells the last close wrote a value of, not cut since.
    kept: BTreeSet<usize>,
    closed: bool,
}

fn cells(lo: [u64; 2], hi: [u64; 2]) -> impl Iterator<Item = usize> {
    (lo[0]..hi[0]).flat_map(move |r| (lo[1]..hi[1]).map(move |c| (r * SIDE + c) as usize))
}

fn inside(at: usize, dims: [u64; 2]) -> bool {
    let at = at as u64;
    at / SIDE < dims[0] && at % SIDE < dims[1]
}

fn extent(d: &H5Dataset) -> [u64; 2] {
    let dims = d.shape().unwrap();
    [dims[0], dims[1]]
}

impl Set {
    fn resize(&mut self, to: [u64; 2]) {
        for at in cells([0, 0], self.dims) {
            if !inside(at, to) {
                self.cut(at, true);
            }
        }
        self.dims = to;
        self.shapes.push(to);
    }

    fn cut(&mut self, at: usize, accepted: bool) {
        self.cells[at].cut(self.fill, accepted);
        self.kept.remove(&at);
    }

    fn close(&mut self) {
        let dims = self.dims;
        for (at, cell) in self.cells.iter_mut().enumerate() {
            cell.close(inside(at, dims));
        }
        self.kept = cells([0, 0], dims)
            .filter(|&at| !self.cells[at].now.contains(&self.fill))
            .collect();
        self.shapes = vec![dims];
        self.closed = true;
    }
}

struct Strs {
    vals: Vec<Element<String>>,
    /// The longest since the last close, and the length at that close.
    longest: usize,
    floor: usize,
    closed: bool,
}

struct World {
    rng: Rng,
    latest: bool,
    path: PathBuf,
    sets: BTreeMap<String, Set>,
    strs: BTreeMap<String, Strs>,
    made: u32,
    log: String,
}

impl World {
    fn note(&mut self, what: String) {
        self.log.push_str("\n  ");
        self.log.push_str(&what);
    }

    fn accepted(&mut self, r: Result<()>) -> bool {
        if let Err(e) = &r {
            write!(self.log, " -- refused: {e}").unwrap();
        }
        r.is_ok()
    }

    fn room(&mut self) {
        let left = match self.rng.below(10) {
            0..5 => return,
            5..9 => self.rng.below(24) as usize,
            _ => 1 << 20,
        };
        leave(left);
        self.note(format!("room {left}"));
    }

    fn create(&mut self, f: &H5File, kind: Kind) {
        self.made += 1;
        let name = format!("{kind:?}{}", self.made);
        let deflated = kind != Kind::Implicit && self.rng.one_in(2);
        let r = &mut self.rng;
        if kind == Kind::Strings {
            let chunk = r.below(6) + 1;
            self.note(format!("create {name}, chunk {chunk}, deflate {deflated}"));
            let pipe = deflated.then(deflate);
            let r = f.create_appendable_vlen_dataset(&name, chunk, pipe);
            if self.accepted(r.map(drop)) {
                let strs = Strs {
                    vals: Vec::new(),
                    longest: 0,
                    floor: 0,
                    closed: false,
                };
                self.strs.insert(name, strs);
            }
            return;
        }
        let fixed = [r.below(SIDE - 1) + 2, r.below(SIDE - 1) + 2];
        let small = [r.below(9) + 1, r.below(9) + 1];
        let inner = [small[0].min(fixed[0] - 1), small[1].min(fixed[1])];
        let open = match kind {
            Kind::Extensible => [true, false],
            Kind::BtreeV2 => [true, true],
            Kind::BtreeV1 => [r.one_in(2), r.one_in(2)],
            _ => [false, false],
        };
        let max = [0, 1].map(|i| if open[i] { SIDE } else { fixed[i] });
        let dims = [0, 1].map(|i| if open[i] { r.below(SIDE) } else { fixed[i] });
        let chunk = match kind {
            Kind::Single => max,
            _ => inner,
        };
        let fill = [0, 222][r.below(2) as usize];
        let mut b = f.new_dataset::<u8>().shape(dims);
        if kind != Kind::Contiguous {
            b = b
                .chunk(&chunk)
                .max_shape(&[0, 1].map(|i| (!open[i]).then_some(max[i])));
        }
        if deflated && kind != Kind::Contiguous {
            b = b.deflate(6);
        }
        if kind == Kind::Implicit {
            b = b.early_allocation();
        }
        if fill != 0 {
            b = b.fill_value(fill);
        }
        self.note(format!(
            "create {name} {dims:?}, max {max:?}, open {open:?}, chunk {chunk:?}, fill {fill}, \
             deflate {deflated}"
        ));
        let r = b.create(&name);
        if self.accepted(r.map(drop)) {
            // Contiguous storage gets no default fill, as in libhdf5.
            let first = match kind {
                Kind::Contiguous if fill == 0 => (0..=255).collect(),
                _ => BTreeSet::from([fill]),
            };
            let set = Set {
                kind,
                dims,
                max,
                chunk,
                fill,
                cells: vec![Element::new(first); (SIDE * SIDE) as usize],
                shapes: vec![dims],
                kept: BTreeSet::new(),
                closed: false,
            };
            self.sets.insert(name, set);
        }
    }

    fn data(&mut self, len: u64) -> Vec<u8> {
        let first = self.rng.below(200) as u8;
        let step = if self.rng.one_in(2) { 0 } else { 31 };
        (0..len)
            .map(|i| (u64::from(first) + i * i * step / 8) % 200 + 1)
            .map(|v| v as u8)
            .collect()
    }

    fn string(&mut self) -> String {
        let len =
            [self.rng.below(60), 0, 1200, 5000][self.rng.below(12).saturating_sub(8) as usize];
        format!("{}-{}", self.rng.below(1000), "x".repeat(len as usize))
    }

    fn on_strings(&mut self, f: &H5File, name: &str) {
        let n = self.rng.below(12) as usize + 1;
        let mut new: Vec<String> = (0..n).map(|_| self.string()).collect();
        let len = self.strs[name].vals.len();
        if len > 0 && self.rng.one_in(2) {
            let at = self.rng.below(len as u64) as usize;
            new.truncate(len - at);
            self.note(format!("{name} strings {at}+{}", new.len()));
            let d = f.dataset_writer(name).unwrap();
            let r = d.write_vlen_strings_slice(at as u64, &refs(&new));
            let ok = self.accepted(r);
            let s = self.strs.get_mut(name).unwrap();
            for (e, v) in s.vals[at..].iter_mut().zip(new) {
                if !ok {
                    // A null reference may stand between the old and the new.
                    e.cut(String::new(), false);
                }
                e.write(v, ok);
            }
        } else {
            self.note(format!("{name} append {n} strings"));
            let r = f.append_vlen_strings(name, &refs(&new));
            if self.accepted(r) {
                let s = self.strs.get_mut(name).unwrap();
                for v in new {
                    let mut e = Element::new(BTreeSet::new());
                    e.write(v, true);
                    s.vals.push(e);
                }
                s.longest = s.longest.max(s.vals.len());
            }
        }
    }

    fn on_set(&mut self, f: &H5File, name: &str) {
        let d = f.dataset_writer(name).unwrap();
        let (kind, dims, max, chunk) = {
            let s = &self.sets[name];
            (s.kind, s.dims, s.max, s.chunk)
        };
        let op = match kind {
            Kind::Contiguous => 0,
            _ => self.rng.below(12),
        };
        match op {
            0..4 if !dims.contains(&0) => {
                let lo = self.rng.within(dims);
                let n = self.rng.within([dims[0] - lo[0], dims[1] - lo[1]]);
                let n = n.map(|n| n + 1);
                let data = self.data(n[0] * n[1]);
                self.note(format!("{name} slice {lo:?}+{n:?} = {}..", data[0]));
                let r = d.write_slice(&lo, &n, &data);
                let ok = self.accepted(r);
                let s = self.sets.get_mut(name).unwrap();
                for (at, v) in cells(lo, [lo[0] + n[0], lo[1] + n[1]]).zip(data) {
                    s.cells[at].write(v, ok);
                }
            }
            4..7 if dims[0] < max[0] && dims[1] > 0 => {
                let rows = self.rng.below((max[0] - dims[0]).min(12)) + 1;
                let data = self.data(rows * dims[1]);
                self.note(format!("{name} append {rows} rows = {}..", data[0]));
                let r = d.append(&data);
                let ok = self.accepted(r);
                let s = self.sets.get_mut(name).unwrap();
                let to = [dims[0] + rows, dims[1]];
                if ok {
                    s.resize(to);
                }
                assert_eq!(extent(&d), s.dims, "{name} append");
                for (at, v) in cells([dims[0], 0], to).zip(data) {
                    s.cells[at].write(v, ok);
                }
            }
            0..9 => self.set_extent(&d, name),
            9..11 => {
                let grid = [0, 1].map(|i| max[i].div_ceil(chunk[i]));
                let at = self.rng.within(grid);
                let lo = [0, 1].map(|i| at[i] * chunk[i]);
                let hi = [0, 1].map(|i| lo[i] + chunk[i]);
                let bounded = matches!(kind, Kind::Single | Kind::Fixed | Kind::Implicit);
                if match bounded {
                    true => (0..2).any(|i| lo[i] >= dims[i]),
                    // The edge the model has, the dataset has not.
                    false => (0..2).any(|i| hi[i] > SIDE),
                } {
                    return;
                }
                let to = match bounded {
                    true => dims,
                    false => [0, 1].map(|i| hi[i].min(max[i]).max(dims[i])),
                };
                let v = self.data(1)[0];
                self.note(format!("{name} chunk {at:?} = {v}"));
                let r = d.write_chunk_at(&at, &vec![v; (chunk[0] * chunk[1]) as usize]);
                let ok = self.accepted(r);
                let now = extent(&d);
                assert!(
                    now == to || !ok && now == dims,
                    "{name} chunk: {dims:?} -> {now:?}, not {to:?}"
                );
                let s = self.sets.get_mut(name).unwrap();
                s.resize(now);
                for at in cells(lo, hi.map(|hi| hi.min(SIDE))) {
                    s.cells[at].write(v, ok && inside(at, now));
                }
            }
            _ => {
                self.note(format!("{name} flush"));
                let r = d.flush();
                self.accepted(r);
            }
        }
    }

    fn set_extent(&mut self, d: &H5Dataset, name: &str) {
        let (old, max) = (self.sets[name].dims, self.sets[name].max);
        let to = match self.rng.one_in(2) {
            true => self.rng.within(old.map(|n| n + 1)),
            false => {
                let more = self.rng.within([0, 1].map(|i| max[i] - old[i] + 1));
                [old[0] + more[0], old[1] + more[1]]
            }
        };
        let to = match self.rng.below(4) {
            0 => [to[0], old[1]],
            1 => [old[0], to[1]],
            _ => to,
        };
        self.note(format!("{name} extent {old:?} -> {to:?}"));
        let r = d.set_extent(&to);
        let ok = self.accepted(r);
        let now = extent(d);
        let between = |i: usize| (to[i].min(old[i])..=old[i]).contains(&now[i]);
        assert!(
            if ok {
                now == to
            } else {
                between(0) && between(1)
            },
            "{name}: {old:?} -> {to:?} left {now:?}"
        );
        let s = self.sets.get_mut(name).unwrap();
        for at in cells([0, 0], old) {
            if !inside(at, to) {
                s.cut(at, false);
            }
        }
        s.resize(now);
    }

    /// Every element of `f` reads as one it may be. A read stores a waiting
    /// index first, and says so where the disk has no room for it.
    fn check(&mut self, f: &H5File) {
        for (name, s) in &mut self.sets {
            let d = f.dataset(name).unwrap();
            assert_eq!(extent(&d), s.dims, "{name}");
            let Some(got) = read_set(&d, name) else {
                continue;
            };
            for (at, v) in cells([0, 0], s.dims).zip(got) {
                let now = &mut s.cells[at].now;
                assert!(now.contains(&v), "{name} {}: {v}, not {now:?}", place(at));
                // Contiguous storage without a fill value reads as zeros
                // until it is written, and not from then on.
                if now.len() < 256 {
                    *now = BTreeSet::from([v]);
                }
            }
        }
        for (name, s) in &mut self.strs {
            let Some(got) = read(f.dataset(name).unwrap().read_vlen_strings(), name) else {
                continue;
            };
            assert_eq!(got.len(), s.vals.len(), "{name}");
            for (at, (v, e)) in got.into_iter().zip(&mut s.vals).enumerate() {
                assert!(e.now.contains(&v), "{name} {at}: {v}, not {:?}", e.now);
                e.now = BTreeSet::from([v]);
            }
        }
    }

    fn closed(&mut self) {
        self.sets.values_mut().for_each(Set::close);
        for s in self.strs.values_mut() {
            s.vals.iter_mut().for_each(|e| e.close(true));
            (s.longest, s.floor, s.closed) = (s.vals.len(), s.vals.len(), true);
        }
    }

    /// What a session whose close was refused left in the file, which is the
    /// model from here on.
    fn adopt(&mut self, f: &H5File) {
        let names: BTreeSet<_> = f.dataset_names().unwrap().into_iter().collect();
        self.sets.retain(|name, s| {
            assert!(names.contains(name) || !s.closed, "{name} is gone");
            names.contains(name)
        });
        self.strs.retain(|name, s| {
            assert!(names.contains(name) || !s.closed, "{name} is gone");
            names.contains(name)
        });
        for (name, s) in &mut self.sets {
            let d = f.dataset(name).unwrap();
            let dims = extent(&d);
            for i in 0..2 {
                assert!(
                    s.shapes.iter().any(|x| x[i] >= dims[i]),
                    "{name}: {dims:?} never was, {:?}",
                    s.shapes
                );
                assert!(
                    !s.closed || s.shapes.iter().any(|x| x[i] <= dims[i]),
                    "{name}: {dims:?} is less than any of {:?}",
                    s.shapes
                );
            }
            for &at in &s.kept {
                assert!(inside(at, dims), "{name}: {dims:?} lost {}", place(at));
            }
            for at in 0..s.cells.len() {
                let cell = &mut s.cells[at];
                cell.now = cell.ever();
                if !inside(at, dims) {
                    cell.now.insert(s.fill);
                    cell.now.append(&mut cell.past);
                }
            }
            s.dims = dims;
        }
        for (name, s) in &mut self.strs {
            let n = f.dataset(name).unwrap().shape().unwrap()[0] as usize;
            assert!((s.floor..=s.longest).contains(&n), "{name}: {n} strings");
            s.vals.truncate(n);
            for e in &mut s.vals {
                e.now = e.ever();
            }
        }
        self.check(f);
        self.closed();
    }

    /// What this crate reads, for libhdf5 to read the same.
    fn dump(&self, f: &H5File, to: &Path) {
        let mut text = String::new();
        for (name, s) in &self.sets {
            let hex: String = read_set(&f.dataset(name).unwrap(), name)
                .unwrap()
                .iter()
                .map(|v| format!("{v:02x}"))
                .collect();
            writeln!(text, "{name} {}x{} {hex}", s.dims[0], s.dims[1]).unwrap();
        }
        for (name, s) in &self.strs {
            let strings = f.dataset(name).unwrap().read_vlen_strings().unwrap();
            writeln!(text, "{name} {} {}", s.vals.len(), strings.join("|")).unwrap();
        }
        std::fs::copy(&self.path, to).unwrap();
        std::fs::write(to.with_extension("txt"), text).unwrap();
    }
}

fn place(at: usize) -> String {
    format!("[{}, {}]", at as u64 / SIDE, at as u64 % SIDE)
}

fn refs(strings: &[String]) -> Vec<&str> {
    strings.iter().map(String::as_str).collect()
}

/// `None` where the disk is full.
fn read<T>(got: Result<T>, name: &str) -> Option<T> {
    match got {
        Ok(got) => Some(got),
        Err(Hdf5Error::Io(e)) if e.kind() == ErrorKind::StorageFull => None,
        Err(e) => panic!("{name}: {e}"),
    }
}

fn read_set(d: &H5Dataset, name: &str) -> Option<Vec<u8>> {
    match extent(d).contains(&0) {
        true => Some(Vec::new()),
        false => read(d.read_raw(), name),
    }
}

fn run(seed: u64, w: &mut World, keep: Option<&Path>) {
    let bound = if w.latest {
        LibverBound::V114
    } else {
        LibverBound::Earliest
    };
    let mut options = H5File::options().libver(bound);
    if w.latest && w.rng.one_in(3) {
        let page = w.rng.one_in(2);
        let strategy = if page {
            FileSpaceStrategy::Page
        } else {
            FileSpaceStrategy::FsmAggr
        };
        options = options.file_space(strategy, true, 1);
    }
    let first = match w.latest {
        true => LATEST[(seed / 4 % 7) as usize],
        false => Kind::BtreeV1,
    };
    let mut f = options.create(&w.path).unwrap();
    let mut exists = false;
    for session in 0..w.rng.below(3) + 1 {
        let (direct, uncached, hold) = (w.rng.one_in(3), w.rng.one_in(4), w.rng.one_in(2));
        w.note(format!(
            "session {session}: direct {direct}, uncached {uncached}, handles held {hold}"
        ));
        leave(1 << 20);
        if direct {
            write_direct();
        }
        if uncached {
            write_uncached();
        }
        let mut held = Vec::new();
        for _ in 0..w.rng.below(16) + 3 {
            w.room();
            let there = w.sets.len() + w.strs.len();
            if there == 0 {
                w.create(&f, first);
            } else if there < 3 && w.rng.one_in(8) {
                let kind = match (w.latest, w.rng.one_in(4)) {
                    (true, _) => LATEST[w.rng.below(7) as usize],
                    (false, false) => Kind::BtreeV1,
                    (false, true) => Kind::Strings,
                };
                w.create(&f, kind);
            } else {
                match w.rng.below(16) {
                    0 => {
                        w.note("flush".into());
                        let r = f.flush();
                        w.accepted(r);
                    }
                    1 | 2 => {
                        w.note("check".into());
                        w.check(&f);
                    }
                    _ => {
                        let n = w.rng.below(there as u64) as usize;
                        let mut names = w.sets.keys().chain(w.strs.keys());
                        let name = names.nth(n).unwrap().clone();
                        match w.sets.contains_key(&name) {
                            true => w.on_set(&f, &name),
                            false => w.on_strings(&f, &name),
                        }
                    }
                }
            }
            if hold {
                let names = w.sets.keys().chain(w.strs.keys());
                held = names.map(|name| f.dataset_writer(name).unwrap()).collect();
            }
        }
        let mut closed = false;
        for _ in 0..w.rng.below(5) {
            let left = w.rng.below(40) as usize;
            leave(left);
            w.note(format!("close, room {left}"));
            let r = f.try_close();
            closed = w.accepted(r);
            if closed {
                break;
            }
        }
        let given_up = !closed && w.rng.one_in(2);
        if given_up {
            w.note("drop".into());
        } else if !closed {
            leave(1 << 20);
            w.note("close with room".into());
            let r = f.try_close();
            if !w.accepted(r) {
                f.try_close().unwrap();
            }
        }
        drop(held);
        drop(f);
        unlimited();
        let r = match H5File::open(&w.path) {
            Err(_) if given_up && !exists => return,
            r => r.unwrap_or_else(|e| panic!("the file does not open: {e}")),
        };
        match given_up {
            true => w.adopt(&r),
            false => {
                w.check(&r);
                w.closed();
            }
        }
        if let Some(keep) = keep {
            w.dump(&r, &keep.join(format!("{seed}_{session}.h5")));
        }
        drop(r);
        exists = true;
        f = H5File::open_rw(&w.path).unwrap();
    }
}

/// Neither a refused operation nor a refused close costs an accepted value:
/// it is read back while the file is open, after a close done once there is
/// room, and, where the header names it, after a close that never was done.
/// `RUST_HDF5_TEST_SEED` runs one seed.
#[test]
fn accepted_values_outlive_a_full_disk() {
    let one = std::env::var("RUST_HDF5_TEST_SEED").ok();
    let one: Option<u64> = one.map(|seed| seed.parse().unwrap());
    let seeds = one.map_or(0..SEEDS, |seed| seed..seed + 1);
    let kept = TmpDir::new("generated_kept");
    let next = AtomicU64::new(seeds.start);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get().min(8)) {
            scope.spawn(|| loop {
                let seed = next.fetch_add(1, Ordering::Relaxed);
                if seed >= seeds.end {
                    return;
                }
                let dir = TmpDir::new("generated");
                let mut w = World {
                    rng: Rng(seed),
                    latest: !seed.is_multiple_of(4),
                    path: dir.file(),
                    sets: BTreeMap::new(),
                    strs: BTreeMap::new(),
                    made: 0,
                    log: String::new(),
                };
                let keep = (seed < SEEDS_FOR_PYTHON || one.is_some()).then_some(&*kept.0);
                let run = std::panic::AssertUnwindSafe(|| run(seed, &mut w, keep));
                if let Err(e) = std::panic::catch_unwind(run) {
                    next.store(seeds.end, Ordering::Relaxed);
                    eprintln!("RUST_HDF5_TEST_SEED={seed}:{}", w.log);
                    std::panic::resume_unwind(e);
                }
            });
        }
    });
    const COMPARE: &str = "\
import h5py, pathlib, sys
for txt in sorted(pathlib.Path(sys.argv[1]).glob('*.txt')):
    with h5py.File(txt.with_suffix('.h5'), 'r') as f:
        for line in txt.read_text().splitlines():
            name, dims, want = line.split(' ')
            d = f[name]
            got = d[()]
            got = '|'.join(v.decode() for v in got) if d.dtype.kind == 'O' else got.tobytes().hex()
            assert (dims, want) == ('x'.join(map(str, d.shape)), got), (txt.name, name, want, got)
";
    for py in crate::test_python::pythons("the libhdf5 read of the generated files") {
        crate::test_python::run_python(&py, &["-c".as_ref(), COMPARE.as_ref(), kept.0.as_ref()]);
    }
}
