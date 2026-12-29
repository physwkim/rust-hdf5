//! Writes held back from a file until every one of them is known.

use std::collections::BTreeMap;
use std::mem::MaybeUninit;

use crate::format::defined::Byte;

/// What a close is about to write, by absolute file offset, so that the
/// blocks the file has to grow for can go out ahead of whatever leads to
/// them.
///
/// INVARIANT: the parts are disjoint and each byte is the last one written
/// there; `order` is when. A part another write overlaps gives up the bytes
/// they share and keeps its place in the order for the rest.
#[derive(Default)]
pub(super) struct Held {
    /// Whether the next write is to be held as well.
    pub(super) holding: bool,
    /// Where nothing in the file leads, in order and apart.
    fresh: Vec<(u64, u64)>,
    parts: BTreeMap<u64, Part>,
    /// How many writes were held so far.
    writes: u64,
}

/// Which of the parts held.
#[derive(Clone, Copy)]
pub(crate) enum Which {
    All,
    /// Those that go where nothing in the file leads.
    Fresh,
    /// Those held for one dataset by itself.
    For(usize),
}

struct Part {
    /// Whether it goes after all others, and when it was written.
    order: (bool, u64),
    /// The dataset it is held for by itself.
    dataset: Option<usize>,
    bytes: Vec<u8>,
}

impl Held {
    pub(super) fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// One past the last byte held, 0 when there is none.
    pub(super) fn end(&self) -> u64 {
        let last = self.parts.last_key_value();
        last.map_or(0, |(at, part)| at + part.bytes.len() as u64)
    }

    /// Whether what the file has in `at .. end` is not to be told: some of it
    /// is held here, or the next write to it will be.
    pub(super) fn keeps(&self, at: u64, end: u64) -> bool {
        let last = self.parts.range(..end).next_back();
        self.holding || last.is_some_and(|(start, part)| start + part.bytes.len() as u64 > at)
    }

    /// Hold the writes from here on. Nothing in the file leads to any of
    /// `fresh`, parts of it in order and apart.
    pub(super) fn start(&mut self, fresh: Vec<(u64, u64)>) {
        self.holding = true;
        self.fresh = fresh;
    }

    /// Whether `at` is where nothing in the file leads.
    fn is_fresh(fresh: &[(u64, u64)], at: u64) -> bool {
        let next = fresh.partition_point(|&(_, end)| end <= at);
        fresh.get(next).is_some_and(|&(start, _)| start <= at)
    }

    /// Hold `data`, bound for `at`.
    pub(super) fn put(&mut self, at: u64, data: &[u8]) -> std::io::Result<()> {
        self.insert(None, false, at, data)
    }

    /// [`put`](Self::put) that goes after all others.
    pub(super) fn put_last(&mut self, at: u64, data: &[u8]) -> std::io::Result<()> {
        self.insert(None, true, at, data)
    }

    /// [`put`](Self::put), for [`drop_for`](Self::drop_for) to give up.
    pub(super) fn put_for(&mut self, dataset: usize, at: u64, data: &[u8]) -> std::io::Result<()> {
        self.insert(Some(dataset), false, at, data)
    }

    fn insert(
        &mut self,
        dataset: Option<usize>,
        last: bool,
        at: u64,
        data: &[u8],
    ) -> std::io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(data.len())?;
        bytes.extend_from_slice(data);
        self.cut(at, at + data.len() as u64)?;
        self.writes += 1;
        let part = Part {
            order: (last, self.writes),
            dataset,
            bytes,
        };
        self.parts.insert(at, part);
        Ok(())
    }

    /// Give up the part held for `dataset` at `at`, if there is one.
    pub(super) fn take_for(&mut self, dataset: usize, at: u64) -> bool {
        let part = self.parts.get(&at);
        let is = part.is_some_and(|part| part.dataset == Some(dataset));
        is && self.parts.remove(&at).is_some()
    }

    /// Give up what is held for `dataset`.
    pub(super) fn drop_for(&mut self, dataset: usize) {
        self.parts.retain(|_, part| part.dataset != Some(dataset));
    }

    /// Give up what is held of `at .. end`.
    #[inline]
    pub(super) fn cut(&mut self, at: u64, end: u64) -> std::io::Result<()> {
        match self.parts.is_empty() || at >= end {
            true => Ok(()),
            false => self.cut_parts(at, end),
        }
    }

    fn cut_parts(&mut self, at: u64, end: u64) -> std::io::Result<()> {
        self.split(at)?;
        self.split(end)?;
        while let Some((&start, _)) = self.parts.range(at..end).next() {
            self.parts.remove(&start);
        }
        Ok(())
    }

    /// Have no part reach across `at`.
    fn split(&mut self, at: u64) -> std::io::Result<()> {
        let Some((&start, part)) = self.parts.range_mut(..at).next_back() else {
            return Ok(());
        };
        let keep = (at - start) as usize;
        if keep >= part.bytes.len() {
            return Ok(());
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(part.bytes.len() - keep)?;
        bytes.extend_from_slice(&part.bytes[keep..]);
        part.bytes.truncate(keep);
        let rest = Part { bytes, ..*part };
        self.parts.insert(at, rest);
        Ok(())
    }

    fn is(fresh: &[(u64, u64)], which: Which, at: u64, part: &Part) -> bool {
        match which {
            Which::All => true,
            Which::Fresh => Self::is_fresh(fresh, at),
            Which::For(dataset) => part.dataset == Some(dataset),
        }
    }

    /// Hand the parts `which` names to `write`, in the order written, and
    /// whether each is of those that go last. They stay held: see
    /// [`written`](Self::written).
    pub(super) fn each(
        &mut self,
        which: Which,
        mut write: impl FnMut(u64, &[u8], bool) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        if let Which::Fresh = which {
            for i in 0..self.fresh.len() {
                let (start, end) = self.fresh[i];
                self.split(start)?;
                self.split(end)?;
            }
        }
        let mut parts: Vec<_> = self.parts.iter().collect();
        parts.retain(|&(&at, part)| Self::is(&self.fresh, which, at, part));
        parts.sort_unstable_by_key(|(&at, part)| (part.order, at));
        for (&at, part) in parts {
            write(at, &part.bytes, part.order.0)?;
        }
        Ok(())
    }

    /// The file has the parts [`each`](Self::each) went through.
    pub(super) fn written(&mut self, which: Which) {
        let fresh = &self.fresh;
        self.parts
            .retain(|&at, part| !Self::is(fresh, which, at, part));
    }

    /// As `Accum::lay_over`, for what is held.
    pub(super) fn lay_over(&self, at: u64, out: &mut [MaybeUninit<u8>], mut read: usize) -> usize {
        let end = at.saturating_add(out.len() as u64);
        let first = self.parts.range(..=at).next_back().map_or(at, |(&s, _)| s);
        for (&start, part) in self.parts.range(first..end) {
            let skip = at.saturating_sub(start) as usize;
            if skip >= part.bytes.len() {
                continue;
            }
            let to = start.saturating_sub(at) as usize;
            let n = (part.bytes.len() - skip).min(out.len() - to);
            if to > read {
                out[read..to].fill(MaybeUninit::new(0));
            }
            Byte::copy_in(&mut out[to..to + n], &part.bytes[skip..skip + n]);
            read = read.max(to + n);
        }
        read
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(held: &mut Held, which: Which) -> Vec<(u64, Vec<u8>)> {
        let mut got = Vec::new();
        held.each(which, |at, bytes, _| {
            got.push((at, bytes.to_vec()));
            Ok(())
        })
        .unwrap();
        got
    }

    fn over(held: &Held, at: u64, file: &[u8], len: usize) -> Vec<u8> {
        let mut out = vec![MaybeUninit::new(0xEE); len];
        let read = file.len().min(len);
        Byte::copy_in(&mut out[..read], &file[..read]);
        let n = held.lay_over(at, &mut out, read);
        out[..n]
            .iter()
            // SAFETY: every element was initialized above.
            .map(|b| unsafe { b.assume_init() })
            .collect()
    }

    #[test]
    fn a_later_write_takes_the_bytes_it_shares_and_the_rest_keeps_its_place() {
        let mut held = Held::default();
        held.put(10, &[1; 10]).unwrap();
        held.put(40, &[2; 4]).unwrap();
        held.put(13, &[3; 4]).unwrap();
        assert_eq!(
            parts(&mut held, Which::All),
            [
                (10, vec![1; 3]),
                (17, vec![1; 3]),
                (40, vec![2; 4]),
                (13, vec![3; 4]),
            ]
        );
        held.put(8, &[4; 40]).unwrap();
        assert_eq!(parts(&mut held, Which::All), [(8, vec![4; 40])]);
        assert_eq!(held.end(), 48);
        held.put_last(20, &[5; 2]).unwrap();
        held.put(60, &[6; 2]).unwrap();
        assert_eq!(
            parts(&mut held, Which::All),
            [
                (8, vec![4; 12]),
                (22, vec![4; 26]),
                (60, vec![6; 2]),
                (20, vec![5; 2]),
            ]
        );
    }

    #[test]
    fn a_part_partly_where_the_file_leads_is_written_in_two() {
        let mut held = Held::default();
        held.start(vec![(8, 10), (12, 20), (22, u64::MAX)]);
        held.put(20, &[2; 4]).unwrap();
        held.put(6, &[1; 8]).unwrap();
        assert_eq!(
            parts(&mut held, Which::Fresh),
            [(22, vec![2; 2]), (8, vec![1; 2]), (12, vec![1; 2])]
        );
        held.written(Which::Fresh);
        assert_eq!(
            parts(&mut held, Which::All),
            [(20, vec![2; 2]), (6, vec![1; 2]), (10, vec![1; 2])]
        );
        held.written(Which::All);
        assert!(held.is_empty());
        assert_eq!(held.end(), 0);
    }

    #[test]
    fn what_is_held_for_a_dataset_is_given_up_with_it() {
        let mut held = Held::default();
        held.put_for(1, 0, &[1; 12]).unwrap();
        held.put_for(2, 20, &[2; 4]).unwrap();
        held.put(4, &[3; 4]).unwrap();
        held.drop_for(1);
        assert_eq!(
            parts(&mut held, Which::All),
            [(20, vec![2; 4]), (4, vec![3; 4])]
        );
    }

    #[test]
    fn a_read_finds_what_is_held_over_what_the_file_has() {
        let mut held = Held::default();
        held.put(4, &[1; 4]).unwrap();
        held.put(12, &[2; 4]).unwrap();
        assert_eq!(
            over(&held, 0, &[9; 16], 16),
            [9, 9, 9, 9, 1, 1, 1, 1, 9, 9, 9, 9, 2, 2, 2, 2]
        );
        // The file ends inside the first part, and between the two.
        for len in [2, 6, 9] {
            let got = over(&held, 0, &[9; 16][..len], 16);
            let mut want = vec![9; len];
            want.resize(16, 0);
            want[4..8].fill(1);
            want[12..16].fill(2);
            assert_eq!(got, want, "file of {len} bytes");
        }
        assert_eq!(over(&held, 6, &[9; 3], 3), [1, 1, 9]);
        assert!(over(&held, 16, &[], 4).is_empty());
        assert_eq!(over(&held, 0, &[9; 2], 3), [9, 9]);
        held.cut(5, 14).unwrap();
        assert_eq!(
            over(&held, 4, &[], 12),
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2]
        );
    }
}
