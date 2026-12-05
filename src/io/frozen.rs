//! Containers that only grow, and hand out borrows through `&self` for as
//! long as they live.
//!
//! A reader holds its catalog shared, yet a lookup may be the first to read
//! a group and must hand back borrows of what it read. So every value is put
//! in a cell that is never emptied or moved: chunks are allocated once and
//! never reallocated, and an entry is only ever added, never replaced, while
//! the container is shared.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Cells in chunk `k` are `FIRST << k`; [`CHUNKS`] chunks hold more entries
/// than an address space can.
const FIRST: usize = 4;
const CHUNKS: usize = 48;

/// The chunk cell `slot` sits in, and its place there.
fn locate(slot: usize) -> (usize, usize) {
    let k = (slot / FIRST + 1).ilog2() as usize;
    (k, slot - FIRST * ((1 << k) - 1))
}

type Chunks<T> = [OnceLock<Box<[OnceLock<T>]>>; CHUNKS];

/// Values by position, each set once. The chunk table is allocated at the
/// first push: a reader holds many of these, most of them empty, and moves
/// them as it is built.
///
/// A value is published by its own cell alone, so a position is only ever
/// learnt from the push that filled it; no count of filled cells is kept for
/// a reader to run ahead of.
pub(crate) struct Slots<T> {
    chunks: OnceLock<Box<Chunks<T>>>,
    /// The next position a push claims. Only its atomicity matters: it
    /// hands each push a position of its own.
    claimed: AtomicUsize,
}

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self {
            chunks: OnceLock::new(),
            claimed: AtomicUsize::new(0),
        }
    }
}

impl<T> Slots<T> {
    fn cell(&self, slot: usize) -> &OnceLock<T> {
        let (k, i) = locate(slot);
        let chunks = self
            .chunks
            .get_or_init(|| Box::new(std::array::from_fn(|_| OnceLock::new())));
        &chunks[k].get_or_init(|| (0..FIRST << k).map(|_| OnceLock::new()).collect())[i]
    }

    /// Puts `value` in the next cell; its position.
    pub(crate) fn push(&self, value: T) -> usize {
        let slot = self.claimed.fetch_add(1, Ordering::Relaxed);
        if self.cell(slot).set(value).is_err() {
            unreachable!("slot {slot} is handed out once");
        }
        slot
    }

    pub(crate) fn get(&self, slot: usize) -> Option<&T> {
        let (k, i) = locate(slot);
        self.chunks.get()?.get(k)?.get()?.get(i)?.get()
    }

    pub(crate) fn get_mut(&mut self, slot: usize) -> Option<&mut T> {
        let (k, i) = locate(slot);
        self.chunks
            .get_mut()?
            .get_mut(k)?
            .get_mut()?
            .get_mut(i)?
            .get_mut()
    }

    /// Every value, in position order.
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.chunks
            .get_mut()
            .into_iter()
            .flat_map(|chunks| chunks.iter_mut())
            .filter_map(OnceLock::get_mut)
            .flat_map(|chunk| chunk.iter_mut())
            .filter_map(OnceLock::get_mut)
    }

    pub(crate) fn into_values(self) -> impl Iterator<Item = T> {
        self.chunks
            .into_inner()
            .into_iter()
            .flat_map(|chunks| *chunks)
            .filter_map(OnceLock::into_inner)
            .flat_map(|chunk| {
                chunk
                    .into_vec()
                    .into_iter()
                    .filter_map(OnceLock::into_inner)
            })
    }
}

/// Every write leaves the index whole (a slot is filled before the index
/// names it), so a poisoned lock still guards a true index.
fn read<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|e| e.into_inner())
}

fn write<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(|e| e.into_inner())
}

/// A map by path that only grows while shared: what it was made with, held
/// by an `Arc` so a view built again shares it, and what was added since.
pub(crate) struct FrozenMap<V> {
    base: Arc<BTreeMap<String, V>>,
    index: RwLock<HashMap<String, usize>>,
    added: Slots<(String, V)>,
}

impl<V> Default for FrozenMap<V> {
    fn default() -> Self {
        Self::shared(Arc::default())
    }
}

impl<V> FromIterator<(String, V)> for FrozenMap<V> {
    fn from_iter<I: IntoIterator<Item = (String, V)>>(iter: I) -> Self {
        Self::shared(Arc::new(iter.into_iter().collect()))
    }
}

impl<V> FrozenMap<V> {
    pub(crate) fn shared(base: Arc<BTreeMap<String, V>>) -> Self {
        Self {
            base,
            index: RwLock::default(),
            added: Slots::default(),
        }
    }

    pub(crate) fn get_key_value(&self, key: &str) -> Option<(&str, &V)> {
        if let Some((k, v)) = self.base.get_key_value(key) {
            return Some((k, v));
        }
        let slot = *read(&self.index).get(key)?;
        self.added.get(slot).map(|(k, v)| (k.as_str(), v))
    }

    pub(crate) fn get(&self, key: &str) -> Option<&V> {
        self.get_key_value(key).map(|(_, v)| v)
    }

    pub(crate) fn contains_key(&self, key: &str) -> bool {
        self.base.contains_key(key) || read(&self.index).contains_key(key)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.base.is_empty() && read(&self.index).is_empty()
    }

    /// Adds `value` under `key` unless the map holds the key already; the
    /// value the map holds under it afterwards.
    pub(crate) fn insert(&self, key: String, value: V) -> &V {
        if let Some(held) = self.base.get(&key) {
            return held;
        }
        let slot = self.add(&mut write(&self.index), key, value);
        &self.added.get(slot).expect("an indexed slot is filled").1
    }

    /// Adds each entry the map does not hold yet.
    pub(crate) fn absorb(&self, entries: impl IntoIterator<Item = (String, V)>) {
        let mut entries = entries.into_iter().peekable();
        if entries.peek().is_none() {
            return;
        }
        let mut index = write(&self.index);
        for (key, value) in entries {
            if !self.base.contains_key(&key) {
                self.add(&mut index, key, value);
            }
        }
    }

    /// The slot `key` is indexed at, filled with `value` first if the index
    /// does not name it yet.
    fn add(&self, index: &mut HashMap<String, usize>, key: String, value: V) -> usize {
        match index.entry(key) {
            Entry::Occupied(held) => *held.get(),
            Entry::Vacant(slot) => {
                let at = self.added.push((slot.key().clone(), value));
                slot.insert(at);
                at
            }
        }
    }

    pub(crate) fn get_mut(&mut self, key: &str) -> Option<&mut V>
    where
        V: Clone,
    {
        if self.base.contains_key(key) {
            return Arc::make_mut(&mut self.base).get_mut(key);
        }
        let slot = *self
            .index
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)?;
        self.added.get_mut(slot).map(|(_, v)| v)
    }

    /// Puts `value` under `key`, replacing what the map held there.
    pub(crate) fn set(&mut self, key: String, value: V)
    where
        V: Clone,
    {
        match self.get_mut(&key) {
            Some(held) => *held = value,
            None => {
                self.insert(key, value);
            }
        }
    }

    /// [`set`](Self::set) for each entry.
    pub(crate) fn extend(&mut self, entries: impl IntoIterator<Item = (String, V)>)
    where
        V: Clone,
    {
        for (key, value) in entries {
            self.set(key, value);
        }
    }

    /// Every entry, by key.
    pub(crate) fn iter(&self) -> Vec<(&str, &V)> {
        let slots: Vec<usize> = read(&self.index).values().copied().collect();
        let mut out: Vec<(&str, &V)> = self
            .base
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .chain(
                slots
                    .into_iter()
                    .filter_map(|slot| self.added.get(slot))
                    .map(|(k, v)| (k.as_str(), v)),
            )
            .collect();
        out.sort_unstable_by(|a, b| a.0.cmp(b.0));
        out
    }

    /// Every key, in order.
    pub(crate) fn keys(&self) -> Vec<&str> {
        self.iter().into_iter().map(|(k, _)| k).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{locate, FrozenMap, Slots, FIRST};

    #[test]
    fn cells_tile_the_chunks_in_order() {
        let mut expect = (0, 0);
        for slot in 0..FIRST * 31 {
            assert_eq!(locate(slot), expect, "slot {slot}");
            expect.1 += 1;
            if expect.1 == FIRST << expect.0 {
                expect = (expect.0 + 1, 0);
            }
        }
    }

    #[test]
    fn a_borrow_outlives_later_inserts() {
        let map = FrozenMap::default();
        let first = map.insert("a".to_string(), 1);
        for i in 0..1000 {
            map.insert(format!("k{i}"), i);
        }
        assert_eq!(*first, 1);
        assert_eq!(map.insert("a".to_string(), 2), &1);
        assert_eq!(map.get("k999"), Some(&999));
        assert_eq!(map.keys().len(), 1001);
    }

    #[test]
    fn a_key_is_found_while_other_threads_grow_the_index() {
        let map = FrozenMap::default();
        std::thread::scope(|s| {
            for t in 0..4 {
                let map = &map;
                s.spawn(move || {
                    for i in 0..2000 {
                        let key = format!("{t}/{i}");
                        map.insert(key.clone(), i);
                        assert_eq!(map.get(&key), Some(&i));
                        assert_eq!(map.get(&format!("{t}/{}", i / 2)), Some(&(i / 2)));
                    }
                });
            }
        });
        assert_eq!(map.keys().len(), 8000);
    }

    #[test]
    fn slots_give_back_what_was_pushed() {
        let slots = Slots::default();
        let at: Vec<usize> = (0..100).map(|i| slots.push(i * 3)).collect();
        assert!(at
            .iter()
            .enumerate()
            .all(|(i, &s)| slots.get(s) == Some(&(i * 3))));
        assert_eq!(slots.into_values().collect::<Vec<_>>().len(), 100);
    }
}
