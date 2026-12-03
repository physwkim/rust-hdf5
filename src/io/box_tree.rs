//! A static R-tree of inclusive boxes, packed sort-tile-recursive the way
//! `H5RT__bulk_load` (H5RT.c) packs a virtual dataset's mappings, for finding
//! which of many boxes meet a region without testing every one.

const NODE_SIZE: usize = 16;

/// One box to pack: `id` is what a search reports for it.
pub(crate) struct BoxEntry {
    id: usize,
    lo: Vec<u64>,
    hi: Vec<u64>,
    mid: Vec<u64>,
}

impl BoxEntry {
    /// `lo` and `hi` are the inclusive corners, `lo[d] <= hi[d]`.
    pub(crate) fn new(id: usize, lo: Vec<u64>, hi: Vec<u64>) -> Self {
        let mid = lo.iter().zip(&hi).map(|(l, h)| l + (h - l) / 2).collect();
        Self { id, lo, hi, mid }
    }
}

#[derive(Clone, Copy)]
enum Children {
    Nodes(usize, usize),
    Boxes(usize, usize),
}

pub(crate) struct BoxTree {
    rank: usize,
    /// Per node, its low corner then its high corner.
    node_bounds: Vec<u64>,
    nodes: Vec<Children>,
    /// The boxes in packed order, each node's boxes contiguous.
    ids: Vec<usize>,
    box_bounds: Vec<u64>,
}

impl BoxTree {
    pub(crate) fn new(rank: usize, mut entries: Vec<BoxEntry>) -> Self {
        let mut tree = Self {
            rank,
            node_bounds: Vec::new(),
            nodes: Vec::new(),
            ids: Vec::new(),
            box_bounds: Vec::new(),
        };
        if !entries.is_empty() {
            tree.alloc(1);
            tree.load(0, &mut entries, 0, None);
        }
        tree.ids = entries.iter().map(|e| e.id).collect();
        tree.box_bounds = entries
            .iter()
            .flat_map(|e| e.lo.iter().chain(&e.hi).copied())
            .collect();
        tree
    }

    fn alloc(&mut self, n: usize) -> usize {
        let first = self.nodes.len();
        self.nodes.resize(first + n, Children::Boxes(0, 0));
        self.node_bounds.resize((first + n) * 2 * self.rank, 0);
        first
    }

    fn load(&mut self, node: usize, entries: &mut [BoxEntry], at: usize, sorted: Option<usize>) {
        let r = self.rank;
        let b = &mut self.node_bounds[node * 2 * r..(node + 1) * 2 * r];
        b[..r].copy_from_slice(&entries[0].lo);
        b[r..].copy_from_slice(&entries[0].hi);
        for e in &entries[1..] {
            for d in 0..r {
                b[d] = b[d].min(e.lo[d]);
                b[r + d] = b[r + d].max(e.hi[d]);
            }
        }
        if entries.len() <= NODE_SIZE {
            self.nodes[node] = Children::Boxes(at, at + entries.len());
            return;
        }
        let dim = match sorted {
            Some(d) if d + 1 == r => d,
            Some(d) => d + 1,
            None => 0,
        };
        if sorted != Some(dim) {
            entries.sort_by_key(|e| e.mid[dim]);
        }
        let slab = entries.len().div_ceil(NODE_SIZE);
        let n = entries.len().div_ceil(slab);
        let first = self.alloc(n);
        self.nodes[node] = Children::Nodes(first, first + n);
        for (k, part) in entries.chunks_mut(slab).enumerate() {
            self.load(first + k, part, at + k * slab, Some(dim));
        }
    }

    /// Append to `out` the id of every box meeting the region of `counts`
    /// elements from `starts`, in no particular order.
    pub(crate) fn search(&self, starts: &[u64], counts: &[u64], out: &mut Vec<usize>) {
        if !self.nodes.is_empty() && self.meets(&self.node_bounds, 0, starts, counts) {
            self.visit(0, starts, counts, out);
        }
    }

    /// Whether box `i` of `bounds`, each box its low corner then its high
    /// one, meets the region of `counts` elements from `starts`.
    fn meets(&self, bounds: &[u64], i: usize, starts: &[u64], counts: &[u64]) -> bool {
        let r = self.rank;
        let (lo, hi) = bounds[i * 2 * r..(i + 1) * 2 * r].split_at(r);
        lo.iter()
            .zip(hi)
            .zip(starts.iter().zip(counts))
            .all(|((&l, &h), (&s, &c))| l < s + c && h >= s)
    }

    /// Visit node `n`, which meets the region, descending only into the
    /// children that meet it too, as `H5RT__search_recurse` does.
    fn visit(&self, n: usize, starts: &[u64], counts: &[u64], out: &mut Vec<usize>) {
        match self.nodes[n] {
            Children::Nodes(a, b) => {
                for c in a..b {
                    if self.meets(&self.node_bounds, c, starts, counts) {
                        self.visit(c, starts, counts, out);
                    }
                }
            }
            Children::Boxes(a, b) => out.extend(
                (a..b)
                    .filter(|&i| self.meets(&self.box_bounds, i, starts, counts))
                    .map(|i| self.ids[i]),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_search_finds_exactly_the_boxes_a_scan_finds() {
        for rank in 1..=3 {
            for n in [0, 1, 15, 16, 17, 50, 255, 256, 257, 1000] {
                let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (rank * 1000 + n) as u64;
                let mut next = |m: u64| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed % m
                };
                let boxes: Vec<(Vec<u64>, Vec<u64>)> = (0..n)
                    .map(|_| {
                        let lo: Vec<u64> = (0..rank).map(|_| next(100)).collect();
                        let hi = lo.iter().map(|l| l + next(10)).collect();
                        (lo, hi)
                    })
                    .collect();
                let tree = BoxTree::new(
                    rank,
                    boxes
                        .iter()
                        .enumerate()
                        .map(|(i, (lo, hi))| BoxEntry::new(i, lo.clone(), hi.clone()))
                        .collect(),
                );
                for _ in 0..200 {
                    let lo: Vec<u64> = (0..rank).map(|_| next(110)).collect();
                    let hi: Vec<u64> = lo.iter().map(|l| l + next(30)).collect();
                    let counts: Vec<u64> = lo.iter().zip(&hi).map(|(l, h)| h - l + 1).collect();
                    let mut got = Vec::new();
                    tree.search(&lo, &counts, &mut got);
                    got.sort_unstable();
                    let want: Vec<usize> = boxes
                        .iter()
                        .enumerate()
                        .filter(|(_, (l, h))| (0..rank).all(|d| l[d] <= hi[d] && h[d] >= lo[d]))
                        .map(|(i, _)| i)
                        .collect();
                    assert_eq!(got, want, "rank {rank}, {n} boxes, query {lo:?}..={hi:?}");
                }
            }
        }
    }

    #[test]
    fn boxes_touching_a_query_at_one_corner_meet_it() {
        let tree = BoxTree::new(
            2,
            vec![
                BoxEntry::new(7, vec![0, 0], vec![2, 2]),
                BoxEntry::new(8, vec![3, 3], vec![5, 5]),
            ],
        );
        let mut got = Vec::new();
        tree.search(&[2, 2], &[2, 2], &mut got);
        got.sort_unstable();
        assert_eq!(got, [7, 8]);
        got.clear();
        tree.search(&[0, 3], &[3, 7], &mut got);
        assert!(got.is_empty());
    }
}
