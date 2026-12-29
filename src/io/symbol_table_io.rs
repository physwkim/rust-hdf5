//! Reading and rewriting the link storage of a version-0/1 (symbol-table)
//! group.
//!
//! A classic group keeps no link messages in its object header at all: the
//! header carries a Symbol Table message naming a version-1 B-tree and a local
//! heap, the B-tree indexes fixed-size symbol table nodes (SNODs) holding one
//! entry per link, and the heap holds the names those entries point at. This
//! module is the single owner of that triple on the write side.
//!
//! It rebuilds rather than inserts. `H5G__stab_insert` adds one entry to a
//! live tree and splits nodes as they fill (`H5B__insert_helper`,
//! `H5G__node_insert`); this writer already re-derives a group's whole link
//! set at close, so it lays a fresh heap and a fresh tree over that set and
//! frees the old ones. The result is a structure with the same invariants —
//! entries sorted by name inside each node, a node's key range `(left,
//! right]`, the empty string at heap offset 0 — reached by bulk load instead
//! of by splitting. That is also what removes the node-split boundary: a
//! rebuild fills as many SNODs and as many tree levels as the link count
//! needs, where incremental insertion would have to split to get there.

use std::cmp::Ordering;

use crate::format::alloc::{copied, resize};
use crate::format::btree_v1::{check_child_level, BTreeV1Node};
use crate::format::free_space::FreeSpaceClass;
use crate::format::local_heap::{
    check_free_list, local_heap_get_bytes, local_heap_header_size, local_heap_offset_into,
    LocalHeapHeader, LocalHeapImage, LOCAL_HEAP_FREE_NULL,
};
use crate::format::superblock::{SymbolTableCache, SymbolTableEntry};
use crate::format::symbol_table::SymbolTableNode;
use crate::format::{FormatContext, FormatError, FormatResult, WalkedBlocks, UNDEF_ADDR};
use crate::io::allocator::FileAllocator;
use crate::io::file_handle::FileHandle;
use crate::io::{FileMeta, IoError, IoResult};

/// The two structures one symbol-table group's links live in, as its Symbol
/// Table message (and, for the root group, the superblock's symbol table
/// entry) names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stab {
    pub btree_addr: u64,
    pub heap_addr: u64,
}

impl Stab {
    /// The Symbol Table message body (`H5O__stab_encode`): the two addresses,
    /// nothing else.
    pub(crate) fn encode(&self, ctx: &FormatContext) -> Vec<u8> {
        let sa = ctx.sizeof_addr as usize;
        let mut buf = Vec::with_capacity(2 * sa);
        buf.extend_from_slice(&self.btree_addr.to_le_bytes()[..sa]);
        buf.extend_from_slice(&self.heap_addr.to_le_bytes()[..sa]);
        buf
    }

    /// Decode a Symbol Table message body.
    pub(crate) fn decode(data: &[u8], ctx: &FormatContext) -> Option<Self> {
        let sa = ctx.sizeof_addr as usize;
        if data.len() < 2 * sa {
            return None;
        }
        Some(Self {
            btree_addr: crate::format::bytes::read_le_addr(data, sa),
            heap_addr: crate::format::bytes::read_le_addr(&data[sa..], sa),
        })
    }
}

/// What one symbol table entry names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StabTarget {
    /// A hard link. `cached` is the target's own symbol table when it has one:
    /// `H5G__link_to_ent` reads the target header's Symbol Table message and
    /// caches it in the scratch pad, and caches nothing when there is none.
    Hard { addr: u64, cached: Option<Stab> },
    /// A soft link (`H5G_CACHED_SLINK`), whose value string lives in this
    /// group's own local heap rather than in the entry.
    Soft { value: Vec<u8> },
}

/// One link of a symbol-table group, its name and a soft link's value as
/// the heap's bytes (`H5G__ent_to_link`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StabLink {
    pub name: Vec<u8>,
    pub target: StabTarget,
}

/// The file blocks one symbol table occupies besides the two its Symbol Table
/// message names, the B-tree's root node and the heap's prefix: what a rewrite
/// lands over, or a delete frees.
///
/// Collected while reading rather than re-derived afterwards: the SNOD and
/// tree-node counts are properties of the tree that was there, and a rewrite
/// that guessed them would either strand blocks or free blocks it still uses.
#[derive(Debug, Default, Clone)]
pub(crate) struct StabExtents {
    /// The heap's data block, `(address, size)`.
    pub heap_data: (u64, u64),
    /// The B-tree's nodes below its root.
    pub nodes: Vec<u64>,
    /// The symbol table nodes, in key order.
    pub snods: Vec<u64>,
}

/// One symbol-table group's links, and the storage they came out of.
#[derive(Debug)]
pub(crate) struct StabContents {
    pub stab: Stab,
    pub links: Vec<StabLink>,
    pub extents: StabExtents,
}

impl StabContents {
    /// The cache the entry naming `addr` as `name` holds, when this table has
    /// one: libhdf5 fills a scratch pad as it inserts the entry
    /// (`H5G__link_to_ent`) and never revisits it.
    pub(crate) fn cache_of(&self, name: &[u8], addr: u64) -> Option<Option<Stab>> {
        self.links.iter().find_map(|l| match l.target {
            StabTarget::Hard { addr: at, cached } if l.name == name && at == addr => Some(cached),
            _ => None,
        })
    }
}

/// The local heap at `addr` and its data block, loaded as libhdf5 loads
/// one: up to `H5HL_SPEC_READ_SIZE` bytes, then its prefix and, when the
/// data block follows the prefix, the block as part of the same load
/// (`H5HL__cache_prefix_get_final_load_size`, H5HLcache.c:354-385).
pub(crate) fn load_local_heap(
    handle: &FileHandle,
    ctx: &FormatContext,
    addr: u64,
) -> IoResult<(LocalHeapHeader, Vec<u8>)> {
    const H5HL_SPEC_READ_SIZE: usize = 512;
    let sa = ctx.sizeof_addr as usize;
    let ss = ctx.sizeof_size as usize;
    let prefix = local_heap_header_size(sa, ss);
    let joined = |h: &LocalHeapHeader| {
        (h.data_size > 0 && addr.checked_add(prefix as u64) == Some(h.data_addr))
            .then(|| usize::try_from(h.data_size).map_or(usize::MAX, |n| prefix.saturating_add(n)))
    };
    let image =
        handle.load_speculative(
            addr,
            H5HL_SPEC_READ_SIZE,
            |b| match LocalHeapHeader::decode(b, sa, ss) {
                Ok(h) => joined(&h).unwrap_or(prefix),
                Err(_) => b.len(),
            },
        )?;
    let header = LocalHeapHeader::decode(&image, sa, ss)?;
    let data = match joined(&header) {
        Some(end) => copied(&image[prefix..end])?,
        None => handle.read_at(header.data_addr, header.data_size)?,
    };
    check_free_list(header.free_list_offset, &data, ss)?;
    Ok((header, data))
}

/// Read every link a symbol-table group holds, and the blocks its storage
/// occupies, or why the group cannot be modelled as that list of links:
/// some part of it does not read, or a search of its B-tree does not find
/// one of them, so a lookup of that name would not find what a listing names.
///
/// A scratch pad's cached symbol table comes back attached to its link and
/// goes back out unchanged by [`write_stab`], which is correct for a child the
/// writer leaves alone. A caller that rewrites a child group's own storage owns
/// updating that cache, so it never disagrees with the group's header.
pub(crate) fn read_stab(
    handle: &FileHandle,
    meta: &FileMeta,
    stab: Stab,
) -> Result<StabContents, String> {
    let (heap_hdr, heap_data) =
        load_local_heap(handle, &meta.ctx, stab.heap_addr).map_err(|e| e.to_string())?;
    let tree =
        StabTree::read(handle, meta, stab.btree_addr, heap_data).map_err(|e| e.to_string())?;
    if let Some(why) = tree.why() {
        return Err(why);
    }
    let mut out = StabContents {
        stab,
        links: Vec::new(),
        extents: StabExtents {
            heap_data: (heap_hdr.data_addr, heap_hdr.data_size),
            nodes: tree.nodes(),
            snods: Vec::new(),
        },
    };
    for leaf in tree.leaves().into_iter().flatten() {
        out.extents.snods.push(leaf.addr);
        for (i, entry) in leaf.entries.iter().enumerate() {
            let (name, value) = entry_link(tree.heap(), entry)?;
            if !tree.finds(leaf, i, name) {
                return Err(format!(
                    "a search of its B-tree does not find the link '{}'",
                    name.escape_ascii()
                ));
            }
            let target = match value {
                Some(value) => StabTarget::Soft {
                    value: value.to_vec(),
                },
                None => StabTarget::Hard {
                    addr: entry.obj_header_addr,
                    cached: match entry.cache {
                        SymbolTableCache::SymbolTable {
                            btree_addr,
                            heap_addr,
                        } => Some(Stab {
                            btree_addr,
                            heap_addr,
                        }),
                        _ => None,
                    },
                },
            };
            out.links.push(StabLink {
                name: name.to_vec(),
                target,
            });
        }
    }
    Ok(out)
}

/// A symbol-table group's B-tree as libhdf5 meets it: the local heap's data
/// block, which every key and name is an offset into, and each node with
/// every child that read or why it did not. A listing walks every child
/// (`H5B_iterate`); a lookup searches by the keys (`H5B_find`), and so
/// meets only what its search leads to.
pub(crate) struct StabTree {
    heap: Vec<u8>,
    root: StabNode,
}

struct StabNode {
    addr: u64,
    /// One more than there are children: child `i` holds the names in
    /// `(keys[i], keys[i + 1]]`, each key a heap offset.
    keys: Vec<u64>,
    children: Vec<Result<StabChild, String>>,
}

enum StabChild {
    Node(StabNode),
    Leaf(StabLeaf),
}

/// One symbol-table node (SNOD) of a [`StabTree`].
pub(crate) struct StabLeaf {
    pub addr: u64,
    pub entries: Vec<SymbolTableEntry>,
}

impl StabTree {
    /// Read the B-tree at `btree_addr`, whose keys and names are offsets into
    /// `heap`. Only the root not reading fails: a lookup and a listing both
    /// read it first, and each child only when they reach it.
    pub(crate) fn read(
        handle: &FileHandle,
        meta: &FileMeta,
        btree_addr: u64,
        heap: Vec<u8>,
    ) -> IoResult<Self> {
        let root = StabNode::read(handle, meta, btree_addr, None, &mut WalkedBlocks::default())?;
        Ok(Self { heap, root })
    }

    /// The local heap's data block.
    pub(crate) fn heap(&self) -> &[u8] {
        &self.heap
    }

    /// Each symbol-table node in the order a listing walks them, or why one
    /// did not read.
    pub(crate) fn leaves(&self) -> Vec<Result<&StabLeaf, &str>> {
        let mut out = Vec::new();
        self.root.leaves(&mut out);
        out
    }

    /// The B-tree's nodes below its root, in walk order.
    fn nodes(&self) -> Vec<u64> {
        let mut out = Vec::new();
        self.root.nodes(&mut out);
        out
    }

    /// Why a listing fails, at the first part `H5G__node_iterate` meets that
    /// does not read: a child, or an entry that stands for no link
    /// (H5Gnode.c:925-934 at eeba6ab8).
    pub(crate) fn why(&self) -> Option<String> {
        self.leaves().into_iter().find_map(|leaf| match leaf {
            Err(why) => Some(why.to_string()),
            Ok(leaf) => leaf
                .entries
                .iter()
                .find_map(|e| entry_link(&self.heap, e).err()),
        })
    }

    /// The entry a lookup of `name` finds, as `H5G__stab_lookup` searches
    /// (H5Gstab.c:822-826 at eeba6ab8): down the B-tree as `H5B_find` goes,
    /// then within the symbol-table node it reaches. `None` when it finds
    /// none; why it fails where it reaches a part that does not read.
    pub(crate) fn lookup(&self, name: &[u8]) -> Result<Option<(&StabLeaf, usize)>, String> {
        let Some(leaf) = self.root.find(&self.heap, name).map_err(str::to_string)? else {
            return Ok(None);
        };
        Ok(leaf.search(&self.heap, name)?.map(|i| (leaf, i)))
    }

    /// Whether a lookup of `name`, the name of `leaf`'s entry `index`, finds
    /// that entry.
    pub(crate) fn finds(&self, leaf: &StabLeaf, index: usize, name: &[u8]) -> bool {
        matches!(self.lookup(name), Ok(Some((at, i))) if std::ptr::eq(at, leaf) && i == index)
    }
}

/// The entry a lookup of `name` finds in the B-tree at `btree_addr`, whose
/// keys and names are offsets into `heap`: [`StabTree::lookup`] reading only
/// the nodes its search passes through, as `H5B_find` reads no other.
pub(crate) fn find_entry(
    handle: &FileHandle,
    meta: &FileMeta,
    btree_addr: u64,
    heap: &[u8],
    name: &[u8],
) -> Result<Option<SymbolTableEntry>, String> {
    let mut walked = WalkedBlocks::default();
    let (mut addr, mut expected) = (btree_addr, None);
    loop {
        let node = StabNode::read_one(handle, meta, addr, expected, &mut walked)
            .map_err(|e| e.to_string())?;
        let Some(idx) = child_for(heap, &node.keys, node.children.len(), name) else {
            return Ok(None);
        };
        let child = node.children[idx];
        if node.level > 0 {
            (addr, expected) = (child, Some(node.level - 1));
            continue;
        }
        let leaf = StabLeaf::read(handle, meta, child, &mut walked).map_err(|e| e.to_string())?;
        return Ok(leaf.search(heap, name)?.map(|i| leaf.entries[i].clone()));
    }
}

/// `H5B_find_helper`'s bisection (H5B.c:356-395 at eeba6ab8): the child of
/// `nchildren` whose key range `H5G__node_cmp3` puts `name` in, `None` when
/// the halving ends on none.
fn child_for(heap: &[u8], keys: &[u64], nchildren: usize, name: &[u8]) -> Option<usize> {
    let (mut lt, mut rt) = (0, nchildren);
    let (mut idx, mut cmp) = (0, Ordering::Greater);
    while lt < rt && cmp != Ordering::Equal {
        idx = (lt + rt) / 2;
        cmp = cmp3(heap, keys[idx], name, keys[idx + 1]);
        if cmp == Ordering::Less {
            rt = idx;
        } else {
            lt = idx + 1;
        }
    }
    (cmp == Ordering::Equal).then_some(idx)
}

impl StabNode {
    /// Read the node at `addr` and everything below it; `expected` is its
    /// level as its parent puts it, `None` at the root.
    fn read(
        handle: &FileHandle,
        meta: &FileMeta,
        addr: u64,
        expected: Option<u8>,
        walked: &mut WalkedBlocks,
    ) -> IoResult<Self> {
        let node = Self::read_one(handle, meta, addr, expected, walked)?;
        let children = node
            .children
            .iter()
            .map(|&child| {
                if node.level == 0 {
                    StabLeaf::read(handle, meta, child, walked).map(StabChild::Leaf)
                } else {
                    Self::read(handle, meta, child, Some(node.level - 1), walked)
                        .map(StabChild::Node)
                }
                .map_err(|e| e.to_string())
            })
            .collect();
        Ok(Self {
            addr,
            keys: node.keys,
            children,
        })
    }

    /// Read the node at `addr` alone; `expected` is its level as its parent
    /// puts it, `None` at the root.
    fn read_one(
        handle: &FileHandle,
        meta: &FileMeta,
        addr: u64,
        expected: Option<u8>,
        walked: &mut WalkedBlocks,
    ) -> IoResult<BTreeV1Node> {
        let sa = meta.ctx.sizeof_addr as usize;
        let ss = meta.ctx.sizeof_size as usize;
        // A v1 B-tree node is a fixed-size record whose length follows from
        // the file's K values; reading exactly that much also bounds what a
        // corrupt address can pull in.
        let node_size = meta.btree.snode_btree_node_size(sa, ss);
        let buf = handle.read_at(addr, node_size as u64)?;
        let node = BTreeV1Node::decode(&buf, sa, ss, meta.btree.snode_max_entries())?;
        check_child_level(node.level, expected)?;
        walked.enter(addr, "symbol table B-tree node")?;
        Ok(node)
    }

    fn leaves<'t>(&'t self, out: &mut Vec<Result<&'t StabLeaf, &'t str>>) {
        for child in &self.children {
            match child {
                Ok(StabChild::Node(node)) => node.leaves(out),
                Ok(StabChild::Leaf(leaf)) => out.push(Ok(leaf)),
                Err(why) => out.push(Err(why)),
            }
        }
    }

    fn nodes(&self, out: &mut Vec<u64>) {
        for child in &self.children {
            if let Ok(StabChild::Node(node)) = child {
                out.push(node.addr);
                node.nodes(out);
            }
        }
    }

    /// `H5B_find_helper` (H5B.c:356-395 at eeba6ab8): the child
    /// [`child_for`] picks; `None` when it picks none.
    fn find<'t>(&'t self, heap: &[u8], name: &[u8]) -> Result<Option<&'t StabLeaf>, &'t str> {
        let Some(idx) = child_for(heap, &self.keys, self.children.len(), name) else {
            return Ok(None);
        };
        match &self.children[idx] {
            Ok(StabChild::Node(node)) => node.find(heap, name),
            Ok(StabChild::Leaf(leaf)) => Ok(Some(leaf)),
            Err(why) => Err(why),
        }
    }
}

impl StabLeaf {
    fn read(
        handle: &FileHandle,
        meta: &FileMeta,
        addr: u64,
        walked: &mut WalkedBlocks,
    ) -> IoResult<Self> {
        let sa = meta.ctx.sizeof_addr as usize;
        let ss = meta.ctx.sizeof_size as usize;
        walked.enter(addr, "symbol table node")?;
        // A symbol-table node is a fixed-size record sized by `sym_leaf_k`,
        // which the superblock extension may have overridden.
        let size = meta.btree.symbol_table_node_size(sa, ss);
        let buf = handle.read_at(addr, size as u64)?;
        let snod = SymbolTableNode::decode(&buf, sa, ss, meta.btree.sym_leaf_max_entries())?;
        Ok(Self {
            addr,
            entries: snod.entries,
        })
    }

    /// `H5G__node_found`'s binary search for `name` (H5Gnode.c:476-490 at
    /// eeba6ab8), which compares the bytes of each name it probes, and the
    /// link the entry it finds stands for ([`entry_link`]): the index it
    /// finds, `None` when it finds none, or why it fails, at an entry whose
    /// name lies past the heap or at an entry found that stands for no link.
    fn search(&self, heap: &[u8], name: &[u8]) -> Result<Option<usize>, String> {
        let (mut lt, mut rt) = (0, self.entries.len());
        while lt < rt {
            let idx = (lt + rt) / 2;
            let entry = &self.entries[idx];
            match strncmp_at(heap, entry.name_offset, name).map_err(|e| e.to_string())? {
                Ordering::Less => rt = idx,
                Ordering::Greater => lt = idx + 1,
                Ordering::Equal => {
                    entry_link(heap, entry)?;
                    return Ok(Some(idx));
                }
            }
        }
        Ok(None)
    }
}

/// The link a symbol-table entry stands for, as `H5G__ent_to_link` makes it
/// (H5Gent.c:378-394 at eeba6ab8): its name and, for a soft link, its value,
/// as bytes; or why it stands for none, a name or value past the heap or an
/// empty name.
pub(crate) fn entry_link<'h>(
    heap: &'h [u8],
    entry: &SymbolTableEntry,
) -> Result<(&'h [u8], Option<&'h [u8]>), String> {
    let name = local_heap_get_bytes(heap, entry.name_offset).map_err(|e| e.to_string())?;
    if name.is_empty() {
        return Err("a symbol table entry's name is empty, which names no link".into());
    }
    let value = match entry.cache {
        SymbolTableCache::SoftLink { value_offset } => {
            Some(local_heap_get_bytes(heap, value_offset as u64).map_err(|e| e.to_string())?)
        }
        _ => None,
    };
    Ok((name, value))
}

/// `H5G__node_cmp3` (H5Gnode.c:397-427 at eeba6ab8): `Less` when `name` is
/// at or before the key at `lt`, `Greater` when it is past the key at `rt`,
/// `Equal` between. A key past the heap does not read
/// (`H5HL_offset_into`, H5HL.c:391), which `H5B_find_helper` takes as
/// `Less`.
fn cmp3(heap: &[u8], lt: u64, name: &[u8], rt: u64) -> Ordering {
    match strncmp_at(heap, lt, name) {
        Ok(Ordering::Greater) => match strncmp_at(heap, rt, name) {
            Ok(Ordering::Greater) => Ordering::Greater,
            Ok(_) => Ordering::Equal,
            Err(_) => Ordering::Less,
        },
        _ => Ordering::Less,
    }
}

/// `strncmp(name, heap + offset, heap.len() - offset)`, or why the offset
/// does not read.
fn strncmp_at(heap: &[u8], offset: u64, name: &[u8]) -> FormatResult<Ordering> {
    for (i, &k) in local_heap_offset_into(heap, offset)?.iter().enumerate() {
        let n = name.get(i).copied().unwrap_or(0);
        if n != k || n == 0 {
            return Ok(n.cmp(&k));
        }
    }
    Ok(Ordering::Equal)
}

/// Lay out and write a symbol table holding exactly `links`: a fresh one, or
/// one `over` the table it replaces.
///
/// The order of `links` is the order their names go into the heap — creation
/// order, as libhdf5's incremental inserts leave it — while the entries
/// themselves are sorted by name, which is the order the B-tree search
/// requires (`H5G__node_insert`'s binary search, `strcmp` on the heap
/// strings). Duplicate names are refused: two entries of one name is a state
/// `H5G__node_insert` explicitly errors on, and it would make one of the two
/// links unreachable.
///
/// A replacement keeps the two addresses the Symbol Table message names, as
/// `H5G__stab_insert` and `H5G__stab_remove` (H5Gstab.c:278, :310 at
/// eeba6ab8) change a table in place: the root node stays where it is when
/// the tree grows (`H5B_insert`) and so does the heap's prefix
/// (`H5HL__dblk_realloc`), so neither the group's header nor an entry caching
/// the table goes stale. Its other blocks are reused, the allocator making up
/// the difference either way.
pub(crate) fn write_stab(
    handle: &FileHandle,
    allocator: &FileAllocator,
    meta: &FileMeta,
    links: &[StabLink],
    over: Option<&StabContents>,
) -> IoResult<StabContents> {
    let sa = meta.ctx.sizeof_addr as usize;
    let ss = meta.ctx.sizeof_size as usize;
    let cfg = &meta.btree;

    let mut heap = LocalHeapImage::with_empty_string();
    let mut entries: Vec<SymbolTableEntry> = Vec::with_capacity(links.len());
    let mut names: Vec<&[u8]> = Vec::with_capacity(links.len());
    let terminated = |bytes: &[u8]| [bytes, &[0]].concat();
    for link in links {
        let name_offset = heap.insert(&terminated(&link.name));
        let (obj_header_addr, cache) = match &link.target {
            StabTarget::Hard { addr, cached } => (
                *addr,
                match cached {
                    Some(s) => SymbolTableCache::SymbolTable {
                        btree_addr: s.btree_addr,
                        heap_addr: s.heap_addr,
                    },
                    None => SymbolTableCache::Nothing,
                },
            ),
            StabTarget::Soft { value } => {
                let value_offset = heap.insert(&terminated(value));
                let Ok(value_offset) = u32::try_from(value_offset) else {
                    return Err(IoError::Format(FormatError::InvalidData(format!(
                        "the soft link '{}' lands at heap offset {value_offset}, past the \
                         4-byte offset a symbol table entry's scratch pad can hold",
                        link.name.escape_ascii()
                    ))));
                };
                (UNDEF_ADDR, SymbolTableCache::SoftLink { value_offset })
            }
        };
        names.push(&link.name);
        entries.push(SymbolTableEntry {
            name_offset,
            obj_header_addr,
            cache,
        });
    }

    // Sort by name, carrying each entry with its name. `sort_by` is stable, so
    // a duplicate pair stays adjacent and the check below sees it.
    let mut ordered: Vec<(&[u8], SymbolTableEntry)> = names.into_iter().zip(entries).collect();
    ordered.sort_by(|a, b| a.0.cmp(b.0));
    if let Some(w) = ordered.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(IoError::InvalidState(format!(
            "a symbol-table group cannot hold two links named '{}'",
            w[0].0.escape_ascii()
        )));
    }

    let snod_size = cfg.symbol_table_node_size(sa, ss);
    let node_size = cfg.snode_btree_node_size(sa, ss);
    let leaf_capacity = cfg.sym_leaf_max_entries() as usize;
    let node_capacity = cfg.snode_max_entries() as usize;
    let mut blocks = StabBlocks::new(handle, allocator, over);

    // The heap comes first so the tree's keys can name offsets in it.
    let mut heap_bytes = copied(heap.as_bytes())?;
    let heap_addr = blocks.heap_prefix(local_heap_header_size(sa, ss) as u64);
    let (heap_data_addr, heap_data_size) = blocks.heap_data(heap_bytes.len() as u64);
    // A rebuilt heap holds its objects from the start; whatever its block has
    // past them is one free block at the end, when it is big enough to be one
    // (`H5HL_SIZEOF_FREE`), and otherwise space no list names, as libhdf5
    // leaves a remainder too small to describe.
    let used = heap_bytes.len() as u64;
    resize(
        &mut heap_bytes,
        crate::format::bytes::to_usize(heap_data_size)?,
        0,
    )?;
    let free_list_offset = if heap_data_size - used >= 2 * ss as u64 {
        let at = used as usize;
        heap_bytes[at..at + ss].copy_from_slice(&LOCAL_HEAP_FREE_NULL.to_le_bytes()[..ss]);
        heap_bytes[at + ss..at + 2 * ss]
            .copy_from_slice(&(heap_data_size - used).to_le_bytes()[..ss]);
        used
    } else {
        LOCAL_HEAP_FREE_NULL
    };
    let heap_hdr = LocalHeapHeader {
        data_size: heap_data_size,
        free_list_offset,
        data_addr: heap_data_addr,
    };

    // Leaves: entries packed into SNODs, each carrying the heap offset of its
    // last (greatest) name as the right bound of its key range.
    let mut pending: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut level: Vec<(u64, u64)> = Vec::new(); // (address, right-bound key)
    let mut extents = StabExtents {
        heap_data: (heap_data_addr, heap_data_size),
        ..StabExtents::default()
    };
    for chunk in ordered.chunks(leaf_capacity.max(1)) {
        let node = SymbolTableNode {
            entries: chunk.iter().map(|(_, e)| e.clone()).collect(),
        };
        let addr = blocks.snod(snod_size as u64);
        pending.push((addr, node.encode(snod_size, sa, ss)?));
        level.push((addr, chunk[chunk.len() - 1].1.name_offset));
        extents.snods.push(addr);
    }

    // Tree levels, bottom up. An empty group still gets a root node with no
    // children: `H5B_create` makes one when the group is created, before any
    // link exists, so the Symbol Table message always names a real tree.
    let mut tree_level: u8 = 0;
    let root_addr = loop {
        let groups: Vec<Vec<(u64, u64)>> = if level.is_empty() {
            vec![Vec::new()]
        } else {
            level
                .chunks(node_capacity.max(1))
                .map(<[(u64, u64)]>::to_vec)
                .collect()
        };
        // Every address on this level has to exist before any node on it is
        // encoded: each node stores both its siblings' addresses. A level of
        // one node is the root.
        let addrs: Vec<u64> = if groups.len() == 1 {
            vec![blocks.root(node_size as u64)]
        } else {
            let addrs: Vec<u64> = groups
                .iter()
                .map(|_| blocks.node(node_size as u64))
                .collect();
            extents.nodes.extend(&addrs);
            addrs
        };
        let mut next: Vec<(u64, u64)> = Vec::with_capacity(groups.len());
        for (i, group) in groups.iter().enumerate() {
            // Heap offset 0 is the empty string, which sorts below every link
            // name, so the leftmost node's range is open at the bottom; every
            // other node starts where its left sibling stopped.
            let left_bound = if i == 0 {
                0
            } else {
                groups[i - 1].last().map_or(0, |&(_, r)| r)
            };
            let mut keys = Vec::with_capacity(group.len() + 1);
            keys.push(left_bound);
            keys.extend(group.iter().map(|&(_, right)| right));
            let node = BTreeV1Node {
                node_type: 0,
                level: tree_level,
                entries_used: group.len() as u16,
                left_sibling: if i == 0 { UNDEF_ADDR } else { addrs[i - 1] },
                right_sibling: if i + 1 == groups.len() {
                    UNDEF_ADDR
                } else {
                    addrs[i + 1]
                },
                keys,
                children: group.iter().map(|&(a, _)| a).collect(),
            };
            pending.push((addrs[i], node.encode(node_size, sa, ss)?));
            next.push((addrs[i], group.last().map_or(0, |&(_, right)| right)));
        }
        if next.len() == 1 {
            break addrs[0];
        }
        level = next;
        tree_level += 1;
    };
    blocks.release_unused(snod_size as u64, node_size as u64);

    handle.write_at(heap_addr, &heap_hdr.encode(sa, ss))?;
    handle.write_at(heap_data_addr, &heap_bytes)?;
    for (addr, bytes) in pending {
        handle.write_at(addr, &bytes)?;
    }

    Ok(StabContents {
        stab: Stab {
            btree_addr: root_addr,
            heap_addr,
        },
        links: links.to_vec(),
        extents,
    })
}

/// Where one [`write_stab`] puts each block: in the block of the same kind
/// the table it replaces held, while there is one, and from the allocator
/// past that.
struct StabBlocks<'a> {
    handle: &'a FileHandle,
    allocator: &'a FileAllocator,
    over: Option<(Stab, (u64, u64))>,
    nodes: std::vec::IntoIter<u64>,
    snods: std::vec::IntoIter<u64>,
}

impl<'a> StabBlocks<'a> {
    fn new(
        handle: &'a FileHandle,
        allocator: &'a FileAllocator,
        over: Option<&StabContents>,
    ) -> Self {
        let (nodes, snods) = over.map_or_else(Default::default, |o| {
            (o.extents.nodes.clone(), o.extents.snods.clone())
        });
        Self {
            handle,
            allocator,
            over: over.map(|o| (o.stab, o.extents.heap_data)),
            nodes: nodes.into_iter(),
            snods: snods.into_iter(),
        }
    }

    fn fresh(&self, size: u64) -> u64 {
        self.allocator.allocate(size, FreeSpaceClass::Metadata)
    }

    fn heap_prefix(&self, size: u64) -> u64 {
        self.over
            .map_or_else(|| self.fresh(size), |(s, _)| s.heap_addr)
    }

    /// The data block for `used` bytes of heap: exactly that many in a fresh
    /// table. A replacement keeps its block while the objects fit and grows
    /// it as `H5HL_insert` (H5HL.c:596-645 at eeba6ab8) does, doubling, in
    /// place when the space after it is free and moved otherwise.
    fn heap_data(&self, used: u64) -> (u64, u64) {
        let Some((_, (addr, size))) = self.over else {
            return (self.fresh(used), used);
        };
        if used <= size {
            return (addr, size);
        }
        let mut grown = size;
        while grown < used {
            grown += grown.max(used - grown);
        }
        if self
            .allocator
            .try_extend(addr, size, grown - size, FreeSpaceClass::Metadata)
        {
            return (addr, grown);
        }
        self.release(addr, size);
        (self.fresh(grown), grown)
    }

    fn root(&self, size: u64) -> u64 {
        self.over
            .map_or_else(|| self.fresh(size), |(s, _)| s.btree_addr)
    }

    fn node(&mut self, size: u64) -> u64 {
        self.nodes.next().unwrap_or_else(|| self.fresh(size))
    }

    fn snod(&mut self, size: u64) -> u64 {
        self.snods.next().unwrap_or_else(|| self.fresh(size))
    }

    fn release(&self, addr: u64, size: u64) {
        let class = FreeSpaceClass::Metadata;
        self.allocator.release(self.handle, addr, size, size, class);
    }

    /// Free the replaced table's blocks the new one did not need.
    fn release_unused(mut self, snod_size: u64, node_size: u64) {
        while let Some(addr) = self.snods.next() {
            self.release(addr, snod_size);
        }
        while let Some(addr) = self.nodes.next() {
            self.release(addr, node_size);
        }
    }
}

/// The blocks a symbol table occupies, which `H5G__stab_delete` frees with a
/// deleted group: its B-tree and heap.
///
/// Metadata throughout: the version-1 B-tree is `H5FD_MEM_BTREE` and the name
/// heap `H5FD_MEM_LHEAP` (H5B.c, H5HL.c:123), both of which
/// `H5FD_FLMAP_DICHOTOMY` sends to `H5FD_MEM_SUPER`.
pub(crate) fn stab_blocks(
    meta: &FileMeta,
    table: &StabContents,
) -> impl Iterator<Item = (u64, u64)> {
    let sa = meta.ctx.sizeof_addr as usize;
    let ss = meta.ctx.sizeof_size as usize;
    let node_size = meta.btree.snode_btree_node_size(sa, ss) as u64;
    let snod_size = meta.btree.symbol_table_node_size(sa, ss) as u64;
    let (data_addr, data_size) = table.extents.heap_data;
    let mut blocks = vec![
        (table.stab.heap_addr, local_heap_header_size(sa, ss) as u64),
        (data_addr, data_size),
        (table.stab.btree_addr, node_size),
    ];
    blocks.extend(table.extents.nodes.iter().map(|&a| (a, node_size)));
    blocks.extend(table.extents.snods.iter().map(|&a| (a, snod_size)));
    blocks
        .into_iter()
        .filter(|&(addr, len)| addr != 0 && addr != UNDEF_ADDR && len > 0)
}

// ======================================================================= tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::btree_v1::BTreeV1Config;
    use crate::format::local_heap::local_heap_get_string;

    fn meta() -> FileMeta {
        FileMeta {
            ctx: FormatContext::default_v3(),
            btree: BTreeV1Config::default(),
            sohm: None,
            write_intent: false,
        }
    }

    struct Scratch {
        dir: std::path::PathBuf,
        handle: FileHandle,
        allocator: FileAllocator,
    }

    impl Scratch {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "rust_hdf5_stab_io_{}_{}_{label}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let handle = FileHandle::create(&dir.join("stab.bin")).unwrap();
            Self {
                dir,
                handle,
                // Nothing lives below 96 in a real v0 file either: that is
                // where the superblock ends.
                allocator: FileAllocator::new(96),
            }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn hard(name: &str, addr: u64) -> StabLink {
        StabLink {
            name: name.as_bytes().to_vec(),
            target: StabTarget::Hard { addr, cached: None },
        }
    }

    /// The three names of a default-h5py file's root group, laid out again:
    /// one leaf, and the same keys libhdf5 wrote — `[0, 24]`, the empty string
    /// and `gamma`.
    #[test]
    fn a_rebuilt_symbol_table_matches_the_shape_libhdf5_wrote() {
        let s = Scratch::new("shape");
        let meta = meta();
        let links = vec![
            hard("alpha", 0x320),
            hard("beta", 0x578),
            hard("gamma", 0x688),
        ];
        let stab = write_stab(&s.handle, &s.allocator, &meta, &links, None)
            .unwrap()
            .stab;

        let node_size = meta.btree.snode_btree_node_size(8, 8);
        let tree = BTreeV1Node::decode(
            &s.handle.read_at(stab.btree_addr, node_size as u64).unwrap(),
            8,
            8,
            meta.btree.snode_max_entries(),
        )
        .unwrap();
        assert_eq!(tree.level, 0);
        assert_eq!(tree.entries_used, 1);
        assert_eq!(tree.keys, vec![0, 24]);
        assert_eq!(tree.left_sibling, UNDEF_ADDR);
        assert_eq!(tree.right_sibling, UNDEF_ADDR);

        let snod_size = meta.btree.symbol_table_node_size(8, 8);
        let snod = SymbolTableNode::decode(
            &s.handle
                .read_at(tree.children[0], snod_size as u64)
                .unwrap(),
            8,
            8,
            meta.btree.sym_leaf_max_entries(),
        )
        .unwrap();
        assert_eq!(
            snod.entries
                .iter()
                .map(|e| e.name_offset)
                .collect::<Vec<_>>(),
            vec![8, 16, 24]
        );
        assert_eq!(
            snod.entries
                .iter()
                .map(|e| e.obj_header_addr)
                .collect::<Vec<_>>(),
            vec![0x320, 0x578, 0x688]
        );

        let heap_hdr =
            LocalHeapHeader::decode(&s.handle.read_at(stab.heap_addr, 32).unwrap(), 8, 8).unwrap();
        let heap = s
            .handle
            .read_at(heap_hdr.data_addr, heap_hdr.data_size)
            .unwrap();
        assert_eq!(local_heap_get_string(&heap, 0).unwrap(), "");
        assert_eq!(local_heap_get_string(&heap, 8).unwrap(), "alpha");
        assert_eq!(heap_hdr.free_list_offset, LOCAL_HEAP_FREE_NULL);
    }

    /// Entries go into the node sorted by name whatever order they arrive in;
    /// the heap keeps the arrival order, which is where their offsets come
    /// from.
    #[test]
    fn a_rebuilt_symbol_table_sorts_its_entries_and_not_its_heap() {
        let s = Scratch::new("sort");
        let meta = meta();
        let links = vec![
            hard("zulu", 0x100),
            hard("alpha", 0x200),
            hard("mike", 0x300),
        ];
        let stab = write_stab(&s.handle, &s.allocator, &meta, &links, None)
            .unwrap()
            .stab;
        let read = read_stab(&s.handle, &meta, stab).unwrap();
        assert_eq!(
            read.links
                .iter()
                .map(|l| l.name.as_slice())
                .collect::<Vec<_>>(),
            vec![&b"alpha"[..], b"mike", b"zulu"]
        );
        // Arrival order in the heap: zulu at 8, alpha at 16, mike at 24.
        let heap_hdr =
            LocalHeapHeader::decode(&s.handle.read_at(stab.heap_addr, 32).unwrap(), 8, 8).unwrap();
        let heap = s
            .handle
            .read_at(heap_hdr.data_addr, heap_hdr.data_size)
            .unwrap();
        assert_eq!(local_heap_get_string(&heap, 8).unwrap(), "zulu");
        assert_eq!(local_heap_get_string(&heap, 16).unwrap(), "alpha");
    }

    /// Past one SNOD's `2 * sym_leaf_k` entries the load fills more leaves, and
    /// past one tree node's `2 * snode_internal_k` children it grows a level —
    /// the two boundaries an incremental insert would have to reach by
    /// splitting.
    #[test]
    fn a_rebuilt_symbol_table_grows_leaves_then_levels() {
        let meta = meta();
        let leaf_capacity = u64::from(meta.btree.sym_leaf_max_entries());
        let node_capacity = u64::from(meta.btree.snode_max_entries());
        // One more than a single level-0 node can index.
        let count = leaf_capacity * node_capacity + 1;

        let s = Scratch::new("levels");
        let links: Vec<StabLink> = (0..count)
            .map(|i| hard(&format!("obj{i:05}"), 0x1000 + i * 8))
            .collect();
        let stab = write_stab(&s.handle, &s.allocator, &meta, &links, None)
            .unwrap()
            .stab;

        let node_size = meta.btree.snode_btree_node_size(8, 8);
        let root = BTreeV1Node::decode(
            &s.handle.read_at(stab.btree_addr, node_size as u64).unwrap(),
            8,
            8,
            meta.btree.snode_max_entries(),
        )
        .unwrap();
        assert_eq!(root.level, 1, "{count} links must not fit one tree level");

        let read = read_stab(&s.handle, &meta, stab).unwrap();
        assert_eq!(read.links.len(), count as usize);
        let mut names: Vec<&[u8]> = read.links.iter().map(|l| l.name.as_slice()).collect();
        let mut expected: Vec<&[u8]> = links.iter().map(|l| l.name.as_slice()).collect();
        names.sort_unstable();
        expected.sort_unstable();
        assert_eq!(names, expected);
    }

    /// Siblings at every level are linked both ways, and the leftmost node's
    /// left sibling is undefined: `H5G__node_iterate` walks a level by those
    /// pointers, so a broken chain silently truncates a listing.
    #[test]
    fn a_rebuilt_symbol_table_links_its_siblings_both_ways() {
        let meta = meta();
        // Enough links that the level below the root holds several nodes.
        let count = u64::from(meta.btree.sym_leaf_max_entries())
            * u64::from(meta.btree.snode_max_entries())
            * 2;
        let s = Scratch::new("siblings");
        let links: Vec<StabLink> = (0..count)
            .map(|i| hard(&format!("obj{i:05}"), 0x1000 + i * 8))
            .collect();
        let stab = write_stab(&s.handle, &s.allocator, &meta, &links, None)
            .unwrap()
            .stab;

        let node_size = meta.btree.snode_btree_node_size(8, 8);
        let decode = |addr: u64| {
            BTreeV1Node::decode(
                &s.handle.read_at(addr, node_size as u64).unwrap(),
                8,
                8,
                meta.btree.snode_max_entries(),
            )
            .unwrap()
        };
        let root = decode(stab.btree_addr);
        assert_eq!(root.level, 1);
        assert!(root.children.len() >= 2);
        let mut addr = root.children[0];
        let mut node = decode(addr);
        assert_eq!(node.left_sibling, UNDEF_ADDR);
        let mut seen = 1;
        while node.right_sibling != UNDEF_ADDR {
            let next = decode(node.right_sibling);
            assert_eq!(next.left_sibling, addr);
            addr = node.right_sibling;
            node = next;
            seen += 1;
        }
        assert_eq!(seen, root.children.len());
    }

    /// A soft link's value string goes into the group's own heap and its offset
    /// into the entry's scratch pad; the entry names no object header.
    #[test]
    fn a_rebuilt_symbol_table_carries_a_soft_link_in_its_own_heap() {
        let s = Scratch::new("soft");
        let meta = meta();
        let links = vec![
            hard("real", 0x320),
            StabLink {
                name: b"link".to_vec(),
                target: StabTarget::Soft {
                    value: b"/real".to_vec(),
                },
            },
        ];
        let stab = write_stab(&s.handle, &s.allocator, &meta, &links, None)
            .unwrap()
            .stab;
        let read = read_stab(&s.handle, &meta, stab).unwrap();
        assert_eq!(read.links.len(), 2);
        let soft = read.links.iter().find(|l| l.name == b"link").unwrap();
        assert_eq!(
            soft.target,
            StabTarget::Soft {
                value: b"/real".to_vec()
            }
        );

        let snod_size = meta.btree.symbol_table_node_size(8, 8);
        let node_size = meta.btree.snode_btree_node_size(8, 8);
        let tree = BTreeV1Node::decode(
            &s.handle.read_at(stab.btree_addr, node_size as u64).unwrap(),
            8,
            8,
            meta.btree.snode_max_entries(),
        )
        .unwrap();
        let snod = SymbolTableNode::decode(
            &s.handle
                .read_at(tree.children[0], snod_size as u64)
                .unwrap(),
            8,
            8,
            meta.btree.sym_leaf_max_entries(),
        )
        .unwrap();
        // Sorted: "link" before "real".
        assert_eq!(snod.entries[0].obj_header_addr, UNDEF_ADDR);
        assert!(matches!(
            snod.entries[0].cache,
            SymbolTableCache::SoftLink { .. }
        ));
    }

    /// A child group's cached B-tree/heap pair rides through the rebuild.
    #[test]
    fn a_rebuilt_symbol_table_keeps_a_child_groups_cached_pair() {
        let s = Scratch::new("cached");
        let meta = meta();
        let cached = Stab {
            btree_addr: 0x348,
            heap_addr: 0x568,
        };
        let links = vec![StabLink {
            name: b"sub".to_vec(),
            target: StabTarget::Hard {
                addr: 0x320,
                cached: Some(cached),
            },
        }];
        let stab = write_stab(&s.handle, &s.allocator, &meta, &links, None)
            .unwrap()
            .stab;
        let read = read_stab(&s.handle, &meta, stab).unwrap();
        assert_eq!(
            read.links[0].target,
            StabTarget::Hard {
                addr: 0x320,
                cached: Some(cached)
            }
        );
    }

    /// A group with no links still gets a heap holding the empty string and a
    /// B-tree root with no children, exactly what `H5G__stab_create_components`
    /// leaves behind.
    #[test]
    fn an_empty_group_still_gets_a_heap_and_a_btree_root() {
        let s = Scratch::new("empty");
        let meta = meta();
        let stab = write_stab(&s.handle, &s.allocator, &meta, &[], None)
            .unwrap()
            .stab;
        let node_size = meta.btree.snode_btree_node_size(8, 8);
        let root = BTreeV1Node::decode(
            &s.handle.read_at(stab.btree_addr, node_size as u64).unwrap(),
            8,
            8,
            meta.btree.snode_max_entries(),
        )
        .unwrap();
        assert_eq!(root.level, 0);
        assert_eq!(root.entries_used, 0);
        assert!(root.children.is_empty());
        let read = read_stab(&s.handle, &meta, stab).unwrap();
        assert!(read.links.is_empty());
    }

    /// Two links of one name is a state `H5G__node_insert` errors on, and it
    /// would leave one of them unreachable through the B-tree search.
    #[test]
    fn a_group_cannot_hold_two_links_of_one_name() {
        let s = Scratch::new("dup");
        let meta = meta();
        let links = vec![hard("same", 0x100), hard("same", 0x200)];
        let err = write_stab(&s.handle, &s.allocator, &meta, &links, None).unwrap_err();
        assert!(
            matches!(&err, IoError::InvalidState(m) if m.contains("same")),
            "{err:?}"
        );
    }

    /// A rewrite lands over the table it replaces: the two addresses the
    /// Symbol Table message names stay, a table that shrank leaves the rest of
    /// its heap block as one free block, and nothing is allocated.
    #[test]
    fn a_replaced_symbol_table_lands_over_its_own_blocks() {
        let s = Scratch::new("over");
        let meta = meta();
        let links = [hard("a", 0x100), hard("b", 0x200), hard("c", 0x300)];
        let first = write_stab(&s.handle, &s.allocator, &meta, &links, None)
            .unwrap()
            .stab;
        let before = s.allocator.eof();
        let contents = read_stab(&s.handle, &meta, first).unwrap();
        assert_eq!(contents.extents.nodes.len(), 0);
        assert_eq!(contents.extents.snods.len(), 1);
        let second = write_stab(&s.handle, &s.allocator, &meta, &links[..2], Some(&contents))
            .unwrap()
            .stab;
        assert_eq!(second, first);
        assert_eq!(s.allocator.eof(), before, "nothing was allocated");
        let again = read_stab(&s.handle, &meta, second).unwrap();
        assert_eq!(again.links, links[..2]);
        assert_eq!(again.extents.heap_data, contents.extents.heap_data);
    }

    /// Deleting a group hands back every block its table held, so the space
    /// is there for the next table of the same widths.
    #[test]
    fn a_freed_symbol_table_returns_its_blocks() {
        let s = Scratch::new("free");
        let meta = meta();
        let links = [hard("a", 0x100), hard("b", 0x200)];
        let first = write_stab(&s.handle, &s.allocator, &meta, &links, None)
            .unwrap()
            .stab;
        let before = s.allocator.eof();
        let contents = read_stab(&s.handle, &meta, first).unwrap();
        for (addr, len) in stab_blocks(&meta, &contents) {
            s.allocator.free(addr, len, FreeSpaceClass::Metadata);
        }
        let second = write_stab(&s.handle, &s.allocator, &meta, &links, None)
            .unwrap()
            .stab;
        assert_eq!(
            s.allocator.eof(),
            before,
            "the new table reused the freed blocks"
        );
        assert_eq!(read_stab(&s.handle, &meta, second).unwrap().links.len(), 2);
    }

    /// The Symbol Table message body is just the two addresses, and it decodes
    /// back to the same pair.
    #[test]
    fn a_symbol_table_message_round_trips_its_pair() {
        let ctx = FormatContext::default_v3();
        let stab = Stab {
            btree_addr: 0x88,
            heap_addr: 0x2a8,
        };
        let body = stab.encode(&ctx);
        assert_eq!(body.len(), 16);
        assert_eq!(&body[..8], &0x88u64.to_le_bytes());
        assert_eq!(&body[8..], &0x2a8u64.to_le_bytes());
        assert_eq!(Stab::decode(&body, &ctx), Some(stab));
        assert_eq!(Stab::decode(&body[..15], &ctx), None);
    }
}
