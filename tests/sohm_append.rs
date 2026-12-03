//! Shared object header messages (SOHM), append side.
//!
//! Creating a file with shared messages works (`tests/sohm_write.rs`) and so
//! does reading one (`tests/sohm.rs`). Appending is the third case: the table
//! and its indexes are laid out *whole* from the whole message set, never
//! grown insert by insert, so a reopen replaces the table rather than adding
//! to it. Every heap ID in the file is therefore reassigned, which is sound
//! only while no header that keeps its bytes still points into the old heap —
//! the reopen forces every modelled object into the rewrite and refuses the
//! file when a preserved one shares.
//!
//! What has to hold afterwards: libhdf5 reads the result, every record's
//! reference count is the number of pointers that actually name it, and a
//! second reopen works on the file the first one wrote.

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::format::btree_v1::BTreeV1Config;
use rust_hdf5::format::chunk_index::btree_v2::{collect_btree_v2_records, Bt2Header};
use rust_hdf5::format::messages::shared::MSG_FLAG_SHARED;
use rust_hdf5::format::messages::{
    MSG_ATTRIBUTE, MSG_ATTR_INFO, MSG_DATASPACE, MSG_DATATYPE, MSG_FLAG_SHAREABLE,
};
use rust_hdf5::format::object_header::{ObjectHeader, ObjectHeaderMessage};
use rust_hdf5::format::sohm::{
    record_size, type_flag, SharedLocation, SharedMessagePointer, SohmIndexHeader, SohmMasterTable,
    SOHM_HEAP_ID_LEN, SOHM_INDEX_BTREE, SOHM_INDEX_LIST, SOHM_IN_HEAP, SOHM_IN_OH,
};
use rust_hdf5::format::superblock::SuperblockV2V3;
use rust_hdf5::format::{BlockReader, FormatContext, FormatResult, LibverBound};
use rust_hdf5::{AttributeStorage, H5File};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Per-test unique temp path; cargo runs tests in parallel.
fn unique_tmp(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_sohm_append_{}_{}_{}",
        label,
        std::process::id(),
        n
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{label}.h5"))
}

fn cleanup(path: &PathBuf) {
    let _ = std::fs::remove_file(path);
    if let Some(dir) = path.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// Copy a fixture into a temp path of its own.
fn copy_fixture(name: &str, label: &str) -> PathBuf {
    let path = unique_tmp(label);
    std::fs::write(&path, std::fs::read(fixture(name)).unwrap()).unwrap();
    path
}

/// The file at `path`, holding `bytes`, opens for writing, and a session that
/// changes no shared message leaves it as it found it, as libhdf5 does. One
/// that changes one — an attribute on the root, whose body the index takes —
/// puts it into the table as found, as `H5SM_try_share` does, and every
/// record still counts what points at it.
fn a_shared_message_change_goes_into_the_table(path: &PathBuf, bytes: &[u8]) {
    H5File::open_rw(path).unwrap().close().unwrap();
    assert_eq!(
        std::fs::read(path).unwrap(),
        bytes,
        "a session that changed nothing wrote bytes"
    );
    let before = heap_objects(path);
    let file = H5File::open_rw(path).unwrap();
    file.root_group().set_attr_numeric("added", &7i32).unwrap();
    file.close().unwrap();
    // Adding takes nothing away: every heap object stays, with its body and
    // at least the references it had.
    let after = heap_objects(path);
    for (index, (was, now)) in before.iter().zip(&after).enumerate() {
        for (id, (count, body)) in was {
            let Some((now_count, now_body)) = now.get(id) else {
                panic!("index {index} lost heap object {id:02x?}");
            };
            assert_eq!(now_body, body, "index {index}, heap object {id:02x?}");
            assert!(now_count >= count, "index {index}, heap object {id:02x?}");
        }
    }
    let added: Vec<i32> = H5File::open(path)
        .unwrap()
        .root_group()
        .attr("added")
        .unwrap()
        .read_numeric_as()
        .unwrap();
    assert_eq!(added, vec![7]);
}

/// Reopen `path` and add one contiguous dataset called `name`.
fn append_dataset(path: &PathBuf, name: &str, base: i32) {
    let file = H5File::open_rw(path).unwrap();
    file.new_dataset::<i32>()
        .shape([8u64])
        .create(name)
        .unwrap()
        .write_raw(&(0..8i32).map(|j| base + j).collect::<Vec<_>>())
        .unwrap();
    file.close().unwrap();
}

/// Read `path` through this crate's own reader, which has to resolve every
/// shared pointer to answer any of it, and assert the `gen_sohm.c` content is
/// all still there beside `extra`.
fn check_fixture_contents(path: &PathBuf, extra: &[(&str, i32)]) {
    let file = H5File::open(path).unwrap();
    let mut names = file.dataset_names().unwrap();
    names.sort();
    let mut expected: Vec<String> = ["shared0", "shared1", "shared2", "shared3", "uses_named"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    expected.extend(extra.iter().map(|(n, _)| n.to_string()));
    expected.sort();
    assert_eq!(names, expected);

    for i in 0..4i32 {
        let ds = file.dataset(&format!("shared{i}")).unwrap();
        assert_eq!(ds.shape().unwrap(), vec![8]);
        let data: Vec<i32> = ds.read_raw().unwrap();
        assert_eq!(data, (0..8i32).map(|j| i * 10 + j).collect::<Vec<_>>());
        assert_eq!(ds.attr_names().unwrap(), vec!["cal"]);
        let cal: Vec<f64> = ds.attr("cal").unwrap().read_numeric_as().unwrap();
        assert_eq!(cal, vec![0.5, 1.5, 2.5]);
    }
    let used: Vec<i32> = file.dataset("uses_named").unwrap().read_raw().unwrap();
    assert_eq!(used, (100..108).collect::<Vec<i32>>());
    assert_eq!(file.named_datatype_names().unwrap(), vec!["named_i32"]);
    for (name, base) in extra {
        let data: Vec<i32> = file.dataset(name).unwrap().read_raw().unwrap();
        assert_eq!(data, (0..8i32).map(|j| base + j).collect::<Vec<_>>());
    }
}

// ---------------------------------------------------------------- the census

/// A `BlockReader` over a whole file already in memory, so the B-tree walker
/// can read index nodes out of the same bytes the headers come from.
struct Bytes<'a>(&'a [u8]);

impl BlockReader for Bytes<'_> {
    fn read_block(&mut self, offset: u64, len: u64) -> FormatResult<Vec<u8>> {
        let at = offset as usize;
        let end = (at + len as usize).min(self.0.len());
        Ok(self.0[at..end].to_vec())
    }
}

/// The shared-message table the file's superblock extension names.
fn master_table(path: &PathBuf) -> SohmMasterTable {
    let smt = {
        let file = H5File::open(path).unwrap();
        file.superblock_extension()
            .shared_message_table
            .expect("a file with shared messages names its table in the extension")
    };
    let bytes = std::fs::read(path).unwrap();
    let ctx = FormatContext::default_v3();
    let at = smt.table_address as usize;
    let size = SohmMasterTable::encoded_size(&ctx, smt.nindexes);
    SohmMasterTable::decode(&bytes[at..at + size], &ctx, smt.nindexes).unwrap()
}

/// A record in whichever of the two forms `H5SM__message_encode` writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Record {
    /// `H5SM_IN_HEAP`: the body is a heap object. `ref_count` counts every
    /// use of it — including the literal first copy still sitting in the
    /// header that offered it, which is why the count reaches two the moment
    /// a second object wants the body (H5SM.c:1298-1306).
    Heap {
        heap_id: [u8; SOHM_HEAP_ID_LEN],
        ref_count: u32,
    },
    /// `H5SM_IN_OH`: one object uses this body and it is still literal in
    /// that object's header, so the index names the header instead of a heap
    /// object (H5SM.c:1400-1417).
    Ohdr { msg_type: u16, oh_addr: u64 },
}

/// Every record of one index, whichever form it is in.
fn index_records(bytes: &[u8], ctx: &FormatContext, header: &SohmIndexHeader) -> Vec<Record> {
    let size = record_size(ctx);
    let at = header.index_addr as usize;
    let raw = if header.index_type == SOHM_INDEX_LIST {
        assert_eq!(&bytes[at..at + 4], b"SMLI");
        bytes[at + 4..at + 4 + size * header.num_messages as usize].to_vec()
    } else {
        let bt2 = Bt2Header::decode(&bytes[at..], ctx).unwrap();
        collect_btree_v2_records(&bt2, ctx, &mut Bytes(bytes)).unwrap()
    };
    raw.chunks_exact(size)
        .map(|r| match r[0] {
            SOHM_IN_HEAP => Record::Heap {
                heap_id: r[9..9 + SOHM_HEAP_ID_LEN].try_into().unwrap(),
                ref_count: u32::from_le_bytes(r[5..9].try_into().unwrap()),
            },
            SOHM_IN_OH => {
                let mut addr = [0u8; 8];
                let width = ctx.sizeof_addr as usize;
                addr[..width].copy_from_slice(&r[9..9 + width]);
                Record::Ohdr {
                    msg_type: u16::from(r[6]),
                    oh_addr: u64::from_le_bytes(addr),
                }
            }
            other => panic!("record location {other} is neither a heap nor a header"),
        })
        .collect()
}

/// An index's heap objects, with each one's reference count and body.
type HeapObjects = std::collections::HashMap<[u8; SOHM_HEAP_ID_LEN], (u32, Vec<u8>)>;

fn heap_objects(path: &PathBuf) -> Vec<HeapObjects> {
    let bytes = std::fs::read(path).unwrap();
    let ctx = FormatContext::default_v3();
    master_table(path)
        .indexes
        .iter()
        .map(|header| {
            if header.heap_addr == rust_hdf5::format::UNDEF_ADDR {
                return Default::default();
            }
            let mut bodies = heap_bodies(&bytes, &ctx, header);
            heap_records(&bytes, &ctx, header)
                .into_iter()
                .map(|(id, count)| (id, (count, bodies.remove(&id).unwrap())))
                .collect()
        })
        .collect()
}

/// The heap records of one index, as `(heap id, ref count)`.
fn heap_records(
    bytes: &[u8],
    ctx: &FormatContext,
    header: &SohmIndexHeader,
) -> Vec<([u8; SOHM_HEAP_ID_LEN], u32)> {
    index_records(bytes, ctx, header)
        .into_iter()
        .filter_map(|r| match r {
            Record::Heap { heap_id, ref_count } => Some((heap_id, ref_count)),
            Record::Ohdr { .. } => None,
        })
        .collect()
}

/// Every message of one version-2 object header, continuation blocks
/// included. A census that stopped at chunk 0 would miss exactly the links
/// and attributes a rewrite pushed out of it, and so undercount references.
fn all_messages(bytes: &[u8], at: usize) -> Vec<ObjectHeaderMessage> {
    use rust_hdf5::format::checksum::checksum_metadata;
    use rust_hdf5::format::messages::MSG_OBJ_HEADER_CONTINUATION;

    if &bytes[at..at + 4] != b"OHDR" {
        return all_messages_v1(bytes, at);
    }
    let (header, _) = ObjectHeader::decode(&bytes[at..]).unwrap();
    let hdr_size = if header.has_creation_order() { 6 } else { 4 };
    let mut out = header.messages.clone();
    let mut pending: Vec<_> = out
        .iter()
        .filter(|m| m.msg_type == MSG_OBJ_HEADER_CONTINUATION)
        .map(|m| {
            (
                u64::from_le_bytes(m.data[0..8].try_into().unwrap()) as usize,
                u64::from_le_bytes(m.data[8..16].try_into().unwrap()) as usize,
            )
        })
        .collect();
    while let Some((addr, len)) = pending.pop() {
        let block = &bytes[addr..addr + len];
        assert_eq!(&block[..4], b"OCHK");
        let end = len - 4;
        assert_eq!(
            u32::from_le_bytes(block[end..].try_into().unwrap()),
            checksum_metadata(&block[..end])
        );
        let mut pos = 4;
        while pos + hdr_size <= end {
            let msg_type = u16::from(block[pos]);
            let size = u16::from_le_bytes([block[pos + 1], block[pos + 2]]) as usize;
            let flags = block[pos + 3];
            pos += hdr_size;
            if pos + size > end {
                break;
            }
            if msg_type == MSG_OBJ_HEADER_CONTINUATION {
                pending.push((
                    u64::from_le_bytes(block[pos..pos + 8].try_into().unwrap()) as usize,
                    u64::from_le_bytes(block[pos + 8..pos + 16].try_into().unwrap()) as usize,
                ));
            }
            if msg_type != 0 {
                out.push(ObjectHeaderMessage {
                    msg_type,
                    flags,
                    creation_index: 0,
                    data: block[pos..pos + size].to_vec(),
                });
            }
            pos += size;
        }
    }
    out
}

/// The object header addresses one Symbol Table message names, by walking its
/// version-1 B-tree down to the symbol table nodes.
///
/// A file with shared messages has a version-2 superblock over symbol-table
/// groups, so a census that followed only Link messages would stop at the root
/// and find no pointers at all.
fn symbol_table_targets(bytes: &[u8], ctx: &FormatContext, body: &[u8]) -> Vec<(String, u64)> {
    use rust_hdf5::format::btree_v1::{BTreeV1Config, BTreeV1Node};
    use rust_hdf5::format::local_heap::{local_heap_get_string, LocalHeapHeader};
    use rust_hdf5::format::symbol_table::SymbolTableNode;
    use rust_hdf5::format::UNDEF_ADDR;

    let sa = ctx.sizeof_addr as usize;
    let ss = ctx.sizeof_size as usize;
    let btree_addr = u64::from_le_bytes(body[..8].try_into().unwrap());
    let heap_addr = u64::from_le_bytes(body[8..16].try_into().unwrap());
    let heap = LocalHeapHeader::decode(&bytes[heap_addr as usize..], sa, ss).unwrap();
    let heap_data = &bytes[heap.data_addr as usize..][..heap.data_size as usize];
    // A version-2 superblock keeps its "K" ranks in a B-tree-K message, which
    // none of these fixtures carries: every node in them is the library-default
    // width. (`tests/superblock_extension.rs` covers a file that does carry
    // one.)
    let cfg = BTreeV1Config::default();

    let mut snods = Vec::new();
    let mut queue = vec![btree_addr];
    while let Some(at) = queue.pop() {
        if at == UNDEF_ADDR {
            continue;
        }
        let node =
            BTreeV1Node::decode(&bytes[at as usize..], sa, ss, cfg.snode_max_entries()).unwrap();
        if node.level == 0 {
            snods.extend(node.children);
        } else {
            queue.extend(node.children);
        }
    }

    let mut out = Vec::new();
    for at in snods {
        let snod =
            SymbolTableNode::decode(&bytes[at as usize..], sa, ss, cfg.sym_leaf_max_entries())
                .unwrap();
        out.extend(
            snod.entries
                .iter()
                .filter(|e| e.obj_header_addr != UNDEF_ADDR && e.obj_header_addr != 0)
                .map(|e| {
                    (
                        local_heap_get_string(heap_data, e.name_offset).unwrap(),
                        e.obj_header_addr,
                    )
                }),
        );
    }
    out
}

/// Every object header reachable from the root of a version-2 file, by path.
fn every_header(bytes: &[u8], ctx: &FormatContext) -> Vec<(String, u64, Vec<ObjectHeaderMessage>)> {
    use rust_hdf5::format::messages::link::{LinkMessage, LinkTarget};
    use rust_hdf5::format::messages::{MSG_LINK, MSG_SYMBOL_TABLE};

    let sb = SuperblockV2V3::decode(bytes).unwrap();
    let mut out = Vec::new();
    let mut queue = vec![(String::from("/"), sb.root_group_object_header_address)];
    let mut seen = std::collections::HashSet::new();
    while let Some((path, addr)) = queue.pop() {
        if !seen.insert(addr) {
            continue;
        }
        let messages = all_messages(bytes, (sb.base_address + addr) as usize);
        for m in &messages {
            match m.msg_type {
                MSG_LINK => {
                    if let Ok((link, _)) = LinkMessage::decode(&m.data, ctx) {
                        if let LinkTarget::Hard { address } = link.target {
                            queue.push((format!("{}{}/", path, link.name), address));
                        }
                    }
                }
                MSG_SYMBOL_TABLE => {
                    for (name, target) in symbol_table_targets(bytes, ctx, &m.data) {
                        queue.push((format!("{path}{name}/"), target));
                    }
                }
                _ => {}
            }
        }
        out.push((path, addr, messages));
    }
    out
}

/// [`all_messages`] of a version-1 object header, whose continuation blocks
/// are bare messages with eight-byte envelopes.
fn all_messages_v1(bytes: &[u8], at: usize) -> Vec<ObjectHeaderMessage> {
    use rust_hdf5::format::messages::MSG_OBJ_HEADER_CONTINUATION;

    let continuation = |data: &[u8]| {
        (
            u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize,
            u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize,
        )
    };
    let (header, _) = ObjectHeader::decode_v1(&bytes[at..]).unwrap();
    let mut out = header.messages.clone();
    let mut pending: Vec<_> = out
        .iter()
        .filter(|m| m.msg_type == MSG_OBJ_HEADER_CONTINUATION)
        .map(|m| continuation(&m.data))
        .collect();
    while let Some((addr, len)) = pending.pop() {
        let block = &bytes[addr..addr + len];
        let mut pos = 0;
        while pos + 8 <= len {
            let msg_type = u16::from_le_bytes([block[pos], block[pos + 1]]);
            let size = u16::from_le_bytes([block[pos + 2], block[pos + 3]]) as usize;
            let flags = block[pos + 4];
            pos += 8;
            if pos + size > len {
                break;
            }
            let data = block[pos..pos + size].to_vec();
            if msg_type == MSG_OBJ_HEADER_CONTINUATION {
                pending.push(continuation(&data));
            }
            if msg_type != 0 {
                out.push(ObjectHeaderMessage {
                    msg_type,
                    flags,
                    creation_index: 0,
                    data,
                });
            }
            pos += size;
        }
    }
    out
}

/// The heap-ID pointer of a shared datatype or dataspace stored *inside* an
/// attribute body, where the attribute's own flags byte says which is shared
/// (`H5O_ATTR_FLAG_TYPE_SHARED` / `H5O_ATTR_FLAG_SPACE_SHARED`).
fn attribute_shared_fields(body: &[u8]) -> Vec<(u16, &[u8])> {
    if body.len() < 9 || !(2..=3).contains(&body[0]) || body[1] & 0x03 == 0 {
        return Vec::new();
    }
    let flags = body[1];
    let name_size = u16::from_le_bytes([body[2], body[3]]) as usize;
    let dt_size = u16::from_le_bytes([body[4], body[5]]) as usize;
    let ds_size = u16::from_le_bytes([body[6], body[7]]) as usize;
    let name_end = if body[0] >= 3 { 9 } else { 8 } + name_size;
    let dt_end = name_end + dt_size;
    let ds_end = dt_end + ds_size;
    // Heap bodies arrive here untyped — a record carries no message class —
    // so a body whose fields do not add up is some other message, not an
    // attribute with a short tail.
    if ds_end > body.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    if flags & 0x01 != 0 {
        out.push((MSG_DATATYPE, &body[name_end..dt_end]));
    }
    if flags & 0x02 != 0 {
        out.push((MSG_DATASPACE, &body[dt_end..ds_end]));
    }
    out
}

/// One record of an object's dense attribute name index.
enum DenseRecord {
    /// Flagged `H5O_MSG_FLAG_SHARED`: the ID names the shared-message heap.
    Shared([u8; SOHM_HEAP_ID_LEN]),
    /// The attribute message, from the object's own dense heap.
    Literal(Vec<u8>),
}

/// Every record of the dense storage an Attribute Info message names; none
/// for compact storage.
fn dense_attribute_records(bytes: &[u8], ctx: &FormatContext, ainfo: &[u8]) -> Vec<DenseRecord> {
    use rust_hdf5::format::fractal_heap::{
        collect_managed_blocks, read_heap_object, FractalHeapHeader, HeapId,
    };
    use rust_hdf5::format::messages::attr_info::AttributeInfoMessage;

    let (ainfo, _) = AttributeInfoMessage::decode(ainfo, ctx).unwrap();
    if !ainfo.is_dense() {
        return Vec::new();
    }
    let mut reader = Bytes(bytes);
    let raw = reader.read_block(ainfo.fractal_heap_address, 512).unwrap();
    let heap = FractalHeapHeader::decode(&raw, ctx).unwrap();
    let blocks = collect_managed_blocks(&heap, ctx, &mut reader).unwrap();
    let bt2 = Bt2Header::decode(&bytes[ainfo.name_btree_address as usize..], ctx).unwrap();
    let records = collect_btree_v2_records(&bt2, ctx, &mut Bytes(bytes)).unwrap();
    records
        .chunks_exact(bt2.record_size as usize)
        .map(|rec| {
            let id: [u8; SOHM_HEAP_ID_LEN] = rec[..SOHM_HEAP_ID_LEN].try_into().unwrap();
            if rec[SOHM_HEAP_ID_LEN] & MSG_FLAG_SHARED != 0 {
                DenseRecord::Shared(id)
            } else {
                let parsed = HeapId::parse(&id, &heap, ctx).unwrap();
                DenseRecord::Literal(
                    read_heap_object(&parsed, &heap, ctx, &blocks, &mut reader).unwrap(),
                )
            }
        })
        .collect()
}

/// The body of every record of one index, by heap ID: what the index's own
/// fractal heap stores for it.
fn heap_bodies(
    bytes: &[u8],
    ctx: &FormatContext,
    header: &SohmIndexHeader,
) -> std::collections::HashMap<[u8; SOHM_HEAP_ID_LEN], Vec<u8>> {
    use rust_hdf5::format::fractal_heap::{
        collect_managed_blocks, read_heap_object, FractalHeapHeader, HeapId,
    };

    let mut reader = Bytes(bytes);
    let raw = reader.read_block(header.heap_addr, 512).unwrap();
    let heap = FractalHeapHeader::decode(&raw, ctx).unwrap();
    let blocks = collect_managed_blocks(&heap, ctx, &mut reader).unwrap();
    heap_records(bytes, ctx, header)
        .into_iter()
        .map(|(id, _)| {
            let parsed = HeapId::parse(&id, &heap, ctx).unwrap();
            let body = read_heap_object(&parsed, &heap, ctx, &blocks, &mut reader).unwrap();
            (id, body)
        })
        .collect()
}

/// The invariant on `SohmState`, checked against the file the append wrote:
/// a record's reference count is the number of uses of its body. A use is a
/// pointer naming the heap object — the whole-message form in an object
/// header, the datatype/dataspace an attribute body carries there, and the
/// same two carried by an attribute body that is itself in the heap — or the
/// literal first copy a share-in-object-header class leaves behind in the
/// header that offered it, which `H5SM__write_mesg` counts as the first of the
/// two references it gives the body when it moves it to the heap
/// (H5SM.c:1298-1306).
fn reference_counts_match_the_pointers(path: &PathBuf) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap();
    let ctx = FormatContext::default_v3();

    let mut pointers: std::collections::HashMap<[u8; SOHM_HEAP_ID_LEN], u32> = Default::default();
    let mut count = |raw: &[u8]| {
        if let Ok(p) = SharedMessagePointer::decode(raw, &ctx) {
            if p.location == SharedLocation::Sohm {
                *pointers.entry(p.heap_id).or_default() += 1;
            }
        }
    };
    // The bodies left literal, by the header holding them: a record either
    // names one of these or names a heap object one of these is a use of.
    let mut literals: Vec<(u64, u16, Vec<u8>)> = Vec::new();
    for (_, addr, messages) in every_header(&bytes, &ctx) {
        for msg in &messages {
            if msg.flags & MSG_FLAG_SHARED != 0 {
                count(&msg.data);
            } else if msg.flags & MSG_FLAG_SHAREABLE != 0 {
                literals.push((addr, msg.msg_type, msg.data.clone()));
            }
            if msg.msg_type == MSG_ATTRIBUTE && msg.flags & MSG_FLAG_SHARED == 0 {
                for (_, raw) in attribute_shared_fields(&msg.data) {
                    count(raw);
                }
            }
            if msg.msg_type == MSG_ATTR_INFO {
                for record in dense_attribute_records(&bytes, &ctx, &msg.data) {
                    match record {
                        DenseRecord::Shared(id) => count(&SharedMessagePointer::encode_sohm(id)),
                        DenseRecord::Literal(body) => {
                            for (_, raw) in attribute_shared_fields(&body) {
                                count(raw);
                            }
                        }
                    }
                }
            }
        }
    }

    let table = master_table(path);
    // A shared attribute holds its shared datatype and dataspace the same way
    // a header-resident one does, so its heap body is a reference site too.
    let bodies: Vec<_> = table
        .indexes
        .iter()
        .map(|h| heap_bodies(&bytes, &ctx, h))
        .collect();
    for (header, index) in table.indexes.iter().zip(&bodies) {
        if type_flag(MSG_ATTRIBUTE).is_none_or(|f| header.mesg_types & f == 0) {
            continue;
        }
        for body in index.values() {
            for (_, raw) in attribute_shared_fields(body) {
                count(raw);
            }
        }
    }

    let mut counts = Vec::new();
    for (header, index) in table.indexes.iter().zip(&bodies) {
        for record in index_records(&bytes, &ctx, header) {
            match record {
                Record::Heap { heap_id, ref_count } => {
                    let body = &index[&heap_id];
                    let literal = literals.iter().filter(|(_, _, b)| b == body).count() as u32;
                    assert!(literal <= 1, "{literal} headers keep the same body literal");
                    counts.push(ref_count);
                    assert_eq!(
                        pointers.remove(&heap_id).unwrap_or(0) + literal,
                        ref_count,
                        "record {heap_id:02x?} claims {ref_count} references"
                    );
                }
                Record::Ohdr { msg_type, oh_addr } => {
                    counts.push(1);
                    assert!(
                        literals
                            .iter()
                            .any(|&(at, class, _)| (at, class) == (oh_addr, msg_type)),
                        "no literal message {msg_type} in the header at {oh_addr:#x} the index names"
                    );
                }
            }
        }
    }
    assert_eq!(
        counts.len(),
        table.indexes.iter().map(|h| h.num_messages as usize).sum(),
        "the master table's message counts do not match the records"
    );
    assert!(
        pointers.is_empty(),
        "headers point at heap objects no record names: {pointers:02x?}"
    );
    counts
}

/// Every shared attribute body in the file, as `(its reference count, the
/// reference counts of the records its own datatype and dataspace fields
/// name)`.
///
/// The count on a nested record is the thing this says: it is one per
/// attribute *body*, not one per object holding that attribute, because the
/// pointer lives in the heap object rather than in each header.
fn nested_attribute_census(path: &PathBuf) -> Vec<(u32, Vec<u32>)> {
    let bytes = std::fs::read(path).unwrap();
    let ctx = FormatContext::default_v3();
    let table = master_table(path);

    let mut counts: std::collections::HashMap<(usize, [u8; SOHM_HEAP_ID_LEN]), u32> =
        Default::default();
    for (i, header) in table.indexes.iter().enumerate() {
        for (id, ref_count) in heap_records(&bytes, &ctx, header) {
            counts.insert((i, id), ref_count);
        }
    }
    let index_of = |msg_type: u16| {
        let heap = table.heap_addr(msg_type)?;
        table.indexes.iter().position(|h| h.heap_addr == heap)
    };

    let mut out = Vec::new();
    for (i, header) in table.indexes.iter().enumerate() {
        if type_flag(MSG_ATTRIBUTE).is_none_or(|f| header.mesg_types & f == 0) {
            continue;
        }
        for (id, body) in heap_bodies(&bytes, &ctx, header) {
            let fields = attribute_shared_fields(&body);
            if fields.is_empty() {
                continue;
            }
            let nested = fields
                .iter()
                .map(|(class, raw)| {
                    let pointer = SharedMessagePointer::decode(raw, &ctx).unwrap();
                    assert_eq!(pointer.location, SharedLocation::Sohm);
                    counts[&(index_of(*class).unwrap(), pointer.heap_id)]
                })
                .collect();
            out.push((counts[&(i, id)], nested));
        }
    }
    out.sort();
    out
}

// ------------------------------------------------------------ libhdf5 tools

/// The same Python-install probe `tests/libver_earliest.rs` uses.
const TEST_PYTHONS: [&str; 2] = [
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
];

/// Whether `py` is here to run its libhdf5 check; stderr says when it is not.
fn present(py: &str) -> bool {
    let here = std::path::Path::new(py).exists();
    if !here {
        eprintln!("skipping {py}: not present");
    }
    here
}

fn python() -> Option<&'static str> {
    static PY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PY.get_or_init(|| {
        let candidates: Vec<String> = match std::env::var("RUST_HDF5_TEST_PYTHON") {
            Ok(p) => vec![p],
            Err(_) => TEST_PYTHONS.iter().map(|p| p.to_string()).collect(),
        };
        let found = candidates
            .iter()
            .find(|c| std::path::Path::new(c).exists())
            .cloned();
        if found.is_none() {
            eprintln!("skipping SOHM append cross-check: none of {candidates:?} present");
        }
        found
    })
    .as_deref()
}

fn run(program: impl AsRef<std::ffi::OsStr>, args: &[&str], what: &str) {
    let out = std::process::Command::new(&program)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed ({}):\n{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Hand the file to h5dump, h5clear and h5py: the first walks every object
/// header, the second reads the superblock's consistency flags, the third
/// answers what the objects are.
fn libhdf5_reads_back(path: &Path, body: &str) {
    let Some(py) = python() else { return };
    let text = path.to_str().unwrap();
    for tool in ["h5dump", "h5clear"] {
        let Some(exe) = common::h5_tool(tool) else {
            continue;
        };
        let args = if tool == "h5dump" {
            ["-pBH", text]
        } else {
            ["-s", text]
        };
        run(&exe, &args, tool);
    }
    let script = format!(
        "import h5py, numpy as np\nf = h5py.File(r'{}', 'r')\n{}\n",
        path.display(),
        body
    );
    run(py, &["-c", &script], "h5py read-back");
}

/// What h5py must be able to say about an appended `gen_sohm.c` file. The
/// committed-datatype assertion is the one that fails when a rewrite inlines
/// the named type instead of re-emitting the pointer to its object header.
const H5PY_FIXTURE_CHECKS: &str = "\
assert sorted(f) == sorted(EXPECTED), sorted(f)
for i in range(4):
    d = f['shared%d' % i]
    assert list(d[()]) == [i * 10 + j for j in range(8)], list(d[()])
    assert list(d.attrs['cal']) == [0.5, 1.5, 2.5], list(d.attrs['cal'])
assert list(f['uses_named'][()]) == list(range(100, 108))
assert f['uses_named'].id.get_type().committed(), 'uses_named lost its named datatype'
assert isinstance(f['named_i32'], h5py.Datatype)
";

fn h5py_fixture_body(extra: &[(&str, i32)]) -> String {
    let mut names: Vec<String> = ["shared0", "shared1", "shared2", "shared3", "uses_named"]
        .iter()
        .map(|s| format!("'{s}'"))
        .collect();
    names.push("'named_i32'".into());
    names.extend(extra.iter().map(|(n, _)| format!("'{n}'")));
    let mut body = format!("EXPECTED = [{}]\n{}", names.join(", "), H5PY_FIXTURE_CHECKS);
    for (name, base) in extra {
        body.push_str(&format!(
            "assert list(f['{name}'][()]) == {:?}, list(f['{name}'][()])\n",
            (0..8i32).map(|j| base + j).collect::<Vec<_>>()
        ));
    }
    body
}

// ------------------------------------------------------------------- tests

/// A list index: the append replaces the table, and everything the file held
/// — including the dataset that reaches its type through `named_i32` — comes
/// back with the reference counts the new records claim.
#[test]
fn a_list_index_file_takes_a_new_dataset() {
    let path = copy_fixture("sohm_list.h5", "list");
    let before = master_table(&path);
    assert_eq!(before.indexes[0].num_messages, 4);
    append_dataset(&path, "appended", 200);

    let extra = [("appended", 200)];
    check_fixture_contents(&path, &extra);
    let counts = reference_counts_match_the_pointers(&path);
    libhdf5_reads_back(&path, &h5py_fixture_body(&extra));

    // Consistent counts alone would also describe a file that shares nothing:
    // the four identical datasets must still reach one body between them.
    assert!(
        counts.iter().any(|&c| c >= 4),
        "nothing in the rebuilt index is shared four ways: {counts:?}"
    );

    // The index specification is a file creation property: `H5SM_init` fixes
    // the mask, the minimum size and the phase-change pair when the file is
    // made, so a reopen must carry all of them forward unchanged.
    let after = master_table(&path);
    assert_eq!(after.indexes.len(), before.indexes.len());
    let (a, b) = (&after.indexes[0], &before.indexes[0]);
    assert_eq!(a.index_type, SOHM_INDEX_LIST);
    assert_eq!(
        (a.mesg_types, a.min_mesg_size, a.list_max, a.btree_min),
        (b.mesg_types, b.min_mesg_size, b.list_max, b.btree_min)
    );
    cleanup(&path);
}

/// A reopen re-encodes every header it rewrites, so the encoding it picks has
/// to be the one the file already holds.
///
/// libhdf5 never rewrites a message it did not touch, and the bound a
/// reopening session is given governs only the objects it goes on to create.
/// `sohm_list.h5` was written at `H5F_LIBVER_EARLIEST`, so its four datasets
/// carry version-1 dataspaces (24 bytes for one dimension with a maximum) and
/// immutable `H5T_STD_I32LE` datatypes that `H5SM__can_share_common` refuses
/// (H5SM.c:895-899, H5Odtype.c:1893-1901). The dataset the append adds, at
/// this crate's default, keeps the immutable predefined type too — only a
/// bound of `V18` or newer makes `H5D__init_type` copy it into a shareable
/// one (H5Dint.c:569-572) — under the version-2 dataspace (20 bytes) this
/// crate gives every non-classic file.
///
/// This writer has to lay the whole header out again whenever the
/// shared-message heap moves, so the preservation is a decision it makes
/// rather than one it inherits from not touching the bytes.
#[test]
fn an_append_keeps_the_encoding_the_datasets_it_found_were_written_in() {
    let path = copy_fixture("sohm_list.h5", "keeps_encoding");
    append_dataset(&path, "appended", 200);
    check_fixture_contents(&path, &[("appended", 200)]);

    let bytes = std::fs::read(&path).unwrap();
    let ctx = FormatContext::default_v3();
    let mut seen = Vec::new();
    for (path, _, messages) in every_header(&bytes, &ctx) {
        let name = path.trim_matches('/').to_string();
        if !name.starts_with("shared") && name != "appended" {
            continue;
        }
        let space = messages
            .iter()
            .find(|m| m.msg_type == MSG_DATASPACE)
            .expect("a dataset says its shape");
        // A shared dataspace is a heap pointer, not an extent, so only the
        // literal first copy answers which version was encoded.
        let version = (space.flags & MSG_FLAG_SHARED == 0).then(|| space.data[0]);
        let dtype = messages
            .iter()
            .find(|m| m.msg_type == MSG_DATATYPE)
            .expect("a dataset says its type");
        seen.push((
            name,
            version,
            space.data.len(),
            dtype.flags & MSG_FLAG_SHAREABLE != 0,
        ));
    }
    seen.sort();
    assert_eq!(
        seen,
        vec![
            ("appended".into(), Some(2), 20, false),
            ("shared0".into(), Some(1), 24, false),
            ("shared1".into(), None, 10, false),
            ("shared2".into(), None, 10, false),
            ("shared3".into(), None, 10, false),
        ]
    );
    cleanup(&path);
}

/// A reopen carries the nested reference counts across unchanged: the shared
/// `cal` body is still named by four datasets, and the datatype and dataspace
/// it points at are still named once each — by that one body, not by the four
/// headers behind it.
#[test]
fn a_reopen_keeps_the_nested_reference_counts() {
    let path = copy_fixture("sohm_nested.h5", "nested_reopen");
    let before = nested_attribute_census(&path);
    assert_eq!(
        before,
        vec![(4, vec![1, 1])],
        "the fixture as libhdf5 wrote it"
    );

    append_dataset(&path, "appended", 200);
    check_fixture_contents(&path, &[("appended", 200)]);
    reference_counts_match_the_pointers(&path);
    assert_eq!(nested_attribute_census(&path), before);
    cleanup(&path);
}

/// Deleting a dataset gives back the reference its attribute held, and only
/// that one: the shared body is still there for the other three, so the
/// datatype and dataspace it points at keep their single reference.
#[test]
fn a_deleted_dataset_gives_back_the_reference_its_shared_attribute_held() {
    let path = copy_fixture("sohm_nested.h5", "nested_delete");
    {
        let file = H5File::open_rw(&path).unwrap();
        file.delete_dataset("shared0").unwrap();
        file.close().unwrap();
    }

    reference_counts_match_the_pointers(&path);
    assert_eq!(nested_attribute_census(&path), vec![(3, vec![1, 1])]);

    // Take the other three as well: with no body left to point at them, the
    // datatype and the dataspace leave the index with it.
    {
        let file = H5File::open_rw(&path).unwrap();
        for i in 1..4 {
            file.delete_dataset(&format!("shared{i}")).unwrap();
        }
        file.close().unwrap();
    }
    reference_counts_match_the_pointers(&path);
    assert_eq!(nested_attribute_census(&path), Vec::new());
    cleanup(&path);
}

/// A second, different `cal` is a second heap body, and each body holds its
/// own pointer to what they have in common — so the datatype goes to two
/// references, not to five.
///
/// The dataspace does not: the four attributes this fixture already had
/// carry the version-1 dataspace libhdf5 writes at the earliest bound, the
/// one created here is version 2, and the table, kept as found, holds the two
/// as two bodies of one reference each. libhdf5 1.14.6 does the same, having
/// raised the reopened file's low bound to v1.8 for its version-2 superblock
/// (H5Fsuper.c:460-462 at hdf5_1.14.6); 2.0 raises it only for an SWMR-write
/// open (H5Fsuper.c:453 at eeba6ab8), encodes the new dataspace at version 1
/// (`H5S_set_version`) and counts `[2, 2]`.
#[test]
fn a_second_attribute_body_takes_its_own_reference_on_the_shared_internals() {
    let path = copy_fixture("sohm_nested.h5", "nested_rewrite");
    {
        let file = H5File::open_rw(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([8u64])
            .create("other")
            .unwrap();
        ds.write_raw(&(0..8i32).collect::<Vec<_>>()).unwrap();
        ds.new_attr::<f64>()
            .shape([3u64])
            .create("cal")
            .unwrap()
            .write_array(&[9.5f64, 8.5, 7.5])
            .unwrap();
        file.close().unwrap();
    }

    reference_counts_match_the_pointers(&path);
    assert_eq!(
        nested_attribute_census(&path),
        vec![(1, vec![2, 1]), (4, vec![2, 1])]
    );

    let file = H5File::open(&path).unwrap();
    let other: Vec<f64> = file
        .dataset("other")
        .unwrap()
        .attr("cal")
        .unwrap()
        .read_numeric_as()
        .unwrap();
    assert_eq!(other, vec![9.5, 8.5, 7.5]);
    let first: Vec<f64> = file
        .dataset("shared0")
        .unwrap()
        .attr("cal")
        .unwrap()
        .read_numeric_as()
        .unwrap();
    assert_eq!(first, vec![0.5, 1.5, 2.5]);
    cleanup(&path);
}

/// A file with shared messages is a version-2 superblock over symbol-table
/// groups. The bound decides what a *new* group is made as; it does not move
/// a group that already exists, so the root here stays a symbol table and
/// gains its link as an entry — the same file shape libhdf5's own reopen
/// leaves behind.
#[test]
fn a_reopened_symbol_table_group_keeps_its_symbol_table() {
    use rust_hdf5::format::messages::{MSG_LINK, MSG_LINK_INFO, MSG_SYMBOL_TABLE};

    let path = copy_fixture("sohm_list.h5", "stabroot");
    append_dataset(&path, "appended", 200);

    let bytes = std::fs::read(&path).unwrap();
    let ctx = FormatContext::default_v3();
    let (_, _, root) = every_header(&bytes, &ctx)
        .into_iter()
        .find(|(p, _, _)| p == "/")
        .expect("the root group has a header");
    let kinds: Vec<u16> = root.iter().map(|m| m.msg_type).collect();
    assert!(
        kinds.contains(&MSG_SYMBOL_TABLE),
        "the root lost its symbol table: {kinds:?}"
    );
    assert!(
        !kinds.contains(&MSG_LINK) && !kinds.contains(&MSG_LINK_INFO),
        "the root was converted to link messages: {kinds:?}"
    );

    // The new link is in that symbol table, not somewhere beside it.
    let stab = root
        .iter()
        .find(|m| m.msg_type == MSG_SYMBOL_TABLE)
        .expect("a Symbol Table message");
    assert_eq!(symbol_table_targets(&bytes, &ctx, &stab.data).len(), 7);

    check_fixture_contents(&path, &[("appended", 200)]);
    libhdf5_reads_back(&path, &h5py_fixture_body(&[("appended", 200)]));
    cleanup(&path);
}

/// The fill-value message a reopen writes carries a write-time byte, and this
/// is the one path where that byte is produced while a shared-message table is
/// being laid out afresh. The `gen_sohm.c` index covers datatype, dataspace
/// and attribute messages only, so the fill value stays literal in each new
/// header — which is exactly what has to be checked, because a fill-value
/// message that had been swept into the index would put the byte in the heap
/// instead. Both policies are exercised: an `i32` dataset keeps
/// `H5D_CRT_FILL_TIME_DEF`, and a variable-length one with no explicit fill
/// value is forced to `ALLOC` by `H5D__update_oh_info` (H5Dint.c:927) even
/// though neither dataset declared a policy. h5py answers on the byte the file
/// holds, so the assertion is libhdf5's reading, not this crate's echo.
#[test]
fn an_appended_dataset_carries_its_fill_time_through_the_rebuilt_table() {
    use rust_hdf5::FillTime;

    let path = copy_fixture("sohm_list.h5", "filltime");
    {
        let file = H5File::open_rw(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([8u64])
            .create("appended")
            .unwrap()
            .write_raw(&(0..8i32).map(|j| 200 + j).collect::<Vec<_>>())
            .unwrap();
        file.write_vlen_strings_ascii("vlstr", &["a", "bb", "ccc"])
            .unwrap();
        file.close().unwrap();
    }

    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("appended").unwrap().fill_time().unwrap(),
        FillTime::IfSet
    );
    assert_eq!(
        file.dataset("vlstr").unwrap().fill_time().unwrap(),
        FillTime::Alloc
    );
    // The four datasets libhdf5 itself wrote are rewritten by the same
    // reopen; their declared policy has to come back off the disk rather
    // than be restamped from this session's default, and they still have to
    // reach their bodies through the table this reopen laid out afresh.
    for i in 0..4i32 {
        let ds = file.dataset(&format!("shared{i}")).unwrap();
        assert_eq!(
            ds.fill_time().unwrap(),
            FillTime::IfSet,
            "shared{i} lost the fill time libhdf5 gave it"
        );
        assert_eq!(ds.shape().unwrap(), vec![8]);
        assert_eq!(
            ds.read_raw::<i32>().unwrap(),
            (0..8i32).map(|j| i * 10 + j).collect::<Vec<_>>()
        );
    }
    assert_eq!(
        file.dataset("vlstr").unwrap().read_vlen_strings().unwrap(),
        vec!["a", "bb", "ccc"]
    );
    drop(file);

    let extra = [("appended", 200)];
    reference_counts_match_the_pointers(&path);
    let mut body = h5py_fixture_body(&extra).replace(
        "assert sorted(f) == sorted(EXPECTED), sorted(f)",
        "assert sorted(f) == sorted(EXPECTED + ['vlstr']), sorted(f)",
    );
    body.push_str(
        "\
def ft(name):
    return f[name].id.get_create_plist().get_fill_time()
assert ft('appended') == h5py.h5d.FILL_TIME_IFSET, ft('appended')
assert ft('vlstr') == h5py.h5d.FILL_TIME_ALLOC, ft('vlstr')
for i in range(4):
    assert ft('shared%d' % i) == h5py.h5d.FILL_TIME_IFSET, ft('shared%d' % i)
assert [s.decode() for s in f['vlstr'][()]] == ['a', 'bb', 'ccc']
",
    );
    libhdf5_reads_back(&path, &body);
    cleanup(&path);
}

/// The same for the B-tree form, which the append must keep: `list_max` is 0
/// in that fixture, so a rebuilt index that fell back to a list would be a
/// file libhdf5 never writes.
#[test]
fn a_btree_index_file_takes_a_new_dataset() {
    let path = copy_fixture("sohm_btree.h5", "btree");
    append_dataset(&path, "appended", 200);

    let extra = [("appended", 200)];
    check_fixture_contents(&path, &extra);
    let counts = reference_counts_match_the_pointers(&path);
    libhdf5_reads_back(&path, &h5py_fixture_body(&extra));
    assert!(
        counts.iter().any(|&c| c >= 4),
        "nothing in the rebuilt index is shared four ways: {counts:?}"
    );

    let index = &master_table(&path).indexes[0];
    assert_eq!(index.index_type, SOHM_INDEX_BTREE);
    assert_eq!((index.list_max, index.btree_min), (0, 0));
    cleanup(&path);
}

/// The blocks of the table a reopen replaces go back to the allocator before
/// the replacement is laid out, so repeated open/close cycles reuse them
/// instead of growing the file without bound — and the file each round writes
/// is the input the next round reopens.
#[test]
fn a_third_open_still_appends() {
    let path = copy_fixture("sohm_list.h5", "rounds");
    let mut extra = Vec::new();
    let mut sizes = Vec::new();
    for round in 0..3i32 {
        let name = ["added0", "added1", "added2"][round as usize];
        append_dataset(&path, name, 300 + round * 10);
        extra.push((name, 300 + round * 10));
        check_fixture_contents(&path, &extra);
        reference_counts_match_the_pointers(&path);
        sizes.push(std::fs::metadata(&path).unwrap().len());
    }
    libhdf5_reads_back(&path, &h5py_fixture_body(&extra));
    // Each round adds one dataset, so the file grows; what it must not do is
    // strand a whole structure per round. Two are replaced wholesale — the
    // shared-message table with its fractal heap, and the root group's symbol
    // table — and the budget is sized so that leaking either one overruns it.
    let table = master_table(&path);
    let index = &table.indexes[0];
    let table_span = index.num_messages as u64 * record_size(&FormatContext::default_v3()) as u64;
    let cfg = BTreeV1Config::default();
    let stab_span = (cfg.snode_btree_node_size(8, 8) + cfg.symbol_table_node_size(8, 8)) as u64;
    let round_growth = sizes[2] - sizes[1];
    assert!(
        round_growth < table_span * 8 + stab_span,
        "a round grew the file by {round_growth} bytes, past the {} it may take: \
         a superseded structure is not being freed",
        table_span * 8 + stab_span
    );
    cleanup(&path);
}

/// The dense storage an SWMR session published stays as it was published
/// through the session's close, so the table that close lays out counts none
/// of its attributes.
#[test]
fn a_dense_set_an_swmr_session_published_is_not_counted() {
    let path = unique_tmp("swmr_dense");
    {
        let file = H5File::options()
            .libver(LibverBound::V110)
            .shared_messages(
                &[(
                    type_flag(MSG_DATATYPE).unwrap()
                        | type_flag(MSG_DATASPACE).unwrap()
                        | type_flag(MSG_ATTRIBUTE).unwrap(),
                    0,
                )],
                50,
                40,
            )
            .create(&path)
            .unwrap();
        let ds = file.new_dataset::<i32>().shape([4u64]).create("x").unwrap();
        ds.write_raw(&[0i32, 1, 2, 3]).unwrap();
        for i in 0..10i32 {
            ds.new_attr::<i32>()
                .shape([3u64])
                .create(&format!("a{i}"))
                .unwrap()
                .write_array(&[i, 1, 2])
                .unwrap();
        }
        file.close().unwrap();
    }
    let mut w = rust_hdf5::swmr::SwmrFileWriter::open_append(&path).unwrap();
    w.start_swmr().unwrap();
    w.close().unwrap();

    reference_counts_match_the_pointers(&path);
    let file = H5File::open(&path).unwrap();
    let ds = file.dataset("x").unwrap();
    for i in 0..10i32 {
        let v: Vec<i32> = ds
            .attr(&format!("a{i}"))
            .unwrap()
            .read_numeric_as()
            .unwrap();
        assert_eq!(v, [i, 1, 2], "a{i}");
    }
    cleanup(&path);
}

/// An attribute too large for a header message stays a pointer to the index
/// when an SWMR session adds a small one beside it: the session shares what
/// it writes into the table the reopen found, so the header keeps compact
/// storage, as libhdf5 1.14.6 and 2.0 leave it after the same addition.
#[test]
fn an_oversized_shared_attribute_stays_compact_through_an_swmr_session() {
    let path = unique_tmp("swmr_oversized");
    let big: Vec<i32> = (0..20000).collect();
    {
        let file = H5File::options()
            .libver(LibverBound::V110)
            .shared_messages(
                &[(
                    type_flag(MSG_DATATYPE).unwrap()
                        | type_flag(MSG_DATASPACE).unwrap()
                        | type_flag(MSG_ATTRIBUTE).unwrap(),
                    0,
                )],
                50,
                40,
            )
            .create(&path)
            .unwrap();
        let ds = file.new_dataset::<i32>().shape([4u64]).create("x").unwrap();
        ds.write_raw(&[0i32, 1, 2, 3]).unwrap();
        ds.new_attr::<i32>()
            .shape([big.len() as u64])
            .create("big")
            .unwrap()
            .write_array(&big)
            .unwrap();
        file.close().unwrap();
    }
    assert_eq!(
        H5File::open(&path)
            .unwrap()
            .dataset("x")
            .unwrap()
            .attr_storage()
            .unwrap(),
        AttributeStorage::Compact
    );
    let mut w = rust_hdf5::swmr::SwmrFileWriter::open_append(&path).unwrap();
    let x = w.dataset_index("x").unwrap().unwrap();
    w.set_dataset_attr_numeric(x, "small", &1i32).unwrap();
    w.start_swmr().unwrap();
    w.close().unwrap();

    reference_counts_match_the_pointers(&path);
    let bytes = std::fs::read(&path).unwrap();
    let ctx = FormatContext::default_v3();
    for (_, addr, messages) in every_header(&bytes, &ctx) {
        let dense = messages.iter().any(|m| {
            m.msg_type == MSG_ATTR_INFO
                && !dense_attribute_records(&bytes, &ctx, &m.data).is_empty()
        });
        let compact = messages.iter().any(|m| m.msg_type == MSG_ATTRIBUTE);
        assert!(
            !(dense && compact),
            "the header at {addr:#x} holds attributes in its dense storage and in itself"
        );
    }
    let file = H5File::open(&path).unwrap();
    let ds = file.dataset("x").unwrap();
    assert_eq!(ds.attr_storage().unwrap(), AttributeStorage::Compact);
    let back: Vec<i32> = ds.attr("big").unwrap().read_numeric_as().unwrap();
    assert_eq!(back, big);
    let small: Vec<i32> = ds.attr("small").unwrap().read_numeric_as().unwrap();
    assert_eq!(small, [1]);
    cleanup(&path);
}

/// The case the append path was written for: a file this crate created with
/// `shared_messages` at the earliest bound — a version-2 superblock over
/// version-1 headers and symbol-table groups — reopens and takes new objects.
#[test]
fn a_crate_written_earliest_file_with_shared_messages_reopens() {
    let path = unique_tmp("earliest");
    let types = type_flag(MSG_DATATYPE).unwrap()
        | type_flag(MSG_DATASPACE).unwrap()
        | type_flag(MSG_ATTRIBUTE).unwrap();
    {
        let file = H5File::options()
            .libver(LibverBound::Earliest)
            .shared_messages(&[(types, 0)], 50, 40)
            .create(&path)
            .unwrap();
        let group = file.root_group().create_group("g").unwrap();
        for (parent, name) in [(&file.root_group(), "outer"), (&group, "inner")] {
            let ds = parent
                .new_dataset::<i32>()
                .shape([4u64])
                .create(name)
                .unwrap();
            ds.write_raw(&[7i32; 4]).unwrap();
            ds.new_attr::<f64>()
                .shape([2u64])
                .create("cal")
                .unwrap()
                .write_array(&[1.5f64, 2.5])
                .unwrap();
        }
        file.close().unwrap();
    }
    // A symbol-table group under a version-2 superblock: the shared-message
    // table is what forces the superblock up, and nothing forces the groups.
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes[8], 2, "shared messages need a version-2 superblock");
    assert!(
        bytes.windows(4).any(|w| w == b"SNOD"),
        "the earliest bound keeps symbol-table groups"
    );

    for round in 0..2i32 {
        let file = H5File::open_rw(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([4u64])
            .create(&format!("added{round}"))
            .unwrap()
            .write_raw(&[9i32; 4])
            .unwrap();
        file.close().unwrap();
    }

    let file = H5File::open(&path).unwrap();
    let mut names = file.dataset_names().unwrap();
    names.sort();
    assert_eq!(names, vec!["added0", "added1", "g/inner", "outer"]);
    for name in ["outer", "g/inner"] {
        let ds = file.dataset(name).unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), vec![7i32; 4]);
        let cal: Vec<f64> = ds.attr("cal").unwrap().read_numeric_as().unwrap();
        assert_eq!(cal, vec![1.5, 2.5]);
    }
    drop(file);
    assert_eq!(std::fs::read(&path).unwrap()[8], 2);
    libhdf5_reads_back(
        &path,
        "assert sorted(f) == ['added0', 'added1', 'g', 'outer'], sorted(f)\n\
         assert list(f['outer'][()]) == [7, 7, 7, 7]\n\
         assert list(f['g/inner'].attrs['cal']) == [1.5, 2.5]\n\
         assert list(f['added1'][()]) == [9, 9, 9, 9]\n",
    );
    cleanup(&path);
}

/// The shared-message table is the one extension message this path owns — its
/// storage is laid out afresh, so its address is recomputed. Everything else
/// the extension held is carried across unread, and a file that has both proves
/// the two do not displace each other.
#[test]
fn an_extension_message_beside_the_table_survives_the_append() {
    let path = copy_fixture("sohm_paged.h5", "paged");

    // The fixture really does have both: a shared-message table to relocate,
    // and a file space strategy that would go missing with it.
    let before = {
        let file = H5File::open(&path).unwrap();
        let ext = file.superblock_extension();
        assert!(ext.shared_message_table.is_some());
        assert!(ext.file_space_info.is_some());
        ext
    };

    append_dataset(&path, "appended", 200);

    let after = H5File::open(&path).unwrap().superblock_extension();
    assert_eq!(after.file_space_info, before.file_space_info);
    assert_eq!(after.driver_info, before.driver_info);
    assert_eq!(after.btree_k, before.btree_k);
    // The table moved with its heap, and is still named.
    let table = after
        .shared_message_table
        .expect("the appended file still declares its shared messages");
    assert_eq!(
        table.nindexes,
        before.shared_message_table.unwrap().nindexes
    );

    let extra = [("appended", 200)];
    check_fixture_contents(&path, &extra);
    reference_counts_match_the_pointers(&path);
    libhdf5_reads_back(&path, &h5py_fixture_body(&extra));
    cleanup(&path);
}

/// A committed datatype's header is written back with the messages it was
/// read with, a shared pointer included, so a session that changes the table
/// must leave the heap object it names where it is.
#[test]
fn a_committed_type_holding_a_heap_pointer_keeps_it_through_a_table_change() {
    let bytes = std::fs::read(fixture("sohm_named_attr.h5")).unwrap();
    let path = copy_fixture("sohm_named_attr.h5", "namedattr");

    // The fixture really is the awkward shape: `named_i32` is a committed
    // datatype (nothing re-encodes it) and it carries the same `cal` attribute
    // the four datasets share, so its header holds a heap pointer.
    {
        let file = H5File::open(&path).unwrap();
        assert!(file.superblock_extension().shared_message_table.is_some());
        let named = file.named_datatype("named_i32").unwrap();
        assert_eq!(named.attr_names().unwrap(), vec!["cal"]);
        let values: Vec<f64> = named.attr("cal").unwrap().read_numeric_as().unwrap();
        assert_eq!(values, vec![0.5, 1.5, 2.5]);
    }

    a_shared_message_change_goes_into_the_table(&path, &bytes);
    reference_counts_match_the_pointers(&path);
    libhdf5_reads_back(
        &path,
        "assert list(f['named_i32'].attrs['cal']) == [0.5, 1.5, 2.5]\n\
         assert int(f.attrs['added']) == 7",
    );
    cleanup(&path);
}

/// Dense attribute storage keeps its own copies of what a header would hold:
/// a record may name the shared-message heap, and an attribute body in the
/// object's dense heap may hold its datatype and dataspace as heap pointers.
/// A committed datatype keeps its dense storage across a session that changes
/// the table, so the heap objects either form names stay where they are.
#[test]
fn a_committed_type_with_shared_dense_attributes_keeps_them_through_a_table_change() {
    let Some(py) = python() else { return };
    for (label, mask) in [("fields", 0x0002 | 0x0008), ("records", 0x1000)] {
        let path = unique_tmp(&format!("dense_named_{label}"));
        let script = format!(
            "import ctypes, glob, os, sys, h5py, numpy as np\n\
             so = sorted(glob.glob(os.path.join(sys.prefix, 'lib', 'libhdf5.so.*'))) or sorted(\n\
             \x20   glob.glob(os.path.join(os.path.dirname(h5py.__file__), '..', 'h5py.libs', 'libhdf5-*.so*')))\n\
             if not so:\n\
             \x20   raise SystemExit(0)\n\
             h5 = ctypes.CDLL(so[0])\n\
             h5.H5Pcreate.restype = h5.H5Fcreate.restype = ctypes.c_int64\n\
             h5.H5Pcreate.argtypes = [ctypes.c_int64]\n\
             h5.H5Fcreate.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64, ctypes.c_int64]\n\
             h5.H5Pset_shared_mesg_nindexes.argtypes = [ctypes.c_int64, ctypes.c_uint]\n\
             h5.H5Pset_shared_mesg_index.argtypes = [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]\n\
             h5.H5Pclose.argtypes = h5.H5Fclose.argtypes = [ctypes.c_int64]\n\
             fcpl = h5.H5Pcreate(ctypes.c_int64.in_dll(h5, 'H5P_CLS_FILE_CREATE_ID_g').value)\n\
             assert fcpl >= 0\n\
             assert h5.H5Pset_shared_mesg_nindexes(fcpl, 1) >= 0\n\
             assert h5.H5Pset_shared_mesg_index(fcpl, 0, {mask}, 0) >= 0\n\
             fid = h5.H5Fcreate(r'{p}'.encode(), 2, fcpl, 0)\n\
             assert fid >= 0\n\
             h5.H5Pclose(fcpl)\n\
             h5.H5Fclose(fid)\n\
             with h5py.File(r'{p}', 'r+', libver=('latest', 'latest')) as f:\n\
             \x20   f['t'] = np.dtype('<i4')\n\
             \x20   for i in range(10):\n\
             \x20       f['t'].attrs['a%d' % i] = np.array([i, 1, 2], dtype='<i4')\n",
            p = path.display()
        );
        run(
            py,
            &["-c", &script],
            "libhdf5 committed datatype with dense attributes",
        );
        if !path.exists() {
            eprintln!(
                "skipping the libhdf5 C API check: no libhdf5 shared library in {py}'s install"
            );
            return;
        }
        let bytes = std::fs::read(&path).unwrap();
        a_shared_message_change_goes_into_the_table(&path, &bytes);
        reference_counts_match_the_pointers(&path);
        libhdf5_reads_back(
            &path,
            "for i in range(10):\n\
             \x20   assert list(f['t'].attrs['a%d' % i]) == [i, 1, 2], i\n\
             assert int(f.attrs['added']) == 7",
        );
        cleanup(&path);
    }
}

/// The offset in `sohm_group.h5` of the "SNOD" signature belonging to `/g`'s
/// own Symbol Table Node, and the root group's (lower, since it was written
/// first). Found with `h5debug`: `/g`'s object header (address from h5py's
/// `h5o.get_info(g.id).addr`) holds one Symbol Table message naming B-tree
/// address 4638; `h5debug sohm_group.h5 4638 5182` (that B-tree, then `/g`'s
/// local heap address, both from the same message) shows the tree has one
/// level-0 child — the SNOD holding `/g`'s single link — at address 5302. A
/// byte-for-byte read of the file at 5302 confirms `"SNOD"` starts there.
const ROOT_SNOD_OFFSET: usize = 2129;
const GROUP_SNOD_OFFSET: usize = 5302;

/// Flip one byte of `/g`'s Symbol Table Node signature, in a copy of
/// `sohm_group.h5` at `path`. `SymbolTableNode::decode`
/// (src/format/symbol_table.rs:100) rejects anything but the literal 4 bytes
/// `"SNOD"`, so this alone makes `read_stab` fail while leaving the Symbol
/// Table *message* in `/g`'s own header — the 16 bytes naming the B-tree and
/// heap addresses — untouched: `read_header_chain` never decodes those
/// addresses, only the message's type and raw bytes, so it still reports
/// `/g` as carrying a `MSG_SYMBOL_TABLE` message: the object is still
/// recognizable as a group by message type alone even though nothing can
/// walk what is underneath it. Both known "SNOD" offsets are checked
/// before either is touched, rather than trusting the derivation blindly —
/// if `gen_sohm.c` ever changes and the fixture is regenerated, this fails
/// loudly instead of silently corrupting the wrong node.
fn corrupt_group_snod_signature(path: &Path) {
    let mut bytes = std::fs::read(path).unwrap();
    let hits: Vec<usize> = bytes
        .windows(4)
        .enumerate()
        .filter(|(_, w)| w == b"SNOD")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        hits,
        vec![ROOT_SNOD_OFFSET, GROUP_SNOD_OFFSET],
        "sohm_group.h5's SNOD offsets moved; recompute with h5debug and update this test"
    );
    bytes[GROUP_SNOD_OFFSET] = b'X'; // 'S' -> 'X': anything but 'S' fails the signature check
    std::fs::write(path, &bytes).unwrap();
}

/// A group this writer cannot classify on reopen is preserved by its raw
/// bytes rather than rewritten, so nothing here inspects what it names. A
/// session that changes the table changes only the records it offers to and
/// the ones the headers it rewrites or frees held, so whatever that unwalked
/// subtree shares keeps the heap objects it names.
#[test]
fn a_preserved_group_with_an_unwalked_subtree_survives_a_table_change() {
    let path = copy_fixture("sohm_group.h5", "group_snod");
    corrupt_group_snod_signature(&path);
    let bytes = std::fs::read(&path).unwrap();

    a_shared_message_change_goes_into_the_table(&path, &bytes);
    let Some(py) = python() else { return };
    let script = format!(
        "import h5py\nf = h5py.File(r'{}', 'r')\nassert int(f.attrs['added']) == 7\n",
        path.display()
    );
    run(py, &["-c", &script], "h5py read-back");
    cleanup(&path);
}

/// Positive control for the test above: the same fixture, uncorrupted, opens
/// for appending and reads back exactly as `gen_sohm.c` wrote it plus the
/// appended dataset — so the preserved group above comes from the
/// corruption, not from anything else about this fixture's shape (an
/// old-format group sharing space with a SOHM index).
#[test]
fn an_intact_group_fixture_still_opens_for_appending() {
    let path = copy_fixture("sohm_group.h5", "group_intact");
    {
        let file = H5File::open_rw(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([2u64])
            .create("appended")
            .unwrap()
            .write_raw(&[9i32, 10])
            .unwrap();
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    let appended: Vec<i32> = file.dataset("appended").unwrap().read_raw().unwrap();
    assert_eq!(appended, vec![9, 10]);
    let shared0: Vec<i32> = file.dataset("shared0").unwrap().read_raw().unwrap();
    assert_eq!(shared0, vec![1, 2, 3, 4]);
    let g = file.root_group().group("g").unwrap();
    assert_eq!(
        g.link_names().unwrap(),
        vec!["corrupt_target_link".to_string()]
    );
    drop(file);
    cleanup(&path);
}

/// The append path reads the superblock extension, which most files do not
/// have: they keep working.
#[test]
fn a_file_without_shared_messages_still_opens_for_appending() {
    let path = unique_tmp("plain");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([3])
            .create("a")
            .unwrap()
            .write_raw(&[1i32, 2, 3])
            .unwrap();
        file.close().unwrap();
    }
    {
        let file = H5File::open_rw(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([3])
            .create("b")
            .unwrap()
            .write_raw(&[4i32, 5, 6])
            .unwrap();
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    let mut names = file.dataset_names().unwrap();
    names.sort();
    assert_eq!(names, vec!["a", "b"]);
    drop(file);
    cleanup(&path);
}

/// A dense attribute whose datatype and dataspace libhdf5 put in the table
/// holds the two pointers inside its heap record. The set reads, takes an
/// append, and libhdf5 reads every value back.
#[test]
fn a_dense_attribute_set_with_shared_fields_reads_and_appends() {
    let Some(py) = python() else { return };
    let path = unique_tmp("dense_shared_fields");
    let script = format!(
        "import ctypes, glob, os, sys, h5py, numpy as np\n\
         so = sorted(glob.glob(os.path.join(sys.prefix, 'lib', 'libhdf5.so.*'))) or sorted(\n\
         \x20   glob.glob(os.path.join(os.path.dirname(h5py.__file__), '..', 'h5py.libs', 'libhdf5-*.so*')))\n\
         if not so:\n\
         \x20   raise SystemExit(0)\n\
         h5 = ctypes.CDLL(so[0])\n\
         h5.H5Pcreate.restype = h5.H5Fcreate.restype = ctypes.c_int64\n\
         h5.H5Pcreate.argtypes = [ctypes.c_int64]\n\
         h5.H5Fcreate.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64, ctypes.c_int64]\n\
         h5.H5Pset_shared_mesg_nindexes.argtypes = [ctypes.c_int64, ctypes.c_uint]\n\
         h5.H5Pset_shared_mesg_index.argtypes = [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]\n\
         h5.H5Pclose.argtypes = h5.H5Fclose.argtypes = [ctypes.c_int64]\n\
         fcpl = h5.H5Pcreate(ctypes.c_int64.in_dll(h5, 'H5P_CLS_FILE_CREATE_ID_g').value)\n\
         assert fcpl >= 0\n\
         assert h5.H5Pset_shared_mesg_nindexes(fcpl, 1) >= 0\n\
         assert h5.H5Pset_shared_mesg_index(fcpl, 0, 0x0002 | 0x0008, 4) >= 0\n\
         fid = h5.H5Fcreate(r'{p}'.encode(), 2, fcpl, 0)\n\
         assert fid >= 0\n\
         h5.H5Pclose(fcpl)\n\
         h5.H5Fclose(fid)\n\
         with h5py.File(r'{p}', 'r+', libver=('latest', 'latest')) as f:\n\
         \x20   g = f.create_group('g')\n\
         \x20   for i in range(10):\n\
         \x20       g.attrs['a%d' % i] = np.arange(4, dtype='<i8') + i\n",
        p = path.display()
    );
    run(
        py,
        &["-c", &script],
        "libhdf5 dense attributes with shared fields",
    );
    if !path.exists() {
        eprintln!("skipping the libhdf5 C API check: no libhdf5 shared library in {py}'s install");
        return;
    }
    let check = |file: &H5File, extra: &[&str]| {
        let g = file.root_group().group("g").unwrap();
        let mut names = g.attr_names().unwrap();
        names.sort();
        let mut want: Vec<String> = (0..10).map(|i| format!("a{i}")).collect();
        want.extend(extra.iter().map(|s| s.to_string()));
        want.sort();
        assert_eq!(names, want);
        let a3: Vec<i64> = g.attr("a3").unwrap().read_numeric_as().unwrap();
        assert_eq!(a3, [3, 4, 5, 6]);
    };
    check(&H5File::open(&path).unwrap(), &[]);
    {
        let file = H5File::open_rw(&path).unwrap();
        check(&file, &[]);
        file.root_group()
            .group("g")
            .unwrap()
            .set_attr_numeric("b", &1i32)
            .unwrap();
        file.close().unwrap();
    }
    check(&H5File::open(&path).unwrap(), &["b"]);
    libhdf5_reads_back(
        &path,
        "g = f['g']\n\
         assert len(g.attrs) == 11, sorted(g.attrs)\n\
         assert all(list(g.attrs['a%d' % i]) == [i, i + 1, i + 2, i + 3] for i in range(10))\n\
         assert int(g.attrs['b']) == 1",
    );
    cleanup(&path);
}

/// Shared attributes in dense storage, their name records pointing into the
/// shared-message heap: the append replaces that heap, and every attribute
/// still reads back beside the new dataset.
#[test]
fn a_shared_dense_attribute_set_takes_a_new_dataset() {
    let path = copy_fixture("sohm_dense_attr.h5", "dense_shared_attr");
    append_dataset(&path, "z", 7);

    let file = H5File::open(&path).unwrap();
    for name in ["x", "y"] {
        let ds = file.dataset(name).unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), [0, 1, 2, 3], "{name}");
        let mut attrs = ds.attr_names().unwrap();
        attrs.sort();
        assert_eq!(attrs, (0..10).map(|i| format!("a{i}")).collect::<Vec<_>>());
        for i in 0..10 {
            let v: Vec<i32> = ds
                .attr(&format!("a{i}"))
                .unwrap()
                .read_numeric_as()
                .unwrap();
            assert_eq!(v, [i, 1, 2], "a{i} of {name}");
        }
    }
    let z: Vec<i32> = file.dataset("z").unwrap().read_raw().unwrap();
    assert_eq!(z, (7..15).collect::<Vec<_>>());
    drop(file);

    reference_counts_match_the_pointers(&path);
    libhdf5_reads_back(
        &path,
        "assert sorted(f) == ['x', 'y', 'z'], sorted(f)\n\
         for n in 'xy':\n\
         \x20   assert sorted(f[n].attrs) == ['a%d' % i for i in range(10)], sorted(f[n].attrs)\n\
         \x20   assert all(list(f[n].attrs['a%d' % i]) == [i, 1, 2] for i in range(10))\n\
         assert list(f['z'][()]) == list(range(7, 15))",
    );
    cleanup(&path);
}

/// What one index counts, comparable across writers: its heap objects'
/// bodies with their counts, an attribute's with each heap ID it holds
/// replaced by the body that ID names, and the class of each body it names
/// in a header.
type IndexCensus = (Vec<(Vec<u8>, u32)>, Vec<u16>);

fn table_census(path: &PathBuf) -> Vec<IndexCensus> {
    let bytes = std::fs::read(path).unwrap();
    let ctx = FormatContext::default_v3();
    let table = master_table(path);
    let objects = heap_objects(path);
    let named = |id: &[u8]| -> Vec<u8> {
        let id: [u8; SOHM_HEAP_ID_LEN] = id.try_into().unwrap();
        let mut found = objects.iter().filter_map(|o| o.get(&id));
        let (_, body) = found.next().expect("a nested heap ID names no heap object");
        body.clone()
    };
    let resolved = |body: &[u8]| -> Vec<u8> {
        let mut out = body.to_vec();
        for (_, raw) in attribute_shared_fields(body) {
            let at = raw.as_ptr() as usize - body.as_ptr() as usize + 2;
            out[at..at + SOHM_HEAP_ID_LEN].fill(0);
            out.extend(named(&raw[2..2 + SOHM_HEAP_ID_LEN]));
        }
        out
    };
    objects
        .iter()
        .zip(&table.indexes)
        .map(|(objects, header)| {
            let attributes = type_flag(MSG_ATTRIBUTE).is_some_and(|f| header.mesg_types & f != 0);
            let mut heap: Vec<(Vec<u8>, u32)> = objects
                .values()
                .map(|(rc, body)| {
                    let body = if attributes {
                        resolved(body)
                    } else {
                        body.clone()
                    };
                    (body, *rc)
                })
                .collect();
            heap.sort();
            let mut in_header: Vec<u16> = if header.index_addr == rust_hdf5::format::UNDEF_ADDR {
                Vec::new()
            } else {
                index_records(&bytes, &ctx, header)
                    .into_iter()
                    .filter_map(|r| match r {
                        Record::Ohdr { msg_type, .. } => Some(msg_type),
                        Record::Heap { .. } => None,
                    })
                    .collect()
            };
            in_header.sort();
            (heap, in_header)
        })
        .collect()
}

/// A committed type whose attributes' datatype and dataspace are shared
/// messages opens for writing, as libhdf5 1.14.6 and 2.0 open it, and a
/// session that rewrites the type's header — a dataset of that type adds a
/// link to it — and adds attributes elsewhere reads back, and counts each
/// shared body, as the same session run through libhdf5 does
/// (`gen_sohm_type_attr.py`).
fn a_committed_type_with_shared_attribute_parts_takes_a_session(name: &str) {
    let path = copy_fixture(name, "typeattr");
    {
        let file = H5File::open_rw(&path).unwrap();
        let e = file
            .new_dataset::<i64>()
            .committed_type("t")
            .shape([3u64])
            .create("e")
            .unwrap();
        e.write_raw(&[7i64, 8, 9]).unwrap();
        file.root_group().set_attr_numeric("r", &7i32).unwrap();
        file.dataset("d")
            .unwrap()
            .new_attr::<f64>()
            .shape([3u64])
            .create("more")
            .unwrap()
            .write_array(&[0.5, 1.5, 2.5])
            .unwrap();
        file.close().unwrap();
    }
    reference_counts_match_the_pointers(&path);
    {
        let file = H5File::open(&path).unwrap();
        let t = file.named_datatype("t").unwrap();
        let cal: Vec<f64> = t.attr("cal").unwrap().read_numeric_as().unwrap();
        assert_eq!(cal, [0.5, 1.5, 2.5]);
        let n: Vec<i64> = t.attr("n").unwrap().read_numeric_as().unwrap();
        assert_eq!(n, [0, 1, 2, 3]);
        let d = file.dataset("d").unwrap();
        let more: Vec<f64> = d.attr("more").unwrap().read_numeric_as().unwrap();
        assert_eq!(more, [0.5, 1.5, 2.5]);
        let e: Vec<i64> = file.dataset("e").unwrap().read_raw().unwrap();
        assert_eq!(e, [7, 8, 9]);
    }

    let script = fixture("gen_sohm_type_attr.py");
    let script = script.to_str().unwrap();
    let pythons: Vec<String> = match std::env::var("RUST_HDF5_TEST_PYTHON") {
        Ok(p) => vec![p],
        Err(_) => [
            "/home/stevek/micromamba/envs/tomo/bin/python",
            "/home/stevek/micromamba/envs/h5py316/bin/python",
        ]
        .iter()
        .map(|p| p.to_string())
        .collect(),
    };
    let report = |py: &str, file: &Path| {
        let out = std::process::Command::new(py)
            .args(["-I", script, "report", file.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    for py in pythons.iter().filter(|p| present(p)) {
        let theirs = unique_tmp("typeattr_libhdf5");
        let src = fixture(name);
        run(
            py,
            &[
                "-I",
                script,
                "replay",
                src.to_str().unwrap(),
                theirs.to_str().unwrap(),
            ],
            "libhdf5 replay",
        );
        assert_eq!(report(py, &path), report(py, &theirs), "{py}");
        assert_eq!(table_census(&path), table_census(&theirs), "{py}");
        cleanup(&theirs);
    }
    cleanup(&path);
}

#[test]
fn a_committed_type_with_shared_attribute_parts_opens_for_writing() {
    a_committed_type_with_shared_attribute_parts_takes_a_session("sohm_type_attr.h5");
}

#[test]
fn a_committed_type_with_shared_attributes_opens_for_writing() {
    a_committed_type_with_shared_attribute_parts_takes_a_session("sohm_type_attr_nested.h5");
}
