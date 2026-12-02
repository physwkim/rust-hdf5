//! Reading a *complete* object header off disk.
//!
//! An object header is a chain: chunk 0 plus every block a continuation
//! message points at. Anything that walks a file's objects — the reader
//! building its catalog, the writer rebuilding its registry on reopen — must
//! see the whole chain, because a message in a continuation block is
//! indistinguishable from one in chunk 0 as far as the file's meaning goes.
//! A walker that reads only chunk 0 does not see a shortened object; it sees
//! a different one, and on the write side it then rewrites the object as the
//! shortened version. So this lives in one place that both sides call rather
//! than as a habit each side has to remember.
//!
//! The same argument applies to *stored-shared* messages. A message whose
//! `H5O_MSG_FLAG_SHARED` bit is set holds a pointer, not a body, and its
//! first byte is a version a message decoder happily reads as its own. The
//! substitution therefore happens here too, once, before the header is handed
//! out: after [`read_object_header_full`] returns, every message body but an
//! attribute's is literal and its shared flag is clear, so no downstream
//! decoder can be given a pointer to parse. An attribute is resolved when its
//! store is read, by [`decode_attribute`].

use crate::format::dense_attr::read_dense_attribute_records;
use crate::format::fractal_heap::{collect_readable_blocks, FractalHeapHeader, HeapId};
use crate::format::messages::attribute::{
    AttributeEntry, ATTR_FLAG_SPACE_SHARED, ATTR_FLAG_TYPE_SHARED,
};
use crate::format::messages::continuation::ContinuationMessage;
use crate::format::messages::datatype::{DatatypeMessage, DatatypeNodeVersion};
use crate::format::messages::shared::{MessageStorage, MSG_FLAG_SHARED};
use crate::format::messages::MSG_FLAG_SHAREABLE;
use crate::format::messages::{
    MSG_ATTRIBUTE, MSG_DATASPACE, MSG_DATATYPE, MSG_LINK, MSG_LINK_INFO, MSG_NULL,
    MSG_OBJ_HEADER_CONTINUATION, MSG_SYMBOL_TABLE,
};
use crate::format::object_header::{
    decode_chunk_messages, sharable_message, ObjectHeader, ObjectHeaderMessage,
};
use crate::format::sohm::{SharedLocation, SharedMessagePointer, SOHM_HEAP_ID_LEN};
use crate::format::{FormatError, UNDEF_ADDR};
use crate::io::file_handle::{FileHandle, LoadError};
use crate::io::reader::{AttrForm, HandleBlockReader};
use crate::io::{FileMeta, IoResult};

/// Bound on the number of continuation blocks followed per header.
const MAX_CONT_BLOCKS: usize = 4096;

/// An object header's chunk-0 can hold more than 8 KiB of inline messages
/// (many/large attributes), but reading the whole file tail would allocate
/// gigabytes per object on a large valid file. Probe a bounded prefix; if the
/// header declares a larger chunk-0, `decode_any` reports the exact byte count
/// via `BufferTooShort` and we read precisely that much.
const HEADER_PROBE: usize = 8192;

/// Bound on committed-message indirection: a shared message read from another
/// object header can itself be shared. libhdf5 relies on the writer never
/// building a cycle; a crafted file must terminate.
const MAX_SHARED_DEPTH: usize = 8;

/// Read the object header at `addr` and return it with the messages from
/// every object-header continuation block flattened in.
///
/// Handles both wire formats:
/// - v1 headers: continuation blocks are bare v1 messages (type:u16,
///   size:u16, flags:u8, reserved:3, data, padded to 8-byte alignment).
/// - v2 headers: continuation blocks are `"OCHK"(4) + messages +
///   checksum(4)` with v2 message headers (type:u8, size:u16, flags:u8,
///   and a 2-byte creation-order field when the header tracks creation
///   order).
///
/// Nested continuations are followed; the total block count is bounded.
///
/// Every message of the returned header but an attribute holds its literal
/// body: a message stored shared (`H5O_MSG_FLAG_SHARED`) has been resolved
/// through the SOHM heap or its committed object header and its flag cleared,
/// so no caller can hand a shared pointer to a message decoder. Attributes are
/// as stored, for [`decode_attribute`].
pub(crate) fn read_object_header_full(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<(ObjectHeader, crate::format::ObjectFormat)> {
    read_object_header_at(handle, meta, addr, 0)
}

/// The blocks one object header occupies, as `(address, length)` in read
/// order: chunk zero first, then each continuation the chain names. A rewrite
/// supersedes all of them, so freeing only the first leaves the rest
/// allocated with nothing naming them.
pub(crate) type HeaderBlocks = Vec<(u64, u64)>;

/// [`read_object_header_full`], plus every block the header occupies.
///
/// A rewrite re-encodes the whole chain into one fresh chunk, so what it
/// supersedes is not chunk 0 but all of them: a caller that frees only the
/// first leaves each continuation block behind as space no free-space manager
/// records and no object claims.
pub(crate) fn read_object_header_with_blocks(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<(ObjectHeader, HeaderBlocks)> {
    let (mut header, blocks, format) = read_header_chain(handle, meta, addr)?;
    resolve_shared_messages(handle, meta, &mut header, addr, format, 0)?;
    Ok((header, blocks))
}

/// How the object header at `addr` stores each message that is not private,
/// as `(message type, storage)` in header order.
///
/// Read from the raw chain, before [`resolve_shared_messages`] substitutes
/// bodies and clears the flag: the flags byte is the observable here, so a
/// reader that has already resolved the header cannot answer this.
pub(crate) fn read_header_message_storage(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<Vec<(u16, MessageStorage)>> {
    let (header, _, _) = read_header_chain(handle, meta, addr)?;
    let mut out = Vec::new();
    for msg in &header.messages {
        let storage = if msg.stored_shared() {
            MessageStorage::Shared(SharedMessagePointer::decode(&msg.data, &meta.ctx)?.location)
        } else if msg.flags & MSG_FLAG_SHAREABLE != 0 {
            MessageStorage::Shareable
        } else {
            continue;
        };
        out.push((msg.msg_type, storage));
    }
    Ok(out)
}

/// The flags byte of every message the object header at `addr` holds, as
/// `(message type, flags)` in header order.
///
/// Read from the raw chain for the same reason
/// [`read_header_message_storage`] is: the flags are the observable, and
/// [`resolve_shared_messages`] clears the shared bit as it substitutes bodies.
///
/// Null and continuation messages are left out. A null message has no decode,
/// encode, size or copy method at all (H5Onull.c:28-49) — it is free space
/// wearing a message header — and where a chunk ends is the writer's
/// allocation strategy, so both say what the header was sized at rather than
/// what it holds.
pub(crate) fn read_header_message_flags(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<Vec<(u16, u8)>> {
    let (header, _, _) = read_header_chain(handle, meta, addr)?;
    Ok(header
        .messages
        .iter()
        .filter(|m| !matches!(m.msg_type, MSG_NULL | MSG_OBJ_HEADER_CONTINUATION))
        .map(|m| (m.msg_type, m.flags))
        .collect())
}

/// The class and version of every datatype message in the tree the object
/// header at `addr` carries, outermost first.
///
/// Read through [`read_object_header_full`], not the raw chain its two
/// neighbours above use, precisely because a stored-shared datatype must be
/// followed: the version that describes the object is the one the committed
/// type's own header carries.
pub(crate) fn read_header_datatype_versions(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<Vec<DatatypeNodeVersion>> {
    let (header, _) = read_object_header_full(handle, meta, addr)?;
    let msg = header
        .messages
        .iter()
        .find(|m| m.msg_type == MSG_DATATYPE)
        .ok_or_else(|| {
            crate::io::IoError::NotFound(format!(
                "object header at {addr:#x} holds no datatype message"
            ))
        })?;
    Ok(DatatypeMessage::decode_versions(&msg.data)?)
}

/// Whether the object header at `addr` tracks its times, in the place its
/// version keeps them; see [`ObjectHeader::header_times`].
///
/// Read from the raw chain like its two neighbours above: a version-1 header
/// keeps its time in a message, and the resolving read path is one more thing
/// between the bytes and the answer than this question needs.
pub(crate) fn read_header_tracks_times(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<bool> {
    let stored = read_stored_header(handle, meta, addr)?;
    Ok(!matches!(
        stored.header.header_times(stored.format)?,
        crate::format::object_header::HeaderTimes::Untracked
    ))
}

/// One message of a superblock extension, kept as it was read.
///
/// Uninterpreted on purpose: what a rewrite must reproduce is the message, not
/// this crate's understanding of it, so a type it has no decoder for survives
/// exactly as one it does.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ExtensionMessage {
    pub msg_type: u16,
    pub flags: u8,
    pub body: Vec<u8>,
}

/// Every message of the superblock extension at `addr`, and every block the
/// extension's header chain occupies.
///
/// Read from the raw chain rather than from the decoded
/// [`SuperblockExtension`](crate::io::reader::SuperblockExtension): that view
/// keeps only the four messages this crate models, so re-emitting from it
/// would silently drop any other the file holds. Two are left out here
/// because they are structure, not content — the continuation message that
/// names the next block, and the null message that is free space inside one.
pub(crate) fn superblock_extension_messages(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<(Vec<ExtensionMessage>, HeaderBlocks)> {
    let (header, blocks, _) = read_header_chain(handle, meta, addr)?;
    let messages = header
        .messages
        .iter()
        .filter(|m| !matches!(m.msg_type, MSG_NULL | MSG_OBJ_HEADER_CONTINUATION))
        .map(|m| ExtensionMessage {
            msg_type: m.msg_type,
            flags: m.flags,
            body: m.data.clone(),
        })
        .collect();
    Ok((messages, blocks))
}

/// [`read_object_header_full`], with the committed-message indirection depth
/// already reached.
fn read_object_header_at(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
    depth: usize,
) -> IoResult<(ObjectHeader, crate::format::ObjectFormat)> {
    let (mut header, _, format) = read_header_chain(handle, meta, addr)?;
    resolve_shared_messages(handle, meta, &mut header, addr, format, depth)?;
    Ok((header, format))
}

/// Chunk 0 and every continuation block it leads to, flattened into one
/// message list and nothing else done to them, with the `(address, length)` of
/// every block that list was read out of — chunk 0 first, then the
/// continuations in the order they were followed.
fn read_header_chain(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<(ObjectHeader, HeaderBlocks, crate::format::ObjectFormat)> {
    // One load: a torn continuation is re-read along with chunk 0, which
    // states its length.
    handle.load_metadata(|| {
        let ctx = &meta.ctx;
        let buf = handle.load_speculative(addr, HEADER_PROBE, |b| {
            match ObjectHeader::load(b, meta.write_intent) {
                Err(FormatError::BufferTooShort { needed, .. }) => needed,
                _ => b.len(),
            }
        })?;
        let (mut header, chunk0_len) = ObjectHeader::load(&buf, meta.write_intent)?;
        let mut blocks = vec![(addr, chunk0_len as u64)];

        // A v1 header has no "OHDR" signature; detect by it.
        let is_v2 = buf.len() >= 4 && buf[0..4] == crate::format::object_header::OHDR_SIGNATURE;
        // v2 creation-order tracking is recorded in object-header flag bit 2.
        let track_creation_order = is_v2 && (header.flags & 0x04) != 0;

        let collect = |msgs: &[ObjectHeaderMessage],
                       out: &mut HeaderBlocks|
         -> crate::format::FormatResult<()> {
            for msg in msgs {
                if msg.msg_type == MSG_OBJ_HEADER_CONTINUATION {
                    let (cont, _) = ContinuationMessage::decode(&msg.data, ctx)?;
                    out.push((cont.offset, cont.length));
                }
            }
            Ok(())
        };

        let mut pending: HeaderBlocks = Vec::new();
        collect(&header.messages, &mut pending)?;

        let mut visited = std::collections::HashSet::new();
        let mut blocks_read = 0usize;

        let mut next = 0;
        while let Some(&(cont_addr, cont_len)) = pending.get(next) {
            next += 1;
            if cont_addr == addr {
                return Err(FormatError::InvalidData(format!(
                    "a continuation message names the header's own chunk 0 at {addr:#x}: \
                     incorrect cache entry type"
                ))
                .into());
            }
            // A chunk already loaded comes back from the cache as it is, so
            // it loads once; 2.0 refuses it instead (H5Oint.c:1064 at
            // eeba6ab8), 1.14.6 only asserts.
            if !visited.insert(cont_addr) {
                continue;
            }
            blocks_read += 1;
            if blocks_read > MAX_CONT_BLOCKS {
                break;
            }

            // The continuation message states the chunk's exact length, and a v2
            // chunk's checksum covers exactly that image: a short read would check
            // a different buffer than the writer hashed.
            let cont_buf = handle.read_at(cont_addr, cont_len)?;
            blocks.push((cont_addr, cont_len));
            let mut new_msgs = Vec::new();
            parse_continuation_block(
                &cont_buf,
                is_v2,
                track_creation_order,
                meta.write_intent,
                &mut new_msgs,
            )?;
            collect(&new_msgs, &mut pending)?;
            header.messages.extend(new_msgs);
        }

        let format = if is_v2 {
            crate::format::ObjectFormat::Modern
        } else {
            crate::format::ObjectFormat::Legacy
        };
        Ok((header, blocks, format))
    })
}

/// The chunks of the header at `addr` that loading it with the file open for
/// writing changes, each with its address and the image libhdf5 writes back
/// over it when the file closes; see
/// [`chunks_dirtied_by_load`](crate::format::object_header::chunks_dirtied_by_load).
pub(crate) fn chunks_dirtied_by_load(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<Vec<(u64, Vec<u8>)>> {
    let (_, blocks, _) = read_header_chain(handle, meta, addr)?;
    let images = blocks
        .iter()
        .map(|&(at, len)| handle.read_at(at, len))
        .collect::<std::io::Result<Vec<_>>>()?;
    Ok(
        crate::format::object_header::chunks_dirtied_by_load(&images)?
            .into_iter()
            .map(|(i, image)| (blocks[i].0, image))
            .collect(),
    )
}

/// An object header exactly as stored: shared messages unresolved, and the
/// hard link count read from wherever the header's version keeps it.
pub(crate) struct StoredHeader {
    pub header: ObjectHeader,
    pub blocks: HeaderBlocks,
    pub format: crate::format::ObjectFormat,
    pub nlink: u32,
}

/// Read the object header at `addr` as stored.
pub(crate) fn read_stored_header(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<StoredHeader> {
    let (header, blocks, _) = read_header_chain(handle, meta, addr)?;
    let (format, nlink) = stored_link_count(handle, &header, addr)?;
    Ok(StoredHeader {
        header,
        blocks,
        format,
        nlink,
    })
}

/// The hard link count `header`, read at `addr`, records: the version-1
/// prefix field, or a version-2 header's Object Reference Count message,
/// which `H5O__link_oh` writes only for a count above one. Loading the header
/// decodes every such message and keeps the last (`H5O__chunk_deserialize`).
pub(crate) fn stored_link_count(
    handle: &FileHandle,
    header: &ObjectHeader,
    addr: u64,
) -> IoResult<(crate::format::ObjectFormat, u32)> {
    use crate::format::messages::MSG_OBJ_REF_COUNT;
    use crate::format::object_header::OHDR_SIGNATURE;
    use crate::format::ObjectFormat;
    let prefix = handle.read_at(addr, 8)?;
    Ok(if prefix[..4] == OHDR_SIGNATURE {
        let mut nlink = 1;
        for m in header
            .messages
            .iter()
            .filter(|m| m.msg_type == MSG_OBJ_REF_COUNT)
        {
            nlink = match m.data.get(..5) {
                Some(&[0, a, b, c, d]) => u32::from_le_bytes([a, b, c, d]),
                _ => {
                    return Err(FormatError::InvalidData(format!(
                        "the object header at {addr:#x} has a reference count message \
                         that does not decode"
                    ))
                    .into())
                }
            };
        }
        (ObjectFormat::Modern, nlink)
    } else {
        let nlink = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]);
        (ObjectFormat::Legacy, nlink)
    })
}

/// What the object at `addr` holds of the file's shared-message table.
#[derive(Debug, Clone, Default)]
pub(crate) struct SharedMessageUse {
    /// It holds something an index counts: a pointer into the heap, in either
    /// form below, or a first copy an index records where it stands
    /// (`H5O_MSG_FLAG_SHAREABLE`, H5SM.c:1400 at eeba6ab8). A header that
    /// does stops matching the table it was counted in once it is rewritten
    /// or freed.
    pub(crate) holds: bool,
    /// Why it cannot keep its bytes across a rewrite of the table, or `None`
    /// when it can.
    ///
    /// A rewritten table reassigns every heap ID in the file, so an object
    /// left untouched must be one that names no heap object. Two things
    /// disqualify it:
    ///
    /// * It resolves something through the heap. Both forms libhdf5 stores
    ///   count — a whole message replaced by a pointer
    ///   (`H5O_MSG_FLAG_SHARED`), and the datatype or dataspace of an
    ///   attribute, whose pointer sits inside the attribute body and is
    ///   flagged there instead (`H5O_ATTR_FLAG_TYPE_SHARED` /
    ///   `H5O_ATTR_FLAG_SPACE_SHARED`). Dense attribute storage keeps its
    ///   bytes with the header and holds both forms too. A pointer to a
    ///   *committed* object header is not one of these: it names an object,
    ///   not a heap object, and survives the heap being rebuilt.
    /// * It names other objects. Everything below a preserved group keeps its
    ///   bytes with it, and the reopen never walked that subtree — the object
    ///   is preserved precisely because the walk could not model it — so
    ///   nothing here can say whether anything down there shares.
    pub(crate) blocks_rebuild: Option<&'static str>,
    /// What its own messages hold of the table, as [`held_shares`] lists it.
    pub(crate) shares: Vec<HeldShare>,
    /// Its messages of a shareable class, as stored.
    pub(crate) stored: Vec<ObjectHeaderMessage>,
}

/// One thing an object header's messages hold of the shared-message table.
/// The table counts each of them, so a rewrite that holds the same list
/// leaves the table as it is.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum HeldShare {
    /// A message stored as a pointer to a heap object (`H5O_MSG_FLAG_SHARED`).
    Pointer(u16, [u8; SOHM_HEAP_ID_LEN]),
    /// A pointer in the datatype or dataspace field of an attribute stored
    /// literally, by the class of that field.
    Nested(u16, [u8; SOHM_HEAP_ID_LEN]),
    /// A first copy an index records where it stands
    /// (`H5O_MSG_FLAG_SHAREABLE`), by class and body.
    InPlace(u16, Vec<u8>),
}

/// What `messages` hold of the shared-message table, sorted.
pub(crate) fn held_shares(
    messages: &[ObjectHeaderMessage],
    ctx: &crate::format::FormatContext,
) -> Vec<HeldShare> {
    let heap_id = |bytes: &[u8]| {
        SharedMessagePointer::decode(bytes, ctx)
            .ok()
            .filter(|p| p.location == SharedLocation::Sohm)
            .map(|p| p.heap_id)
    };
    let mut held = Vec::new();
    for m in messages {
        if m.stored_shared() {
            held.extend(heap_id(&m.data).map(|id| HeldShare::Pointer(m.msg_type, id)));
        } else if m.msg_type == MSG_ATTRIBUTE {
            for (class, field) in [MSG_DATATYPE, MSG_DATASPACE]
                .into_iter()
                .zip(shared_attribute_fields(&m.data))
            {
                held.extend(
                    field
                        .and_then(heap_id)
                        .map(|id| HeldShare::Nested(class, id)),
                );
            }
        }
        if m.flags & MSG_FLAG_SHAREABLE != 0 {
            held.push(HeldShare::InPlace(m.msg_type, m.data.clone()));
        }
    }
    held.sort();
    held
}

/// [`SharedMessageUse`] of the object at `addr`.
pub(crate) fn shared_message_use(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<SharedMessageUse> {
    let (header, _, format) = read_header_chain(handle, meta, addr)?;
    let in_heap = |bytes: &[u8]| {
        SharedMessagePointer::decode(bytes, &meta.ctx)
            .is_ok_and(|p| p.location == SharedLocation::Sohm)
    };
    let mut found = SharedMessageUse {
        shares: held_shares(&header.messages, &meta.ctx),
        stored: header
            .messages
            .iter()
            .filter(|m| sharable_message(m.msg_type))
            .cloned()
            .collect(),
        ..SharedMessageUse::default()
    };
    let blocks = |found: &mut SharedMessageUse, why| {
        found.holds = true;
        found.blocks_rebuild.get_or_insert(why);
    };
    for msg in &header.messages {
        if msg.stored_shared() && in_heap(&msg.data) {
            blocks(&mut found, "holds a shared object header message");
        }
        if msg.flags & MSG_FLAG_SHAREABLE != 0 {
            found.holds = true;
        }
        if matches!(msg.msg_type, MSG_LINK | MSG_LINK_INFO | MSG_SYMBOL_TABLE) {
            found
                .blocks_rebuild
                .get_or_insert("names objects of its own, which would keep their bytes with it");
        }
    }
    let dense = AttrForm::of(&header, format, &meta.ctx).and_then(|form| match form {
        AttrForm::Dense(info) => handle.load_metadata(|| {
            read_dense_attribute_records(&info, &meta.ctx, &mut HandleBlockReader { handle })?
                .whole()
        }),
        AttrForm::Compact => Ok(Vec::new()),
    });
    let Ok(dense) = dense else {
        blocks(
            &mut found,
            "holds attribute storage this writer cannot read",
        );
        return Ok(found);
    };
    let attributes = header
        .messages
        .iter()
        .filter(|m| m.msg_type == MSG_ATTRIBUTE)
        .map(|m| (m.stored_shared(), m.data.as_slice()))
        .chain(dense.iter().map(|r| (r.shared, r.stored.as_slice())));
    for (shared, stored) in attributes {
        if shared && in_heap(stored) {
            blocks(&mut found, "holds a shared object header message");
        }
        if !shared
            && shared_attribute_fields(stored)
                .into_iter()
                .flatten()
                .any(in_heap)
        {
            blocks(
                &mut found,
                "holds an attribute whose datatype or dataspace is a shared object header \
                 message",
            );
        }
    }
    Ok(found)
}

/// The object header address of the committed (named) datatype the object at
/// `addr` declares its datatype from, or `None` when it holds its own.
///
/// [`read_object_header_full`] substitutes the named type's literal datatype
/// message for the pointer, which is what every reader wants and what makes a
/// rewrite of that header silently detach the dataset from the name. A rewrite
/// therefore asks this of the *raw* chain and re-emits the pointer, so
/// `H5Tget_class`-level equality and `H5Tcommitted` both survive it.
pub(crate) fn committed_datatype_address(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<Option<u64>> {
    let (header, _, _) = read_header_chain(handle, meta, addr)?;
    let Some(msg) = header.messages.iter().find(|m| m.msg_type == MSG_DATATYPE) else {
        return Ok(None);
    };
    if !msg.stored_shared() {
        return Ok(None);
    }
    let ptr = SharedMessagePointer::decode(&msg.data, &meta.ctx)?;
    Ok((ptr.location == SharedLocation::Committed).then_some(ptr.oh_addr))
}

/// The pointer bytes of whichever of an attribute's datatype and dataspace
/// its flags byte says are stored shared — datatype first.
///
/// Both slots are empty when the message is not an attribute this crate reads
/// that way at all, which is the same answer as an attribute that shares
/// neither field: a caller only ever asks what there is to follow. The version
/// and length checks are the ones [`resolve_shared_attribute_fields`] makes
/// before it splices.
fn shared_attribute_fields(body: &[u8]) -> [Option<&[u8]>; 2] {
    let fields = || {
        if body.len() < 8 || body[0] < 2 {
            return None;
        }
        let flags = body[1];
        if flags & (ATTR_FLAG_TYPE_SHARED | ATTR_FLAG_SPACE_SHARED) == 0 {
            return None;
        }
        let name_size = u16::from_le_bytes([body[2], body[3]]) as usize;
        let dt_size = u16::from_le_bytes([body[4], body[5]]) as usize;
        let ds_size = u16::from_le_bytes([body[6], body[7]]) as usize;
        let hdr_len: usize = if body[0] >= 3 { 9 } else { 8 };
        let name_end = hdr_len.checked_add(name_size)?;
        let dt_end = name_end.checked_add(dt_size)?;
        let ds_end = dt_end.checked_add(ds_size)?;
        if body.len() < ds_end {
            return None;
        }
        Some([
            (flags & ATTR_FLAG_TYPE_SHARED != 0).then(|| &body[name_end..dt_end]),
            (flags & ATTR_FLAG_SPACE_SHARED != 0).then(|| &body[dt_end..ds_end]),
        ])
    };
    fields().unwrap_or([None, None])
}

/// Replace every stored-shared message body in `header` that is read (see
/// [`ObjectHeader::read_messages`]) with the literal message it points at, and
/// clear the shared flag. A later copy keeps its pointer, as libhdf5 never
/// follows it.
///
/// This is `H5O__shared_decode`'s job in libhdf5, where it runs inside each
/// message class's decode. The port decodes message bodies lazily from raw
/// bytes at many call sites, so the substitution happens once here instead:
/// after this returns, `msg.data` is the message. Attributes are left as
/// stored: libhdf5 decodes one only when it is read, so a pointer in one that
/// does not resolve fails that read and not the object's.
fn resolve_shared_messages(
    handle: &FileHandle,
    meta: &FileMeta,
    header: &mut ObjectHeader,
    self_addr: u64,
    format: crate::format::ObjectFormat,
    depth: usize,
) -> IoResult<()> {
    // Whole-message sharing: the body is a shared pointer.
    let mut resolved: Vec<(usize, Vec<u8>)> = Vec::new();
    for i in header.read_positions() {
        let msg = &header.messages[i];
        if !msg.stored_shared() || msg.msg_type == MSG_ATTRIBUTE {
            continue;
        }
        let here = Referrer {
            messages: &header.messages,
            addr: self_addr,
            format,
        };
        let (body, _) = resolve_shared_body(handle, meta, msg.msg_type, &msg.data, here, depth)?;
        resolved.push((i, body));
    }
    for (i, body) in resolved {
        header.messages[i].data = body;
        header.messages[i].flags &= !MSG_FLAG_SHARED;
    }
    Ok(())
}

/// One attribute message as `H5O__attr_decode` reads it, from either store:
/// the body is followed first when the message is stored shared, then the
/// datatype and dataspace its own flags byte says are shared.
///
/// `siblings`, `self_addr` and `format` are the header the attribute belongs
/// to, for a committed datatype that is that same object and for the header
/// its datatype decodes in.
pub(crate) fn decode_attribute(
    handle: &FileHandle,
    meta: &FileMeta,
    stored: &[u8],
    shared: bool,
    siblings: &[ObjectHeaderMessage],
    self_addr: u64,
    format: crate::format::ObjectFormat,
) -> IoResult<AttributeEntry> {
    let here = Referrer {
        messages: siblings,
        addr: self_addr,
        format,
    };
    let whole = shared
        .then(|| resolve_shared_body(handle, meta, MSG_ATTRIBUTE, stored, here, 0))
        .transpose()?;
    let (body, here) = match &whole {
        Some((body, decoded_in)) => (
            body.as_slice(),
            Referrer {
                format: *decoded_in,
                ..here
            },
        ),
        None => (stored, here),
    };
    let fields = resolve_shared_attribute_fields(handle, meta, body, here, 0)?;
    let (body, named_type, type_decoded_in) = match &fields {
        Some(f) => (f.body.as_slice(), f.named_type, f.type_decoded_in),
        None => (body, None, here.format),
    };
    let relaxed = type_decoded_in == crate::format::ObjectFormat::Modern;
    Ok(AttributeEntry::parse_named(
        body, &meta.ctx, named_type, relaxed,
    )?)
}

/// The object header a shared pointer is read in: its messages, for a
/// committed pointer back to the header itself, its address and its format.
#[derive(Clone, Copy)]
struct Referrer<'a> {
    messages: &'a [ObjectHeaderMessage],
    addr: u64,
    format: crate::format::ObjectFormat,
}

/// An attribute body with its shared fields replaced by their content.
struct ResolvedAttributeFields {
    body: Vec<u8>,
    /// The committed datatype header the type field pointed to.
    named_type: Option<u64>,
    /// The header the datatype decodes in, as [`resolve_shared_body`] says.
    type_decoded_in: crate::format::ObjectFormat,
}

/// A shared message's heap read that failed, `torn` when a block of the heap
/// failed its checksum, which [`FileHandle::load_metadata`] reads again.
struct SharedLoad {
    torn: bool,
    error: FormatError,
}

impl From<FormatError> for SharedLoad {
    fn from(error: FormatError) -> Self {
        Self { torn: false, error }
    }
}

impl LoadError for SharedLoad {
    fn is_checksum_mismatch(&self) -> bool {
        self.torn || self.error.is_checksum_mismatch()
    }
}

/// Resolve one shared pointer of message type `msg_type` into the literal
/// message body it names (`H5O__shared_read`), with the format of the header
/// libhdf5 decodes that body in: for a committed message the header holding
/// it, otherwise `here`, the one the pointer is read in. A committed pointer
/// back to `here` is answered from its messages — an attribute whose datatype
/// is the committed datatype it hangs off.
fn resolve_shared_body(
    handle: &FileHandle,
    meta: &FileMeta,
    msg_type: u16,
    ptr_bytes: &[u8],
    here: Referrer<'_>,
    depth: usize,
) -> IoResult<(Vec<u8>, crate::format::ObjectFormat)> {
    let invalid = |msg: String| crate::io::IoError::Format(FormatError::InvalidData(msg));

    if depth >= MAX_SHARED_DEPTH {
        return Err(invalid(format!(
            "shared message indirection deeper than {MAX_SHARED_DEPTH} levels"
        )));
    }
    let ptr = SharedMessagePointer::decode(ptr_bytes, &meta.ctx)?;
    match ptr.location {
        SharedLocation::Sohm => {
            let table = meta.sohm.as_ref().ok_or_else(|| {
                invalid(format!(
                    "message type {msg_type:#04x} is shared in the heap but the file has no \
                     shared message table"
                ))
            })?;
            let heap_addr = table.heap_addr(msg_type).ok_or_else(|| {
                invalid(format!(
                    "no shared-message index covers message type {msg_type:#04x}"
                ))
            })?;
            let handle: &FileHandle = handle;
            let body = handle
                .load_metadata(|| {
                    let mut br = HandleBlockReader { handle };
                    let fh_header = FractalHeapHeader::read(heap_addr, &meta.ctx, &mut br)?;
                    // The same heap-ID reader dense links and dense attributes use: a
                    // shared message can be managed, tiny or huge exactly as any other
                    // heap object can, and the ID says which.
                    let id = HeapId::parse(&ptr.heap_id, &fh_header, &meta.ctx)?;
                    let blocks = collect_readable_blocks(&fh_header, &meta.ctx, &mut br);
                    blocks
                        .object(&id, &fh_header, &meta.ctx, &mut br)
                        .map_err(|error| SharedLoad {
                            torn: blocks.checksum_mismatch(),
                            error,
                        })
                })
                .map_err(|e| crate::io::IoError::from(e.error))?;
            Ok((body, here.format))
        }
        SharedLocation::Committed => {
            let target;
            let there = if ptr.oh_addr == here.addr {
                here
            } else {
                let (header, _, format) = read_header_chain(handle, meta, ptr.oh_addr)?;
                target = header;
                Referrer {
                    messages: &target.messages,
                    addr: ptr.oh_addr,
                    format,
                }
            };
            let msg = there
                .messages
                .iter()
                .find(|m| m.msg_type == msg_type)
                .ok_or_else(|| {
                    invalid(format!(
                        "object header at {:#x} holds no message of type {msg_type:#04x} for a \
                     committed shared message",
                        ptr.oh_addr
                    ))
                })?;
            if msg.stored_shared() {
                return resolve_shared_body(handle, meta, msg_type, &msg.data, there, depth + 1);
            }
            Ok((msg.data.clone(), there.format))
        }
        // `H5O__shared_read` asserts the message is stored shared; a file that
        // flags a message shared and then says it is not is corrupt.
        SharedLocation::Unshared | SharedLocation::Here => Err(invalid(format!(
            "message type {msg_type:#04x} is flagged shared but its pointer says it is not \
             stored shared"
        ))),
    }
}

/// Splice the literal datatype/dataspace into an attribute message whose
/// flags byte says either is shared, returning the rewritten body.
///
/// Returns `None` when nothing is shared, so the common attribute costs only
/// the flags check. The attribute flags byte is defined from version 2 on
/// (`H5O__attr_decode` skips it as unused before that), and the 8-byte field
/// alignment applies only to version 1, so a rewritten attribute never needs
/// padding recomputed.
fn resolve_shared_attribute_fields(
    handle: &FileHandle,
    meta: &FileMeta,
    body: &[u8],
    here: Referrer<'_>,
    depth: usize,
) -> IoResult<Option<ResolvedAttributeFields>> {
    if body.len() < 8 || body[0] < 2 {
        return Ok(None);
    }
    let flags = body[1];
    if flags & (ATTR_FLAG_TYPE_SHARED | ATTR_FLAG_SPACE_SHARED) == 0 {
        return Ok(None);
    }
    let name_size = u16::from_le_bytes([body[2], body[3]]) as usize;
    let dt_size = u16::from_le_bytes([body[4], body[5]]) as usize;
    let ds_size = u16::from_le_bytes([body[6], body[7]]) as usize;
    // Version 3 adds the name character-set byte.
    let hdr_len = if body[0] >= 3 { 9 } else { 8 };
    let name_end = hdr_len + name_size;
    let dt_end = name_end + dt_size;
    let ds_end = dt_end + ds_size;
    if body.len() < ds_end {
        return Err(crate::io::IoError::Format(FormatError::BufferTooShort {
            needed: ds_end,
            available: body.len(),
        }));
    }

    let resolve = |handle: &FileHandle, msg_type: u16, range: std::ops::Range<usize>| {
        resolve_shared_body(handle, meta, msg_type, &body[range], here, depth)
    };
    let ((datatype, type_decoded_in), named_type) = if flags & ATTR_FLAG_TYPE_SHARED != 0 {
        let ptr = SharedMessagePointer::decode(&body[name_end..dt_end], &meta.ctx)?;
        let named = (ptr.location == SharedLocation::Committed).then_some(ptr.oh_addr);
        (resolve(handle, MSG_DATATYPE, name_end..dt_end)?, named)
    } else {
        ((body[name_end..dt_end].to_vec(), here.format), None)
    };
    let dataspace = if flags & ATTR_FLAG_SPACE_SHARED != 0 {
        resolve(handle, MSG_DATASPACE, dt_end..ds_end)?.0
    } else {
        body[dt_end..ds_end].to_vec()
    };

    let (Ok(dt_len), Ok(ds_len)) = (
        u16::try_from(datatype.len()),
        u16::try_from(dataspace.len()),
    ) else {
        return Err(crate::io::IoError::Format(FormatError::InvalidData(
            "shared attribute datatype/dataspace does not fit an attribute message".into(),
        )));
    };

    let mut out = Vec::with_capacity(hdr_len + name_size + datatype.len() + dataspace.len());
    out.extend_from_slice(&body[..hdr_len]);
    // The spliced-in bodies are literal, so the attribute is no longer sharing
    // either field; any other bit stays for the decode to refuse.
    out[1] = flags & !(ATTR_FLAG_TYPE_SHARED | ATTR_FLAG_SPACE_SHARED);
    out[4..6].copy_from_slice(&dt_len.to_le_bytes());
    out[6..8].copy_from_slice(&ds_len.to_le_bytes());
    out.extend_from_slice(&body[hdr_len..name_end]);
    out.extend_from_slice(&datatype);
    out.extend_from_slice(&dataspace);
    out.extend_from_slice(&body[ds_end..]);
    Ok(Some(ResolvedAttributeFields {
        body: out,
        named_type,
        type_decoded_in,
    }))
}

/// Parse the messages out of a single object-header continuation block.
///
/// For v2 (`is_v2`) the block is `"OCHK"(4) + messages + checksum(4)`;
/// for v1 it is bare messages. Null/padding messages (type 0) are skipped.
///
/// A v2 block is checked whole before any message is taken from it, the way
/// `H5O__cache_chk_verify_chksum` and `H5O__chunk_deserialize` check it:
/// signature first, then the Jenkins checksum over the entire chunk image.
/// Version 1 has neither.
fn parse_continuation_block(
    cont_buf: &[u8],
    is_v2: bool,
    track_creation_order: bool,
    write_intent: bool,
    out: &mut Vec<ObjectHeaderMessage>,
) -> crate::format::FormatResult<()> {
    let (format, area) = if is_v2 {
        // "OCHK"(4) signature + messages + checksum(4).
        if cont_buf.len() < 8 {
            return Err(FormatError::BufferTooShort {
                needed: 8,
                available: cont_buf.len(),
            });
        }
        if cont_buf[0..4] != *b"OCHK" {
            return Err(FormatError::InvalidSignature);
        }
        let msgs_end = cont_buf.len() - 4; // strip trailing checksum
        let stored = u32::from_le_bytes([
            cont_buf[msgs_end],
            cont_buf[msgs_end + 1],
            cont_buf[msgs_end + 2],
            cont_buf[msgs_end + 3],
        ]);
        let computed = crate::format::checksum::checksum_metadata(&cont_buf[..msgs_end]);
        if stored != computed {
            return Err(FormatError::ChecksumMismatch {
                expected: stored,
                computed,
            });
        }
        (crate::format::ObjectFormat::Modern, &cont_buf[4..msgs_end])
    } else {
        (crate::format::ObjectFormat::Legacy, cont_buf)
    };
    let messages = decode_chunk_messages(format, track_creation_order, area, write_intent)?;
    out.extend(messages.into_iter().filter(|m| m.msg_type != MSG_NULL));
    Ok(())
}

/// Decode the datatype a message carries.
///
/// Every read path that wants a type from an object-header message goes
/// through here. The message it is handed came out of
/// [`read_object_header_full`], so a stored-shared datatype has already been
/// substituted for its literal body; a message still carrying the shared flag
/// at this point never passed through the resolver, and decoding its bytes as
/// a datatype would read `H5O_shared_t`'s version byte as a version and class
/// of its own rather than fail.
///
/// `addr` and `format` are the object header `msg` was read out of.
pub(crate) fn read_datatype_message(
    handle: &FileHandle,
    meta: &FileMeta,
    msg: &ObjectHeaderMessage,
    addr: u64,
    format: crate::format::ObjectFormat,
) -> IoResult<DatatypeMessage> {
    let modern = |format| format == crate::format::ObjectFormat::Modern;
    if msg.stored_shared() {
        // Not reachable through `read_object_header_full`; a caller that
        // assembled the message some other way gets told, not mis-decoded.
        let here = Referrer {
            messages: &[],
            addr: UNDEF_ADDR,
            format,
        };
        let (body, decoded_in) =
            resolve_shared_body(handle, meta, msg.msg_type, &msg.data, here, 0)?;
        let (dt, _) =
            DatatypeMessage::decode_in(&body, || Ok::<_, FormatError>(modern(decoded_in)))?;
        return Ok(dt);
    }
    let (dt, _) = DatatypeMessage::decode_in(&msg.data, || {
        datatype_decoded_in(handle, meta, addr).map(modern)
    })?;
    Ok(dt)
}

/// The format of the header libhdf5 decodes the datatype message of the
/// object at `addr` in, which [`read_object_header_full`] no longer shows once
/// it has put a committed type's body in place of the pointer to it.
fn datatype_decoded_in(
    handle: &FileHandle,
    meta: &FileMeta,
    addr: u64,
) -> IoResult<crate::format::ObjectFormat> {
    let (header, _, format) = read_header_chain(handle, meta, addr)?;
    match header.messages.iter().find(|m| m.msg_type == MSG_DATATYPE) {
        Some(msg) if msg.stored_shared() => {
            let here = Referrer {
                messages: &header.messages,
                addr,
                format,
            };
            Ok(resolve_shared_body(handle, meta, MSG_DATATYPE, &msg.data, here, 0)?.1)
        }
        _ => Ok(format),
    }
}
