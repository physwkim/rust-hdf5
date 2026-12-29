/// Object Header v2 encode/decode.
///
/// The Object Header is the primary metadata container in HDF5. Every named
/// object (group, dataset, committed datatype) has one. Version 2 headers use
/// the "OHDR" signature and end with a Jenkins checksum.
///
/// Layout of the header prefix (before messages):
/// ```text
/// "OHDR" (4 bytes)
/// Version: 2 (1 byte)
/// Flags (1 byte):
///   bits 0-1: chunk#0 data-size encoding (0=1B, 1=2B, 2=4B, 3=8B)
///   bit 2:    attribute creation order tracked
///   bit 3:    attribute creation order indexed
///   bit 4:    non-default attribute storage phase-change thresholds
///   bit 5:    store access/modify/change/birth timestamps
/// [if bit 5 set: 4x uint32 timestamps (16 bytes)]
/// [if bit 4 set: max_compact(u16) + min_dense(u16) (4 bytes)]
/// chunk0_data_size: 1/2/4/8 bytes depending on bits 0-1
/// <messages>
/// Checksum (4 bytes)
/// ```
///
/// Each message (v2 format):
/// ```text
/// msg_type:       u8
/// msg_data_size:  u16 LE
/// msg_flags:      u8
/// [if obj header flags bit 2: creation_order: u16 LE]
/// msg_data:       [u8; msg_data_size]
/// ```
use crate::format::checksum::checksum_metadata;
use crate::format::creation_order::CreationOrder;
use crate::format::{FormatContext, FormatError, FormatResult, ObjectFormat};

/// The 4-byte object header v2 signature.
pub const OHDR_SIGNATURE: [u8; 4] = *b"OHDR";

/// The 4-byte signature of a version-2 object header continuation chunk.
pub const OCHK_SIGNATURE: [u8; 4] = *b"OCHK";

/// `H5O_NULL_ID` — the message that covers space a chunk holds but does not
/// use.
const MSG_NIL: u16 = 0x00;

/// `H5O_CONT_ID` — the message naming a continuation chunk.
const MSG_CONTINUATION: u16 = 0x10;

/// `H5O_MIN_SIZE` (H5Opkg.h:30): libhdf5 creates no chunk with a smaller
/// message area, and when no message can make way for a continuation message
/// it empties the last chunk to hold one (`H5O__alloc_chunk`). A lone chunk 0
/// smaller than that message is overwritten past its end; a continuation
/// chunk holds more than the message naming it, so it needs no floor.
const MIN_CHUNK_AREA: usize = 22;

/// Object header version 2.
pub const OHDR_VERSION: u8 = 2;

/// Largest payload one object header message can carry.
///
/// The message envelope encodes the payload length in a `u16`, so this is a
/// hard on-disk ceiling, not a policy: libhdf5 refuses the same sizes through
/// `H5O_MESG_MAX_SIZE` (65536) and moves anything that reaches it out of the
/// header — `H5O__attr_create` switches such an attribute to dense storage.
pub const MAX_MESSAGE_SIZE: usize = u16::MAX as usize;

// Flag bit masks
const FLAG_SIZE_MASK: u8 = 0x03;
const FLAG_ATTR_CREATION_ORDER_TRACKED: u8 = 0x04;
const FLAG_ATTR_CREATION_ORDER_INDEXED: u8 = 0x08;
const FLAG_NON_DEFAULT_ATTR_THRESHOLDS: u8 = 0x10;
const FLAG_STORE_TIMESTAMPS: u8 = 0x20;

/// A single message within an object header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectHeaderMessage {
    /// Message type ID (e.g., 0x01 = Dataspace, 0x03 = Datatype, etc.)
    pub msg_type: u16,
    /// Per-message flags (bit 0 = constant, bit 1 = shared, etc.)
    pub flags: u8,
    /// Creation index, written only when the header tracks attribute creation
    /// order (flags bit 2). Only the attribute message class has one in
    /// libhdf5 — `H5O_msg_class_t::get_crt_index` is null for every other
    /// type, leaving the field zero (`H5O_msg_append_real`).
    pub creation_index: u16,
    /// Raw message payload.
    pub data: Vec<u8>,
}

impl ObjectHeaderMessage {
    /// Whether the body is a pointer to the message (`H5O_msg_is_shared`):
    /// only a sharable class's decode follows the shared flag.
    pub(crate) fn stored_shared(&self) -> bool {
        self.flags & crate::format::messages::MSG_FLAG_SHARED != 0
            && sharable_message(self.msg_type)
    }
}

/// The four times a version-2 object header stores, in the order
/// `H5O__cache_serialize` writes them: seconds since the epoch, as `H5_now`
/// produces them.
///
/// Their presence *is* the `H5O_HDR_STORE_TIMES` flag — see
/// [`ObjectHeader::times`] — so an object created with
/// `H5Pset_obj_track_times(true)` cannot be encoded with the flag set and no
/// times behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectTimes {
    /// Access time (`oh->atime`).
    pub access: u32,
    /// Modification time (`oh->mtime`).
    pub modification: u32,
    /// Change time (`oh->ctime`).
    pub change: u32,
    /// Birth time (`oh->btime`).
    pub birth: u32,
}

impl ObjectTimes {
    /// All four set to `now` — what `H5O_create_ohdr` does for an object
    /// created with timestamps enabled.
    pub fn created_at(now: u32) -> Self {
        Self {
            access: now,
            modification: now,
            change: now,
            birth: now,
        }
    }

    /// These times after a real modification of the object.
    ///
    /// `H5O_touch_oh` moves access and change time to `now` for a version-2
    /// header and leaves modification and birth time as they were — the
    /// modification time is what its own `XXX` comment says is not updated
    /// yet. Following it means a rewrite reports the same times libhdf5 would.
    pub fn touched(self, now: u32) -> Self {
        Self {
            access: now,
            change: now,
            ..self
        }
    }
}

/// The attribute storage phase change `H5Pset_attr_phase_change` sets: an
/// object goes dense when an attribute arrives at `max_compact` attributes,
/// and back to compact when a removal leaves fewer than `min_dense`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttrPhaseChange {
    /// `oh->max_compact`.
    pub max_compact: u16,
    /// `oh->min_dense`.
    pub min_dense: u16,
}

impl AttrPhaseChange {
    /// `H5O_CRT_ATTR_MAX_COMPACT_DEF` and `H5O_CRT_ATTR_MIN_DENSE_DEF`, what
    /// a header without bit 4 uses.
    pub const DEFAULT: Self = Self {
        max_compact: 8,
        min_dense: 6,
    };
}

/// Which message a version-1 header keeps its one time in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MtimeForm {
    /// `H5O_MTIME` (0x0E), the date string written before 1.6.
    Old,
    /// `H5O_MTIME_NEW` (0x12).
    New,
}

/// The times an object keeps, in the form a (re)write has to put them back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeaderTimes {
    Untracked,
    /// Tracked with no version-1 message: a version-2 header keeps them in its
    /// prefix, and a version-1 header gets an `H5O_MTIME_NEW` message only
    /// from a forced `H5O_touch_oh`.
    Tracked(ObjectTimes),
    /// A version-1 header's own time message, which `H5O_touch_oh` updates in
    /// the form it has whatever `force` says (H5Oint.c:1320-1345).
    Message(MtimeForm, ObjectTimes),
}

/// How an object header's messages divide between chunk 0 and one
/// continuation chunk, produced by [`ObjectHeader::plan_chunks`] and consumed
/// by [`ObjectHeader::encode_chunked`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkPlan {
    /// Messages before this index go in chunk 0, the rest in the continuation
    /// chunk.
    split: usize,
    /// Bytes chunk 0 occupies, prefix and checksum included.
    pub chunk0_size: usize,
    /// Bytes the continuation chunk occupies, signature and checksum
    /// included; zero when every message fits chunk 0.
    pub continuation_size: usize,
    /// The flags byte chunk 0 is encoded under: the header's own with the
    /// chunk-0 size field width that fits the area — the narrowest that
    /// expresses it, or, in a plan into an existing block
    /// ([`ObjectHeader::plan_chunks_in`]), the one that makes chunk 0 the
    /// block's length.
    flags: u8,
}

/// Object Header v2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectHeader {
    /// Header flags byte: the attribute creation-order policy.
    ///
    /// Three groups of bits are *not* held here, because each describes the
    /// image rather than the header. Bit 5 (`H5O_HDR_STORE_TIMES`) is derived
    /// from [`times`](Self::times) at encode and stripped at decode, so the
    /// flag and the four values it announces cannot disagree; bit 4
    /// (`H5O_HDR_ATTR_STORE_PHASE_CHANGE`) is the same for
    /// [`attr_phase_change`](Self::attr_phase_change). Bits 0-1, the
    /// chunk-0 size field width, are chosen at encode for the size chunk 0
    /// turns out to have — the narrowest field that expresses it, as
    /// `H5O_apply_ohdr` picks it (H5Oint.c:459-464) — and stripped at decode
    /// for the same reason. Setting either by hand here does nothing.
    pub flags: u8,
    /// The stored times, when this object tracks them.
    pub times: Option<ObjectTimes>,
    /// The attribute phase change the prefix stores; `None` is
    /// [`AttrPhaseChange::DEFAULT`].
    pub attr_phase_change: Option<AttrPhaseChange>,
    /// The ordered list of header messages.
    pub messages: Vec<ObjectHeaderMessage>,
}

/// Whether libhdf5 has a class for message `id` (`H5O_msg_class_g`); any
/// other id loads as an unknown message whose body is kept as it is.
fn known_message(id: u16) -> bool {
    id < 0x19 && id != 0x09
}

/// The classes `H5O_SHARE_IS_SHARABLE` marks.
pub(crate) fn sharable_message(id: u16) -> bool {
    use crate::format::messages::*;
    [
        MSG_DATASPACE,
        MSG_DATATYPE,
        MSG_FILL_VALUE_OLD,
        MSG_FILL_VALUE,
        MSG_FILTER_PIPELINE,
        MSG_ATTRIBUTE,
    ]
    .contains(&id)
}

/// The checks `H5O__chunk_deserialize` makes on a message of a version
/// `format` header whatever the file is open for; a message that fails one
/// fails its header's load. `body` is what the chunk holds of it.
pub(crate) fn check_loaded_message(
    format: ObjectFormat,
    id: u16,
    flags: u8,
    body: &[u8],
) -> FormatResult<()> {
    use crate::format::messages::*;
    let refuse = |why: &str| {
        Err(FormatError::InvalidData(format!(
            "message {id:#x} with flags {flags:#04x}: {why}"
        )))
    };
    check_message_flags(id, flags)?;
    if !known_message(id) {
        if flags & MSG_FLAG_FAIL_IF_UNKNOWN_ALWAYS != 0 {
            return refuse("unknown message with 'fail if unknown' flag found");
        }
    } else if flags & MSG_FLAG_SHAREABLE != 0 && !sharable_message(id) {
        return refuse("message of unshareable class flagged as shareable");
    }
    if id == MSG_OBJ_REF_COUNT {
        if format == ObjectFormat::Legacy {
            return refuse("object header version does not support reference count message");
        }
        if !matches!(body, [0, _, _, _, _, ..]) {
            return refuse("can't decode refcount");
        }
    }
    Ok(())
}

/// The flag combinations `H5O__chunk_deserialize` refuses on any message,
/// a null it merges into the one before included.
fn check_message_flags(id: u16, flags: u8) -> FormatResult<()> {
    use crate::format::messages::*;
    if flags & MSG_FLAG_SHARED != 0 && flags & MSG_FLAG_DONTSHARE != 0
        || flags & MSG_FLAG_WAS_UNKNOWN != 0
            && (flags & MSG_FLAG_FAIL_IF_UNKNOWN_AND_OPEN_FOR_WRITE != 0
                || flags & MSG_FLAG_MARK_IF_UNKNOWN == 0)
    {
        return Err(FormatError::InvalidData(format!(
            "message {id:#x} with flags {flags:#04x}: bad flag combination for message"
        )));
    }
    Ok(())
}

/// The messages of one header chunk's message area, null ones included,
/// walked with the checks `H5O__chunk_deserialize` makes. With the file open
/// for writing, a null message right after another is merged into it, an
/// unknown message flagged fail-if-unknown-and-open-for-write fails the load,
/// and one flagged mark-if-unknown is marked as loaded by a library that did
/// not know it.
pub(crate) fn decode_chunk_messages(
    format: ObjectFormat,
    track_creation_order: bool,
    area: &[u8],
    write_intent: bool,
) -> FormatResult<Vec<ObjectHeaderMessage>> {
    Ok(walk_chunk(format, track_creation_order, area, write_intent)?.0)
}

/// [`decode_chunk_messages`], and, when loading for writing changed a
/// message, the message area as `H5O__chunk_serialize` writes it back:
/// `H5O_msg_flush` re-encodes the envelope of each changed message, and a
/// gap is zeroed.
fn walk_chunk(
    format: ObjectFormat,
    track_creation_order: bool,
    area: &[u8],
    write_intent: bool,
) -> FormatResult<(Vec<ObjectHeaderMessage>, Option<Vec<u8>>)> {
    use crate::format::messages::*;
    let refuse = |why: &str| Err(FormatError::InvalidData(why.into()));
    let mut rewritten: Option<Vec<u8>> = None;
    let mut reencode = |at: usize, size: usize, flags: u8| {
        let image = rewritten.get_or_insert_with(|| area.to_vec());
        let (size_at, flags_at) = match format {
            ObjectFormat::Legacy => (2, 4),
            ObjectFormat::Modern => (1, 3),
        };
        image[at + size_at..at + size_at + 2].copy_from_slice(&(size as u16).to_le_bytes());
        image[at + flags_at] = flags;
        if format == ObjectFormat::Legacy {
            image[at + 5..at + 8].fill(0);
        }
    };
    let envelope = match format {
        ObjectFormat::Legacy => V1_MSG_HEADER_SIZE,
        ObjectFormat::Modern if track_creation_order => 6,
        ObjectFormat::Modern => 4,
    };
    let mut messages: Vec<ObjectHeaderMessage> = Vec::new();
    let mut nulls = 0;
    let mut pos = 0;
    let mut last_at = 0;
    let mut gap_at = None;
    while pos < area.len() {
        let Some(head) = area.get(pos..pos + envelope) else {
            return refuse("ran off end of input buffer while decoding");
        };
        let (msg_type, size, flags, creation_index) = match format {
            ObjectFormat::Legacy => (
                u16::from_le_bytes([head[0], head[1]]),
                usize::from(u16::from_le_bytes([head[2], head[3]])),
                head[4],
                0,
            ),
            ObjectFormat::Modern => (
                u16::from(head[0]),
                usize::from(u16::from_le_bytes([head[1], head[2]])),
                head[3],
                if track_creation_order {
                    u16::from_le_bytes([head[4], head[5]])
                } else {
                    0
                },
            ),
        };
        if format == ObjectFormat::Legacy && size != align_old(size) {
            return refuse("message not aligned");
        }
        let at = pos + envelope;
        let Some(body) = area.get(at..at + size) else {
            return refuse("message size exceeds buffer end");
        };
        if msg_type == MSG_NIL {
            nulls += 1;
        }
        match messages.last_mut() {
            Some(last) if write_intent && msg_type == MSG_NIL && last.msg_type == MSG_NIL => {
                check_message_flags(msg_type, flags)?;
                last.data.extend_from_slice(&area[pos..at + size]);
                reencode(last_at, last.data.len(), last.flags);
            }
            _ => {
                check_loaded_message(format, msg_type, flags, body)?;
                let mut flags = flags;
                if write_intent && !known_message(msg_type) {
                    if flags & MSG_FLAG_FAIL_IF_UNKNOWN_AND_OPEN_FOR_WRITE != 0 {
                        return Err(FormatError::InvalidData(format!(
                            "message {msg_type:#x} with flags {flags:#04x}: unknown message \
                             with 'fail if unknown' flag found"
                        )));
                    }
                    if flags & MSG_FLAG_MARK_IF_UNKNOWN != 0 && flags & MSG_FLAG_WAS_UNKNOWN == 0 {
                        flags |= MSG_FLAG_WAS_UNKNOWN;
                        reencode(pos, size, flags);
                    }
                }
                last_at = pos;
                messages.push(ObjectHeaderMessage {
                    msg_type,
                    flags,
                    creation_index,
                    data: body.to_vec(),
                });
            }
        }
        pos = at + size;
        let gap = area.len() - pos;
        if gap > 0 && gap < envelope {
            if format == ObjectFormat::Legacy {
                return refuse("gap found in early version of file format");
            }
            if nulls != 0 {
                return refuse("gap in chunk with no null messages");
            }
            gap_at = Some(pos);
            pos = area.len();
        }
    }
    if let (Some(image), Some(at)) = (rewritten.as_mut(), gap_at) {
        image[at..].fill(0);
    }
    Ok((messages, rewritten))
}

/// Where the header whose chunks are `chunks`, chunk 0 first, has the body of
/// its message of type `msg_type`: the chunk, and the bytes in it. `None`
/// unless it has exactly one.
pub(crate) fn find_message(
    chunks: &[Vec<u8>],
    msg_type: u16,
) -> Option<(usize, std::ops::Range<usize>)> {
    let first = chunks.first()?;
    let v2 = first.starts_with(&OHDR_SIGNATURE);
    let flags = if v2 { *first.get(5)? } else { 0 };
    let envelope = match v2 {
        false => V1_MSG_HEADER_SIZE,
        true if flags & FLAG_ATTR_CREATION_ORDER_TRACKED != 0 => 6,
        true => 4,
    };
    let mut found = None;
    for (i, chunk) in chunks.iter().enumerate() {
        let (mut pos, end) = match (v2, i) {
            (false, 0) => (V1_PREFIX_SIZE, chunk.len()),
            (false, _) => (0, chunk.len()),
            (true, 0) => {
                let times = if flags & FLAG_STORE_TIMESTAMPS != 0 {
                    16
                } else {
                    0
                };
                let phase = usize::from(flags & FLAG_NON_DEFAULT_ATTR_THRESHOLDS != 0) * 4;
                let prefix = 6 + times + phase + ObjectHeader::size_field_width(flags);
                (prefix, chunk.len().checked_sub(4)?)
            }
            (true, _) => (4, chunk.len().checked_sub(4)?),
        };
        while pos + envelope <= end {
            let head = &chunk[pos..pos + envelope];
            let (id, size) = match v2 {
                false => (
                    u16::from_le_bytes([head[0], head[1]]),
                    u16::from_le_bytes([head[2], head[3]]),
                ),
                true => (u16::from(head[0]), u16::from_le_bytes([head[1], head[2]])),
            };
            let body = pos + envelope..pos + envelope + usize::from(size);
            if body.end > end {
                return None;
            }
            pos = body.end;
            if id == msg_type && found.replace((i, body)).is_some() {
                return None;
            }
        }
    }
    found
}

/// The write that lowers a stored header's current dimensions to `dims`
/// where they exceed it: the chunk, the offset in it, and the bytes, which
/// for version 2 run through the chunk's checksum. `None` when no dimension
/// exceeds `dims` or the dataspace is shared. `chunks` are as in
/// [`chunks_dirtied_by_load`].
pub(crate) fn shrunk_dataspace(
    chunks: &[Vec<u8>],
    ctx: &FormatContext,
    dims: &[u64],
) -> FormatResult<Option<(usize, usize, Vec<u8>)>> {
    use crate::format::messages::dataspace::DataspaceMessage;
    let Some(chunk0) = chunks.first() else {
        return Ok(None);
    };
    let (header, _) = ObjectHeader::load(chunk0, true)?;
    let (format, area0, tail, envelope) = if chunk0.starts_with(&OHDR_SIGNATURE) {
        let tracked = chunk0[5] & FLAG_ATTR_CREATION_ORDER_TRACKED != 0;
        let envelope = if tracked { 6 } else { 4 };
        let area0 = header.prefix_size_under(chunk0[5]);
        (ObjectFormat::Modern, area0, 4, envelope)
    } else {
        (ObjectFormat::Legacy, V1_PREFIX_SIZE, 0, V1_MSG_HEADER_SIZE)
    };
    for (i, chunk) in chunks.iter().enumerate() {
        let mut at = match (i, format) {
            (0, _) => area0,
            (_, ObjectFormat::Modern) => OCHK_SIGNATURE.len(),
            (_, ObjectFormat::Legacy) => 0,
        };
        let end = chunk.len().saturating_sub(tail);
        while at + envelope <= end {
            let (msg_type, size, flags) = match format {
                ObjectFormat::Legacy => (
                    u16::from_le_bytes([chunk[at], chunk[at + 1]]),
                    u16::from_le_bytes([chunk[at + 2], chunk[at + 3]]),
                    chunk[at + 4],
                ),
                ObjectFormat::Modern => (
                    u16::from(chunk[at]),
                    u16::from_le_bytes([chunk[at + 1], chunk[at + 2]]),
                    chunk[at + 3],
                ),
            };
            at += envelope;
            let Some(body) = chunk[..end].get(at..at + usize::from(size)) else {
                return Err(FormatError::InvalidData(
                    "message size exceeds buffer end".into(),
                ));
            };
            if msg_type != crate::format::messages::MSG_DATASPACE {
                at += body.len();
                continue;
            }
            if flags & crate::format::messages::MSG_FLAG_SHARED != 0 {
                return Ok(None);
            }
            let (space, _) = DataspaceMessage::decode(body, ctx)?;
            let prefix = if body[0] == 1 { 8 } else { 4 };
            let width = usize::from(ctx.sizeof_size);
            let mut image = chunk.clone();
            let mut first = None;
            for (d, (&old, &new)) in space.dims.iter().zip(dims).enumerate() {
                if new < old {
                    let from = at + prefix + d * width;
                    image[from..from + width].copy_from_slice(&new.to_le_bytes()[..width]);
                    first.get_or_insert(from);
                }
            }
            let Some(first) = first else {
                return Ok(None);
            };
            let last = match format {
                ObjectFormat::Modern => {
                    let sum = checksum_metadata(&image[..end]);
                    image[end..].copy_from_slice(&sum.to_le_bytes());
                    image.len()
                }
                ObjectFormat::Legacy => at + prefix + dims.len() * width,
            };
            return Ok(Some((i, first, image[first..last].to_vec())));
        }
    }
    Ok(None)
}

/// The chunks of a header that loading it with the file open for writing
/// changes, each with the image libhdf5 writes back over it when the file
/// closes (H5Ocache.c:1541-1549 at eeba6ab8). `chunks` are the header's
/// chunk images as stored, chunk 0 first; each changed one is answered by
/// its position there.
///
/// Version 1 re-encodes chunk 0's prefix with the header's message count
/// after the merges (H5Ocache.c:444-466); version 2 reseals each changed
/// chunk's checksum.
pub(crate) fn chunks_dirtied_by_load(chunks: &[Vec<u8>]) -> FormatResult<Vec<(usize, Vec<u8>)>> {
    let Some(chunk0) = chunks.first() else {
        return Ok(Vec::new());
    };
    let (header, _) = ObjectHeader::load(chunk0, true)?;
    let (format, track_creation_order, area0, tail) = if chunk0.starts_with(&OHDR_SIGNATURE) {
        (
            ObjectFormat::Modern,
            chunk0[5] & FLAG_ATTR_CREATION_ORDER_TRACKED != 0,
            header.prefix_size_under(chunk0[5]),
            4,
        )
    } else {
        (ObjectFormat::Legacy, false, V1_PREFIX_SIZE, 0)
    };
    let mut nmesgs = 0;
    let mut dirtied = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        let start = match (i, format) {
            (0, _) => area0,
            (_, ObjectFormat::Modern) => OCHK_SIGNATURE.len(),
            (_, ObjectFormat::Legacy) => 0,
        };
        let Some(area) = chunk.get(start..chunk.len().saturating_sub(tail)) else {
            return Err(FormatError::InvalidData(
                "object header chunk shorter than its envelope".into(),
            ));
        };
        let (messages, rewritten) = walk_chunk(format, track_creation_order, area, true)?;
        nmesgs += messages.len();
        if let Some(area) = rewritten {
            let mut image = chunk.clone();
            image[start..start + area.len()].copy_from_slice(&area);
            dirtied.push((i, image));
        }
    }
    for (i, image) in &mut dirtied {
        match format {
            ObjectFormat::Legacy if *i == 0 => {
                let Ok(nmesgs) = u16::try_from(nmesgs) else {
                    return Err(FormatError::InvalidData(
                        "object header holds more messages than a version-1 prefix counts".into(),
                    ));
                };
                image[1] = 0;
                image[2..4].copy_from_slice(&nmesgs.to_le_bytes());
                image[12..16].fill(0);
            }
            ObjectFormat::Legacy => {}
            ObjectFormat::Modern => {
                let end = image.len() - 4;
                let sum = checksum_metadata(&image[..end]);
                image[end..].copy_from_slice(&sum.to_le_bytes());
            }
        }
    }
    Ok(dirtied)
}

impl ObjectHeader {
    /// Create a new, empty object header with default flags: no timestamps,
    /// no attribute creation order, no non-default thresholds.
    pub fn new() -> Self {
        Self {
            flags: 0,
            times: None,
            attr_phase_change: None,
            messages: Vec::new(),
        }
    }

    /// The messages libhdf5 reads: every link, attribute, NIL and
    /// continuation message, and of every other type only the first, which is
    /// where `H5O_msg_read_oh` stops. A later copy is never decoded, but for
    /// the reference count, whose last copy loading keeps
    /// ([`link_count`](crate::io::object_header_io::link_count)).
    pub(crate) fn read_messages(&self) -> impl Iterator<Item = &ObjectHeaderMessage> {
        self.read_positions().map(|i| &self.messages[i])
    }

    /// The positions in `messages` of [`read_messages`](Self::read_messages).
    pub(crate) fn read_positions(&self) -> impl Iterator<Item = usize> + '_ {
        use crate::format::messages::{
            MSG_ATTRIBUTE, MSG_LINK, MSG_NULL, MSG_OBJ_HEADER_CONTINUATION,
        };
        let mut seen = std::collections::HashSet::new();
        self.messages.iter().enumerate().filter_map(move |(i, m)| {
            (matches!(
                m.msg_type,
                MSG_NULL | MSG_LINK | MSG_ATTRIBUTE | MSG_OBJ_HEADER_CONTINUATION
            ) || seen.insert(m.msg_type))
            .then_some(i)
        })
    }

    /// The four times `H5Oget_info` reports for this header, stored in
    /// `format`; `None` when it stores none and that reports zeros.
    ///
    /// Version 2 reports its prefix. Version 1 has no prefix and reports the
    /// first `H5O_MTIME` anywhere in the header, else the first
    /// `H5O_MTIME_NEW`, as the change time and zero for the other three
    /// (H5Oint.c:2152-2179). libhdf5 2.0 also lets each time message a
    /// version-2 header holds override the prefix change time as the header
    /// loads (`H5O__chunk_deserialize`); 1.14 does not, and neither does this.
    pub fn recorded_times(&self, format: ObjectFormat) -> FormatResult<Option<ObjectTimes>> {
        use crate::format::messages::mod_time::{ModificationTime, OldModificationTime};
        use crate::format::messages::{MSG_MOD_TIME, MSG_MOD_TIME_OLD};
        if format == ObjectFormat::Modern {
            return Ok(self.times);
        }
        let first = |ty| self.messages.iter().find(|m| m.msg_type == ty);
        let change = match (first(MSG_MOD_TIME_OLD), first(MSG_MOD_TIME)) {
            (Some(m), _) => OldModificationTime::decode(&m.data)?.0,
            (None, Some(m)) => ModificationTime::decode(&m.data)?.0,
            (None, None) => return Ok(None),
        };
        Ok(Some(ObjectTimes {
            access: 0,
            modification: 0,
            change,
            birth: 0,
        }))
    }

    /// How this header, stored in `format`, tracks its times, which is what
    /// `H5O_touch_oh` updates: a version-2 header's prefix, which
    /// `H5O_HDR_STORE_TIMES` announces whatever messages the header holds, or
    /// a version-1 header's first time message of either form.
    pub(crate) fn header_times(&self, format: ObjectFormat) -> FormatResult<HeaderTimes> {
        use crate::format::messages::mod_time::{ModificationTime, OldModificationTime};
        use crate::format::messages::{MSG_MOD_TIME, MSG_MOD_TIME_OLD};
        if format == ObjectFormat::Modern {
            return Ok(self
                .times
                .map_or(HeaderTimes::Untracked, HeaderTimes::Tracked));
        }
        let Some(m) = self
            .messages
            .iter()
            .find(|m| matches!(m.msg_type, MSG_MOD_TIME | MSG_MOD_TIME_OLD))
        else {
            return Ok(HeaderTimes::Untracked);
        };
        let (form, secs) = if m.msg_type == MSG_MOD_TIME_OLD {
            (MtimeForm::Old, OldModificationTime::decode(&m.data)?.0)
        } else {
            (MtimeForm::New, ModificationTime::decode(&m.data)?.0)
        };
        Ok(HeaderTimes::Message(form, ObjectTimes::created_at(secs)))
    }

    /// Append a message to the object header.
    pub fn add_message(&mut self, msg_type: u16, flags: u8, data: Vec<u8>) {
        self.add_message_indexed(msg_type, flags, data, 0);
    }

    /// Append a message carrying a creation index.
    ///
    /// The index reaches the file only when the header's flags bit 2 says the
    /// creation order is tracked; libhdf5 does not encode the field otherwise
    /// (`H5O_SIZEOF_MSGHDR_OH`).
    pub fn add_message_indexed(
        &mut self,
        msg_type: u16,
        flags: u8,
        data: Vec<u8>,
        creation_index: u16,
    ) {
        self.messages.push(ObjectHeaderMessage {
            msg_type,
            flags,
            creation_index,
            data,
        });
    }

    /// Declare `order` as this object's attribute creation-order policy.
    ///
    /// `H5Pget_attr_creation_order` reads these two bits back out of the
    /// header, not out of the Attribute Info message (`H5Pocpl.c`), so they
    /// are what makes an object report its attributes as creation-ordered.
    /// Setting `TRACKED` also widens every message envelope by the two-byte
    /// creation index.
    pub fn set_attribute_creation_order(&mut self, order: CreationOrder) {
        self.flags &= !(FLAG_ATTR_CREATION_ORDER_TRACKED | FLAG_ATTR_CREATION_ORDER_INDEXED);
        if order.is_tracked() {
            self.flags |= FLAG_ATTR_CREATION_ORDER_TRACKED;
        }
        if order.is_indexed() {
            self.flags |= FLAG_ATTR_CREATION_ORDER_INDEXED;
        }
    }

    /// This object's attribute creation-order policy, as its flag bits
    /// declare it — the reverse of
    /// [`set_attribute_creation_order`](Self::set_attribute_creation_order),
    /// and what a reopen must consult so a rewrite re-declares what the file
    /// already says.
    pub fn attribute_creation_order(&self) -> CreationOrder {
        CreationOrder::from_flags(
            self.flags & FLAG_ATTR_CREATION_ORDER_TRACKED != 0,
            self.flags & FLAG_ATTR_CREATION_ORDER_INDEXED != 0,
        )
    }

    /// The flags byte as it reaches the file: everything [`flags`](Self::flags)
    /// holds, with `H5O_HDR_STORE_TIMES` taken from [`times`](Self::times)
    /// and `H5O_HDR_ATTR_STORE_PHASE_CHANGE` from
    /// [`attr_phase_change`](Self::attr_phase_change) — the one place they are
    /// joined, so a header can neither claim prefix fields it does not have
    /// nor carry ones it does not declare.
    fn encoded_flags(&self, flags: u8) -> u8 {
        let mut base = flags & !(FLAG_STORE_TIMESTAMPS | FLAG_NON_DEFAULT_ATTR_THRESHOLDS);
        if self.times.is_some() {
            base |= FLAG_STORE_TIMESTAMPS;
        }
        if self.attr_phase_change.is_some() {
            base |= FLAG_NON_DEFAULT_ATTR_THRESHOLDS;
        }
        base
    }

    /// The flags chunk 0 is encoded under when its message area is `area`
    /// bytes: this header's, with bits 0-1 naming the narrowest size field
    /// that expresses the area — `H5O_apply_ohdr`'s choice for a new header
    /// (H5Oint.c:459-464), and what `H5O__alloc_extend_chunk` widens to as
    /// chunk 0 grows (H5Oalloc.c:538-557).
    fn flags_for_area(&self, area: usize) -> u8 {
        let bits = match area as u64 {
            0..=0xFF => 0,
            0x100..=0xFFFF => 1,
            0x1_0000..=0xFFFF_FFFF => 2,
            _ => 3,
        };
        (self.flags & !FLAG_SIZE_MASK) | bits
    }

    /// Whether attribute creation order tracking is enabled (flags bit 2).
    pub fn has_creation_order(&self) -> bool {
        self.flags & FLAG_ATTR_CREATION_ORDER_TRACKED != 0
    }

    /// Bytes a message envelope takes: type, size and flags, plus the creation
    /// index when this header tracks one (`H5O_SIZEOF_MSGHDR_OH`).
    pub fn message_envelope_size(&self) -> usize {
        if self.has_creation_order() {
            1 + 2 + 1 + 2 // type + size + flags + creation_order
        } else {
            1 + 2 + 1 // type + size + flags
        }
    }

    /// Bytes `messages` occupy in a chunk, envelopes included.
    fn messages_size(&self, messages: &[ObjectHeaderMessage]) -> usize {
        messages
            .iter()
            .map(|m| self.message_envelope_size() + m.data.len())
            .sum()
    }

    /// Compute the byte size of the messages region (chunk0 data).
    fn messages_data_size(&self) -> usize {
        self.messages_size(&self.messages)
    }

    /// Bytes chunk 0 spends before its message area when encoded under
    /// `flags`: signature, version, flags, the optional prefix fields, and
    /// the chunk-0 size field.
    fn prefix_size_under(&self, flags: u8) -> usize {
        let mut size = 4 + 1 + 1; // OHDR + version + flags
        if self.times.is_some() {
            size += 16; // 4 x u32
        }
        if self.attr_phase_change.is_some() {
            size += 4; // max_compact(u16) + min_dense(u16)
        }
        size + Self::size_field_width(flags)
    }

    /// The chunk-0 size field width `flags` bits 0-1 name.
    fn size_field_width(flags: u8) -> usize {
        match flags & FLAG_SIZE_MASK {
            0 => 1,
            1 => 2,
            2 => 4,
            3 => 8,
            _ => unreachable!(),
        }
    }

    /// Reject a message whose type the version-2 `u8` type field, or whose
    /// payload the `u16` size field, cannot express.
    ///
    /// Writing such a message would record its length modulo 65536: the reader
    /// would then take the payload's own tail for the next message envelope and
    /// every message after it would decode as garbage. Nothing downstream can
    /// detect that — the checksum is computed over the truncated image and
    /// matches — so the check has to happen before any bytes are produced.
    fn check_v2_envelopes(messages: &[ObjectHeaderMessage]) -> FormatResult<()> {
        for msg in messages {
            if u8::try_from(msg.msg_type).is_err() {
                return Err(FormatError::InvalidData(format!(
                    "object header message type 0x{:X} does not fit a version-2 header",
                    msg.msg_type
                )));
            }
            if msg.data.len() > MAX_MESSAGE_SIZE {
                return Err(FormatError::InvalidData(format!(
                    "object header message type 0x{:02X} is {} bytes, over the \
                     {MAX_MESSAGE_SIZE}-byte limit the message size field can express",
                    msg.msg_type,
                    msg.data.len()
                )));
            }
        }
        Ok(())
    }

    /// Append `messages` in wire form, then pad to `data_size` bytes.
    ///
    /// Space left over is filled the way `H5O__chunk_serialize` leaves a
    /// partly used chunk: a NIL message covering the rest when its envelope
    /// fits, and otherwise a "gap" of zero bytes too short to hold any message
    /// header at all (`H5O_SIZEOF_MSGHDR_OH`, H5Ocache.c).
    fn write_messages(
        &self,
        buf: &mut Vec<u8>,
        messages: &[ObjectHeaderMessage],
        data_size: usize,
    ) {
        let envelope = self.message_envelope_size();
        let mut write = |msg_type: u16, flags: u8, creation_index: u16, data: &[u8]| {
            // Both checked by `check_v2_envelopes`.
            buf.push(msg_type as u8);
            buf.extend_from_slice(&(data.len() as u16).to_le_bytes());
            buf.push(flags);
            if self.has_creation_order() {
                buf.extend_from_slice(&creation_index.to_le_bytes());
            }
            buf.extend_from_slice(data);
        };
        for msg in messages {
            write(msg.msg_type, msg.flags, msg.creation_index, &msg.data);
        }
        let spare = data_size - self.messages_size(messages);
        if spare >= envelope {
            write(MSG_NIL, 0x00, 0, &vec![0u8; spare - envelope]);
        } else {
            buf.extend(std::iter::repeat_n(0u8, spare));
        }
    }

    /// Encode the object header to a byte vector, including "OHDR" signature
    /// and trailing checksum, with every message in chunk 0.
    ///
    /// Fails when any message payload exceeds [`MAX_MESSAGE_SIZE`] — see
    /// `check_v2_envelopes`.
    pub fn encode(&self) -> FormatResult<Vec<u8>> {
        let area = self.messages_data_size().max(MIN_CHUNK_AREA);
        self.encode_chunk0(&self.messages, area, self.flags_for_area(area))
    }

    /// Chunk 0 holding `messages`, with a message area of exactly `data_size`
    /// bytes, encoded under `flags` — the sole producer of a version-2
    /// chunk-0 image.
    fn encode_chunk0(
        &self,
        messages: &[ObjectHeaderMessage],
        data_size: usize,
        flags: u8,
    ) -> FormatResult<Vec<u8>> {
        Self::check_v2_envelopes(messages)?;
        debug_assert!(data_size >= self.messages_size(messages));
        let total = self.prefix_size_under(flags) + data_size + 4; // + checksum
        let mut buf = Vec::with_capacity(total);

        buf.extend_from_slice(&OHDR_SIGNATURE);
        buf.push(OHDR_VERSION);
        buf.push(self.encoded_flags(flags));

        // Optional timestamps (bit 5), in `H5O__cache_serialize` order.
        if let Some(t) = self.times {
            for field in [t.access, t.modification, t.change, t.birth] {
                buf.extend_from_slice(&field.to_le_bytes());
            }
        }

        if let Some(p) = self.attr_phase_change {
            buf.extend_from_slice(&p.max_compact.to_le_bytes());
            buf.extend_from_slice(&p.min_dense.to_le_bytes());
        }

        let csb = Self::size_field_width(flags);
        buf.extend_from_slice(&(data_size as u64).to_le_bytes()[..csb]);

        self.write_messages(&mut buf, messages, data_size);

        // Checksum over everything before the checksum
        let cksum = checksum_metadata(&buf);
        buf.extend_from_slice(&cksum.to_le_bytes());

        debug_assert_eq!(buf.len(), total);
        Ok(buf)
    }

    /// A continuation chunk holding `messages`: the `"OCHK"` signature, the
    /// messages, and the Jenkins checksum over both, exactly as
    /// `H5O__chunk_serialize` writes one. Sized to fit, so it needs no
    /// padding.
    fn encode_continuation(&self, messages: &[ObjectHeaderMessage]) -> FormatResult<Vec<u8>> {
        Self::check_v2_envelopes(messages)?;
        let data_size = self.messages_size(messages);
        let mut buf = Vec::with_capacity(OCHK_SIGNATURE.len() + data_size + 4);
        buf.extend_from_slice(&OCHK_SIGNATURE);
        self.write_messages(&mut buf, messages, data_size);
        let cksum = checksum_metadata(&buf);
        buf.extend_from_slice(&cksum.to_le_bytes());
        Ok(buf)
    }

    /// Bytes `msg` occupies in a chunk of version `format`, envelope included.
    ///
    /// Version 1 spends eight bytes on the envelope and rounds the body up to
    /// eight (`H5O_ALIGN_OLD`); version 2 spends exactly the envelope.
    fn message_size_for(&self, format: ObjectFormat, msg: &ObjectHeaderMessage) -> usize {
        match format {
            ObjectFormat::Legacy => V1_MSG_HEADER_SIZE + align_old(msg.data.len()),
            ObjectFormat::Modern => self.message_envelope_size() + msg.data.len(),
        }
    }

    /// Bytes `messages` occupy in a chunk of version `format`.
    fn messages_size_for(&self, format: ObjectFormat, messages: &[ObjectHeaderMessage]) -> usize {
        messages
            .iter()
            .map(|m| self.message_size_for(format, m))
            .sum()
    }

    /// Bytes chunk 0 spends outside its message area in version `format`
    /// under `flags`: the prefix, and the checksum version 2 appends.
    fn chunk0_overhead(&self, format: ObjectFormat, flags: u8) -> usize {
        match format {
            ObjectFormat::Legacy => V1_PREFIX_SIZE,
            ObjectFormat::Modern => self.prefix_size_under(flags) + 4,
        }
    }

    /// Bytes a continuation chunk spends outside its message area: nothing in
    /// version 1, the `OCHK` signature and a checksum in version 2.
    fn continuation_overhead(format: ObjectFormat) -> usize {
        match format {
            ObjectFormat::Legacy => 0,
            ObjectFormat::Modern => OCHK_SIGNATURE.len() + 4,
        }
    }

    /// The message naming a continuation chunk of `size` bytes at `addr`
    /// (`H5O_CONT_ID`: the block's address, then its length).
    fn continuation_message(ctx: &FormatContext, addr: u64, size: usize) -> ObjectHeaderMessage {
        let sa = ctx.sizeof_addr as usize;
        let ss = ctx.sizeof_size as usize;
        let mut body = Vec::with_capacity(sa + ss);
        body.extend_from_slice(&addr.to_le_bytes()[..sa]);
        body.extend_from_slice(&(size as u64).to_le_bytes()[..ss]);
        ObjectHeaderMessage {
            msg_type: MSG_CONTINUATION,
            flags: 0x00,
            creation_index: 0,
            data: body,
        }
    }

    /// How this header divides between chunk 0 and its continuation chunk
    /// when chunk 0's message area holds at most `capacity` bytes.
    ///
    /// The whole point of a plan is that both sizes are known before either
    /// chunk has an address: the caller allocates the continuation from
    /// [`continuation_size`](ChunkPlan::continuation_size) and hands the
    /// address back to [`encode_chunked`](Self::encode_chunked), which is the
    /// only way chunk 0 can name a block that does not exist yet.
    ///
    /// Messages fill chunk 0 in order and the rest go to the continuation, so
    /// a message never moves ahead of one that was written before it.
    pub fn plan_chunks(
        &self,
        format: ObjectFormat,
        capacity: usize,
        ctx: &FormatContext,
    ) -> FormatResult<ChunkPlan> {
        self.plan_under(format, capacity.max(min_chunk_area(format)), ctx, None)
    }

    /// [`plan_chunks`](Self::plan_chunks) with chunk 0 encoded under `flags`
    /// when given, and otherwise under the narrowest size field for the area
    /// the plan gives chunk 0.
    fn plan_under(
        &self,
        format: ObjectFormat,
        capacity: usize,
        ctx: &FormatContext,
        flags: Option<u8>,
    ) -> FormatResult<ChunkPlan> {
        let exact = self.messages_size_for(format, &self.messages);
        if exact <= capacity {
            let area = exact.max(min_chunk_area(format));
            let flags = flags.unwrap_or_else(|| self.flags_for_area(area));
            return Ok(ChunkPlan {
                split: self.messages.len(),
                chunk0_size: self.chunk0_overhead(format, flags) + area,
                continuation_size: 0,
                flags,
            });
        }
        let flags = flags.unwrap_or_else(|| self.flags_for_area(capacity));
        // Chunk 0 has to keep room for the message naming the continuation,
        // whose body is the block's address and length (`H5O_CONT_ID`).
        let continuation_message =
            self.message_size_for(format, &Self::continuation_message(ctx, 0, 0));
        if capacity < continuation_message {
            return Err(FormatError::InvalidData(format!(
                "an object header chunk-0 capacity of {capacity} bytes cannot hold the \
                 {continuation_message}-byte message naming its continuation chunk"
            )));
        }
        let mut used = continuation_message;
        let mut split = 0;
        for msg in &self.messages {
            let size = self.message_size_for(format, msg);
            if used + size > capacity {
                break;
            }
            used += size;
            split += 1;
        }
        let spilled = self.messages_size_for(format, &self.messages[split..]);
        Ok(ChunkPlan {
            split,
            chunk0_size: self.chunk0_overhead(format, flags) + capacity,
            continuation_size: Self::continuation_overhead(format) + spilled,
            flags,
        })
    }

    /// How this header divides when chunk 0 is written over a `block`-byte
    /// block — the one an existing header occupies, which a rewrite keeps so
    /// that every reference naming the header stays good.
    ///
    /// Messages that fit leave the rest of the block padded, as
    /// `H5O__chunk_serialize` leaves a chunk whose messages shrank; past it,
    /// the plan is [`plan_chunks`](Self::plan_chunks)'s over the block's
    /// message area. A version-2 chunk 0 is sized under the narrowest chunk-0
    /// size field that can express its area, the one that leaves the most of
    /// the block to messages, so a header libhdf5 sized exactly for its
    /// messages takes them back without spilling. Refused for a block the
    /// chunk cannot describe: one too short
    /// for the prefix, or, in version 1, one whose message area is not a
    /// multiple of eight — version 1 has no gap, so every byte of the area
    /// has to belong to a message.
    pub fn plan_chunks_in(
        &self,
        format: ObjectFormat,
        block: usize,
        ctx: &FormatContext,
    ) -> FormatResult<ChunkPlan> {
        let too_short = || {
            FormatError::InvalidData(format!(
                "a {block}-byte block cannot hold this object header's chunk 0 prefix"
            ))
        };
        let (area, flags) = match format {
            ObjectFormat::Legacy => {
                let area = block.checked_sub(V1_PREFIX_SIZE).ok_or_else(too_short)?;
                if area % 8 != 0 {
                    return Err(FormatError::InvalidData(format!(
                        "a version-1 object header cannot hold a {area}-byte message area: \
                         version 1 aligns every message to eight bytes"
                    )));
                }
                (area, self.flags)
            }
            ObjectFormat::Modern => {
                let mut fit = None;
                for bits in 0..=3u8 {
                    let flags = (self.flags & !FLAG_SIZE_MASK) | bits;
                    let Some(area) = block.checked_sub(self.chunk0_overhead(format, flags)) else {
                        break;
                    };
                    if area as u64 <= u64::MAX >> (64 - 8 * Self::size_field_width(flags)) {
                        fit = Some((area, flags));
                        break;
                    }
                }
                fit.ok_or_else(too_short)?
            }
        };
        let mut plan = self.plan_under(format, area, ctx, Some(flags))?;
        if plan.continuation_size == 0 {
            plan.chunk0_size = block;
        }
        Ok(plan)
    }

    /// Encode this header as `plan` divides it, in version `format`, with the
    /// continuation chunk at `continuation_addr`.
    ///
    /// Returns chunk 0 and, when the plan spills, the continuation chunk's
    /// image. `continuation_addr` is ignored for a plan that does not spill,
    /// and `nlink` reaches the file only in the version-1 prefix (see
    /// [`encode_for`](Self::encode_for)).
    pub fn encode_chunked(
        &self,
        plan: &ChunkPlan,
        format: ObjectFormat,
        ctx: &FormatContext,
        continuation_addr: u64,
        nlink: u32,
    ) -> FormatResult<(Vec<u8>, Option<Vec<u8>>)> {
        let area = plan.chunk0_size - self.chunk0_overhead(format, plan.flags);
        if plan.continuation_size == 0 {
            let chunk0 = match format {
                ObjectFormat::Legacy => self.encode_v1_chunk0(&self.messages, area, nlink, 0)?,
                ObjectFormat::Modern => self.encode_chunk0(&self.messages, area, plan.flags)?,
            };
            return Ok((chunk0, None));
        }
        let mut chunk0 = self.messages[..plan.split].to_vec();
        chunk0.push(Self::continuation_message(
            ctx,
            continuation_addr,
            plan.continuation_size,
        ));
        let spilled = &self.messages[plan.split..];
        let (chunk0, continuation) = match format {
            ObjectFormat::Legacy => (
                self.encode_v1_chunk0(&chunk0, area, nlink, spilled.len())?,
                self.encode_v1_continuation(spilled)?,
            ),
            ObjectFormat::Modern => (
                self.encode_chunk0(&chunk0, area, plan.flags)?,
                self.encode_continuation(spilled)?,
            ),
        };
        debug_assert_eq!(continuation.len(), plan.continuation_size);
        Ok((chunk0, Some(continuation)))
    }

    /// Decode an object header from a byte buffer, as a file open read-only
    /// loads it. Returns the parsed header and the number of bytes consumed
    /// from the buffer.
    pub fn decode(buf: &[u8]) -> FormatResult<(Self, usize)> {
        Self::load_v2(buf, false)
    }

    fn load_v2(buf: &[u8], write_intent: bool) -> FormatResult<(Self, usize)> {
        // Minimum: OHDR(4) + version(1) + flags(1) + chunk0_size(1) + checksum(4) = 11
        if buf.len() < 11 {
            return Err(FormatError::BufferTooShort {
                needed: 11,
                available: buf.len(),
            });
        }

        // Signature
        if buf[0..4] != OHDR_SIGNATURE {
            return Err(FormatError::InvalidSignature);
        }

        // Version
        let version = buf[4];
        if version != OHDR_VERSION {
            return Err(FormatError::InvalidVersion(version));
        }

        // Bits 4 and 5 are stripped here and carried by the fields they
        // announce, and bits 0-1 by the image's own width, so none can
        // disagree with what it describes — see [`ObjectHeader::flags`].
        let flags =
            buf[5] & !(FLAG_STORE_TIMESTAMPS | FLAG_NON_DEFAULT_ATTR_THRESHOLDS | FLAG_SIZE_MASK);
        let mut pos: usize = 6;

        // Optional timestamps (bit 5)
        let times = if buf[5] & FLAG_STORE_TIMESTAMPS != 0 {
            if buf.len() < pos + 16 {
                return Err(FormatError::BufferTooShort {
                    needed: pos + 16,
                    available: buf.len(),
                });
            }
            let read = |off: usize| {
                u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
            };
            let t = ObjectTimes {
                access: read(pos),
                modification: read(pos + 4),
                change: read(pos + 8),
                birth: read(pos + 12),
            };
            pos += 16;
            Some(t)
        } else {
            None
        };

        let attr_phase_change = if buf[5] & FLAG_NON_DEFAULT_ATTR_THRESHOLDS != 0 {
            if buf.len() < pos + 4 {
                return Err(FormatError::BufferTooShort {
                    needed: pos + 4,
                    available: buf.len(),
                });
            }
            let p = AttrPhaseChange {
                max_compact: u16::from_le_bytes([buf[pos], buf[pos + 1]]),
                min_dense: u16::from_le_bytes([buf[pos + 2], buf[pos + 3]]),
            };
            pos += 4;
            // H5O__prefix_deserialize (H5Ocache.c:1055).
            if p.max_compact < p.min_dense {
                return Err(FormatError::InvalidData(format!(
                    "bad object header attribute phase change values: max_compact {} \
                     is below min_dense {}",
                    p.max_compact, p.min_dense
                )));
            }
            Some(p)
        } else {
            None
        };

        // Chunk0 data size
        let chunk0_size_bytes = Self::size_field_width(buf[5]);

        if buf.len() < pos + chunk0_size_bytes {
            return Err(FormatError::BufferTooShort {
                needed: pos + chunk0_size_bytes,
                available: buf.len(),
            });
        }

        let chunk0_data_size = crate::format::bytes::to_usize(crate::format::bytes::read_le_uint(
            &buf[pos..],
            chunk0_size_bytes,
        ))?;
        pos += chunk0_size_bytes;

        // We need chunk0_data_size bytes of messages + 4 bytes of checksum.
        // chunk0_data_size is a file field up to 8 bytes wide; guard the
        // addition so a crafted absurd value yields a clean error instead of
        // an overflow panic (debug) or wrap (release).
        let total_consumed = pos
            .checked_add(chunk0_data_size)
            .and_then(|x| x.checked_add(4))
            .ok_or_else(|| {
                FormatError::InvalidData("object header chunk-0 size overflows usize".into())
            })?;
        if buf.len() < total_consumed {
            return Err(FormatError::BufferTooShort {
                needed: total_consumed,
                available: buf.len(),
            });
        }

        // Verify checksum: covers everything from start up to (but not
        // including) the 4-byte checksum.
        let data_end = total_consumed - 4;
        let stored_cksum = u32::from_le_bytes([
            buf[data_end],
            buf[data_end + 1],
            buf[data_end + 2],
            buf[data_end + 3],
        ]);
        let computed_cksum = checksum_metadata(&buf[..data_end]);
        if stored_cksum != computed_cksum {
            return Err(FormatError::ChecksumMismatch {
                expected: stored_cksum,
                computed: computed_cksum,
            });
        }

        let messages = decode_chunk_messages(
            ObjectFormat::Modern,
            flags & FLAG_ATTR_CREATION_ORDER_TRACKED != 0,
            &buf[pos..data_end],
            write_intent,
        )?;

        Ok((
            ObjectHeader {
                flags,
                times,
                attr_phase_change,
                messages,
            },
            total_consumed,
        ))
    }
}

impl Default for ObjectHeader {
    fn default() -> Self {
        Self::new()
    }
}

// =========================================================================
// Object Header v1 — for reading and writing legacy HDF5 files
// =========================================================================

/// `H5O_ALIGN_OLD` (H5Opkg.h:57): version 1 rounds every message body, and the
/// header prefix, up to a multiple of 8.
fn align_old(n: usize) -> usize {
    (n + 7) & !7
}

/// [`MIN_CHUNK_AREA`] as `H5O_ALIGN_OH` rounds it for a chunk of `format`.
fn min_chunk_area(format: ObjectFormat) -> usize {
    match format {
        ObjectFormat::Legacy => align_old(MIN_CHUNK_AREA),
        ObjectFormat::Modern => MIN_CHUNK_AREA,
    }
}

/// `H5O_SIZEOF_HDR` for version 1 (H5Opkg.h:85): `H5O_ALIGN_OLD(1 + 1 + 2 + 4
/// + 4)` — the four trailing bytes are the alignment pad, not a field.
const V1_PREFIX_SIZE: usize = 16;

/// `H5O_SIZEOF_MSGHDR_VERS` for version 1 (H5Opkg.h:112):
/// `H5O_ALIGN_OLD(2 + 2 + 1 + 3)`.
const V1_MSG_HEADER_SIZE: usize = 8;

impl ObjectHeader {
    /// Why this header cannot be written in version 1, when it cannot.
    ///
    /// A header carrying attribute-creation-order flags is refused: those bits
    /// live in the version-2 flags byte, which version 1 does not have, so
    /// encoding such a header would silently drop the policy the caller set.
    ///
    /// A header carrying [`times`](Self::times) is refused for the same
    /// reason. The four times and the `H5O_HDR_STORE_TIMES` bit that
    /// announces them are version-2 prefix fields; a version-1 header records
    /// at most a modification time, in an `H5O_MTIME_NEW` message among the
    /// messages. Refusing keeps the version gate at the one encoder that
    /// knows which prefix it is writing, instead of letting a v2-shaped header
    /// reach it and come back out with its times gone.
    fn check_v1_encodable(&self) -> FormatResult<()> {
        if self.flags & (FLAG_ATTR_CREATION_ORDER_TRACKED | FLAG_ATTR_CREATION_ORDER_INDEXED) != 0 {
            return Err(FormatError::InvalidData(
                "a version-1 object header cannot record attribute creation order: \
                 the tracking flags exist only in the version-2 header prefix"
                    .into(),
            ));
        }
        if self.times.is_some() {
            return Err(FormatError::InvalidData(
                "a version-1 object header cannot store access/modification/change/birth \
                 times: they are version-2 prefix fields, and version 1 carries only a \
                 modification time, as an H5O_MTIME_NEW message"
                    .into(),
            ));
        }
        if self.attr_phase_change.is_some() {
            return Err(FormatError::InvalidData(
                "a version-1 object header cannot store attribute phase change values: \
                 they are a version-2 prefix field"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Reject a message whose body, once aligned to eight, the version-1 size
    /// field cannot express — the version-1 counterpart of
    /// `check_v2_envelopes`, which the *padded* length is what matters to.
    fn check_v1_message_sizes(messages: &[ObjectHeaderMessage]) -> FormatResult<()> {
        for msg in messages {
            let padded = align_old(msg.data.len());
            if padded > MAX_MESSAGE_SIZE {
                return Err(FormatError::InvalidData(format!(
                    "object header message type 0x{:02X} is {} bytes, {padded} once \
                     aligned to 8, over the {MAX_MESSAGE_SIZE}-byte limit the message \
                     size field can express",
                    msg.msg_type,
                    msg.data.len()
                )));
            }
        }
        Ok(())
    }

    /// Append `messages` in version-1 wire form: a two-byte type, the
    /// *padded* body length in the size field (`H5O_msg_flush` writes
    /// `mesg->raw_size`, which `H5O__alloc` already aligned), the flags,
    /// three reserved bytes where version 2 puts the creation index, and the
    /// body padded out to eight bytes.
    fn write_messages_v1(buf: &mut Vec<u8>, messages: &[ObjectHeaderMessage]) {
        for msg in messages {
            let padded = align_old(msg.data.len());
            buf.extend_from_slice(&msg.msg_type.to_le_bytes());
            buf.extend_from_slice(&(padded as u16).to_le_bytes());
            buf.push(msg.flags);
            buf.extend_from_slice(&[0u8; 3]); // reserved
            buf.extend_from_slice(&msg.data);
            buf.resize(buf.len() + (padded - msg.data.len()), 0);
        }
    }

    /// Chunk 0 of a version-1 header holding `messages` in a message area of
    /// exactly `data_size` bytes, with `spilled` more messages in its
    /// continuation chunk — the sole producer of a version-1 chunk-0 image.
    ///
    /// Space left in the area is one NIL message, the only padding version 1
    /// has: with no signature and no checksum, the prefix is the version, the
    /// reference count, and the two counts libhdf5 checks the chunks against —
    /// the area's size, and the number of messages in the *whole* header
    /// (`H5O_protect` compares it with what every chunk yielded, H5Oint.c:1094),
    /// the NIL padding and the continuation message included.
    fn encode_v1_chunk0(
        &self,
        messages: &[ObjectHeaderMessage],
        data_size: usize,
        nlink: u32,
        spilled: usize,
    ) -> FormatResult<Vec<u8>> {
        self.check_v1_encodable()?;
        Self::check_v1_message_sizes(messages)?;
        let used = self.messages_size_for(ObjectFormat::Legacy, messages);
        debug_assert!(data_size >= used);
        let spare = data_size - used;
        // Every version-1 size is a multiple of eight, so spare space is
        // either nothing or room for a NIL message's envelope.
        debug_assert_eq!(spare % 8, 0);
        let padded = spare >= V1_MSG_HEADER_SIZE;
        let Ok(chunk0_size) = u32::try_from(data_size) else {
            return Err(FormatError::InvalidData(format!(
                "version-1 object header chunk 0 is {data_size} bytes, over the 4-byte \
                 size field's range"
            )));
        };
        let total_messages = messages.len() + usize::from(padded) + spilled;
        let Ok(nmesgs) = u16::try_from(total_messages) else {
            return Err(FormatError::InvalidData(format!(
                "version-1 object header holds {total_messages} messages, over the 2-byte \
                 count field's range"
            )));
        };

        let total = V1_PREFIX_SIZE + data_size;
        let mut buf = Vec::with_capacity(total);
        buf.push(1); // version
        buf.push(0); // reserved
        buf.extend_from_slice(&nmesgs.to_le_bytes());
        buf.extend_from_slice(&nlink.to_le_bytes());
        buf.extend_from_slice(&chunk0_size.to_le_bytes());
        buf.extend_from_slice(&[0u8; 4]); // pad to H5O_ALIGN_OLD(12)

        Self::write_messages_v1(&mut buf, messages);
        if padded {
            buf.extend_from_slice(&MSG_NIL.to_le_bytes());
            buf.extend_from_slice(&((spare - V1_MSG_HEADER_SIZE) as u16).to_le_bytes());
            buf.push(0);
            buf.extend_from_slice(&[0u8; 3]);
            buf.resize(total, 0);
        }

        debug_assert_eq!(buf.len(), total);
        Ok(buf)
    }

    /// A version-1 continuation chunk holding `messages`: bare messages, with
    /// no signature and no checksum, which is all `H5O__chunk_deserialize`
    /// expects of one. Sized to fit, so it needs no padding.
    fn encode_v1_continuation(&self, messages: &[ObjectHeaderMessage]) -> FormatResult<Vec<u8>> {
        Self::check_v1_message_sizes(messages)?;
        let mut buf = Vec::with_capacity(self.messages_size_for(ObjectFormat::Legacy, messages));
        Self::write_messages_v1(&mut buf, messages);
        Ok(buf)
    }

    /// Encode this header in the version-1 format, with `nlink` as the object
    /// reference count and every message in chunk 0.
    ///
    /// The differences from [`encode`](Self::encode) are all
    /// `H5O_ALIGN_OLD`'s doing: no signature and no checksum, a two-byte
    /// message type, three reserved bytes where version 2 puts the optional
    /// creation index, and every message body padded out to eight bytes with
    /// the *padded* length in the size field. Refuses the two version-2
    /// prefix fields — see `check_v1_encodable`.
    pub fn encode_v1(&self, nlink: u32) -> FormatResult<Vec<u8>> {
        let exact = self.messages_size_for(ObjectFormat::Legacy, &self.messages);
        let area = exact.max(min_chunk_area(ObjectFormat::Legacy));
        self.encode_v1_chunk0(&self.messages, area, nlink, 0)
    }

    /// Encode this header in the version `format` calls for.
    ///
    /// `nlink` reaches the file only in the version-1 layout; the version-2
    /// header has no reference-count field (an object with more than one hard
    /// link carries an Object Reference Count message instead).
    pub fn encode_for(&self, format: ObjectFormat, nlink: u32) -> FormatResult<Vec<u8>> {
        match format {
            ObjectFormat::Legacy => self.encode_v1(nlink),
            ObjectFormat::Modern => self.encode(),
        }
    }
}

impl ObjectHeader {
    /// Decode a v1 object header from a byte buffer, as a file open read-only
    /// loads it.
    ///
    /// v1 headers do NOT have the "OHDR" signature or a checksum. The layout is:
    /// ```text
    /// Byte 0: version = 1
    /// Byte 1: reserved
    /// Bytes 2-3: num_messages (u16 LE)
    /// Bytes 4-7: obj_ref_count (u32 LE)
    /// Bytes 8-11: header_data_size (u32 LE) — size of message data in first chunk
    /// Messages follow, each:
    ///   type: u16 LE
    ///   data_size: u16 LE
    ///   flags: u8
    ///   reserved: 3 bytes
    ///   data: data_size bytes (padded to 8-byte alignment)
    /// ```
    pub fn decode_v1(buf: &[u8]) -> FormatResult<(Self, usize)> {
        Self::load_v1(buf, false)
    }

    fn load_v1(buf: &[u8], write_intent: bool) -> FormatResult<(Self, usize)> {
        // V1 header prefix is 16 bytes: version(1) + reserved(1) + num_msg(2)
        // + ref_count(4) + chunk0_data_size(4) + reserved_padding(4)
        if buf.len() < 16 {
            return Err(FormatError::BufferTooShort {
                needed: 16,
                available: buf.len(),
            });
        }

        let version = buf[0];
        if version != 1 {
            return Err(FormatError::InvalidVersion(version));
        }

        // buf[1] = reserved
        let num_messages = u16::from_le_bytes([buf[2], buf[3]]) as usize;
        let _obj_ref_count = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let header_data_size = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
        // buf[12..16] = reserved alignment padding

        if (num_messages > 0 && header_data_size < V1_MSG_HEADER_SIZE)
            || (num_messages == 0 && header_data_size > 0)
        {
            return Err(FormatError::InvalidData(
                "bad object header chunk size".into(),
            ));
        }

        let total_consumed = 16 + header_data_size;
        if buf.len() < total_consumed {
            return Err(FormatError::BufferTooShort {
                needed: total_consumed,
                available: buf.len(),
            });
        }

        let mut messages = decode_chunk_messages(
            ObjectFormat::Legacy,
            false,
            &buf[16..total_consumed],
            write_intent,
        )?;
        if messages.len() > num_messages {
            return Err(FormatError::InvalidData(
                "bad object header message count".into(),
            ));
        }
        messages.retain(|m| m.msg_type != MSG_NIL);

        Ok((
            ObjectHeader {
                flags: 0,
                // A v1 header keeps its modification time in a message
                // (`H5O_MSG_MTIME`), never in the prefix.
                times: None,
                attr_phase_change: None,
                messages,
            },
            total_consumed,
        ))
    }

    /// Auto-detect and decode either v1 or v2 object header, as a file open
    /// read-only loads it.
    ///
    /// Checks for the "OHDR" signature to decide v2; otherwise tries v1.
    pub fn decode_any(buf: &[u8]) -> FormatResult<(Self, usize)> {
        Self::load(buf, false)
    }

    /// [`decode_any`](Self::decode_any), as a file open for writing loads the
    /// header when `write_intent`.
    pub(crate) fn load(buf: &[u8], write_intent: bool) -> FormatResult<(Self, usize)> {
        if buf.len() >= 4 && buf[0..4] == OHDR_SIGNATURE {
            Self::load_v2(buf, write_intent)
        } else if !buf.is_empty() && buf[0] == 1 {
            Self::load_v1(buf, write_intent)
        } else {
            // Try v2 first (will fail with proper error)
            Self::load_v2(buf, write_intent)
        }
    }
}

#[cfg(test)]
mod tests_v1 {
    use super::*;

    /// Build a minimal v1 object header with given messages.
    fn build_v1_header(messages: &[(u16, u8, &[u8])]) -> Vec<u8> {
        let mut msg_data = Vec::new();
        for (msg_type, flags, data) in messages {
            msg_data.extend_from_slice(&msg_type.to_le_bytes());
            msg_data.extend_from_slice(&(align_old(data.len()) as u16).to_le_bytes());
            msg_data.push(*flags);
            msg_data.extend_from_slice(&[0u8; 3]); // reserved
            msg_data.extend_from_slice(data);
            msg_data.resize(msg_data.len() + align_old(data.len()) - data.len(), 0);
        }

        let mut buf = Vec::new();
        buf.push(1); // version
        buf.push(0); // reserved
        buf.extend_from_slice(&(messages.len() as u16).to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // ref count
        buf.extend_from_slice(&(msg_data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&[0u8; 4]); // reserved padding (align to 16 bytes)
        buf.extend_from_slice(&msg_data);
        buf
    }

    #[test]
    fn test_decode_v1_empty() {
        let buf = build_v1_header(&[]);
        let (hdr, consumed) = ObjectHeader::decode_v1(&buf).unwrap();
        assert_eq!(consumed, 16); // 16-byte prefix, no messages
        assert!(hdr.messages.is_empty());
    }

    #[test]
    fn test_decode_v1_single_message() {
        let data = vec![0xAA, 0xBB, 0xCC];
        let buf = build_v1_header(&[(0x03, 0x00, &data)]);
        let (hdr, _consumed) = ObjectHeader::decode_v1(&buf).unwrap();
        assert_eq!(hdr.messages.len(), 1);
        assert_eq!(hdr.messages[0].msg_type, 0x03);
        assert_eq!(hdr.messages[0].data, [0xAA, 0xBB, 0xCC, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn test_decode_v1_multiple_messages() {
        let buf = build_v1_header(&[
            (0x01, 0x00, &[1, 2, 3, 4]),
            (0x03, 0x01, &[10, 20]),
            (0x08, 0x00, &[0xFF; 16]),
        ]);
        let (hdr, _) = ObjectHeader::decode_v1(&buf).unwrap();
        assert_eq!(hdr.messages.len(), 3);
        assert_eq!(hdr.messages[0].msg_type, 0x01);
        assert_eq!(hdr.messages[1].msg_type, 0x03);
        assert_eq!(hdr.messages[2].msg_type, 0x08);
        assert_eq!(hdr.messages[2].data, vec![0xFF; 16]);
    }

    /// The exact bytes h5py 3.15/libhdf5 1.14.6 wrote for the header of a
    /// contiguous `<i4` dataset of shape (6,) in a default (superblock-0)
    /// file: five messages, the last a null pad, chunk 0 of 256 bytes. Only
    /// the first four are re-encoded here — the pad is libhdf5 pre-allocating
    /// room to grow, not content — so the assertion is on the prefix shape and
    /// on each message's aligned envelope.
    #[test]
    fn an_encoded_v1_header_matches_the_envelope_libhdf5_writes() {
        let dataspace = vec![
            0x01, 0x01, 0x01, 0x00, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ];
        let datatype = vec![0x10, 0x08, 0, 0, 0x04, 0, 0, 0, 0, 0, 0x20, 0, 0, 0, 0, 0];
        let fill = vec![0x02, 0x02, 0x02, 0x01, 0, 0, 0, 0];
        // 18 raw bytes: version 3 contiguous layout, address then size.
        let layout = vec![
            0x03, 0x01, 0, 0x08, 0, 0, 0, 0, 0, 0, 0x18, 0, 0, 0, 0, 0, 0, 0,
        ];
        let mut header = ObjectHeader::new();
        header.add_message(0x01, 0x00, dataspace);
        header.add_message(0x03, 0x01, datatype);
        header.add_message(0x05, 0x01, fill);
        header.add_message(0x08, 0x00, layout);

        let buf = header.encode_v1(1).unwrap();
        assert_eq!(buf[0], 1, "version");
        assert_eq!(u16::from_le_bytes([buf[2], buf[3]]), 4, "message count");
        assert_eq!(
            u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            1,
            "reference count"
        );
        // (8 + 24) + (8 + 16) + (8 + 8) + (8 + 24), the layout body aligned
        // from 18 to 24.
        assert_eq!(
            u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            104,
            "chunk 0 data size"
        );
        assert_eq!(buf.len(), 16 + 104);
        // The layout message's size field records the aligned length.
        let layout_at = 16 + 32 + 24 + 16;
        assert_eq!(u16::from_le_bytes([buf[layout_at], buf[layout_at + 1]]), 8);
        assert_eq!(
            u16::from_le_bytes([buf[layout_at + 2], buf[layout_at + 3]]),
            24
        );
        assert_eq!(&buf[layout_at + 8 + 18..layout_at + 8 + 24], &[0u8; 6]);
    }

    #[test]
    fn a_v1_header_round_trips_through_its_own_decoder() {
        let mut header = ObjectHeader::new();
        header.add_message(0x11, 0x00, vec![0xAB; 16]);
        header.add_message(0x0C, 0x00, vec![0xCD; 21]);
        let buf = header.encode_v1(3).unwrap();
        let (back, consumed) = ObjectHeader::decode_v1(&buf).unwrap();
        assert_eq!(consumed, buf.len());
        assert_eq!(back.messages.len(), 2);
        assert_eq!(back.messages[0].data, vec![0xAB; 16]);
        // The 21-byte body came back padded to 24, so re-encoding is stable.
        assert_eq!(back.messages[1].data.len(), 24);
        assert_eq!(back.encode_v1(3).unwrap(), buf);
        // `decode_any` must not mistake it for a version-2 header.
        assert_eq!(ObjectHeader::decode_any(&buf).unwrap().1, buf.len());
    }

    #[test]
    fn a_v1_header_refuses_to_drop_attribute_creation_order() {
        let mut header = ObjectHeader::new();
        header.set_attribute_creation_order(CreationOrder::Tracked);
        assert!(matches!(
            header.encode_v1(1).unwrap_err(),
            FormatError::InvalidData(_)
        ));
    }

    /// The times gate is the header version, not the caller: a version-1
    /// prefix has nowhere to put them, so `encode_v1` says so instead of
    /// returning a header whose times are gone.
    #[test]
    fn a_v1_header_refuses_to_drop_its_stored_times() {
        let mut header = ObjectHeader::new();
        header.add_message(0x11, 0x00, vec![0u8; 16]);
        assert!(header.encode_v1(1).is_ok());

        header.times = Some(ObjectTimes::created_at(0x1234_5678));
        assert!(matches!(
            header.encode_v1(1).unwrap_err(),
            FormatError::InvalidData(_)
        ));
        // The same header is fine as version 2, where the prefix holds them.
        let v2 = header.encode().unwrap();
        assert_eq!(v2[5] & FLAG_STORE_TIMESTAMPS, FLAG_STORE_TIMESTAMPS);
    }

    #[test]
    fn encode_for_picks_the_version_the_format_calls_for() {
        use crate::format::ObjectFormat;
        let mut header = ObjectHeader::new();
        header.add_message(0x11, 0x00, vec![0u8; 16]);
        assert_eq!(header.encode_for(ObjectFormat::Legacy, 1).unwrap()[0], 1);
        assert_eq!(
            &header.encode_for(ObjectFormat::Modern, 1).unwrap()[0..4],
            &OHDR_SIGNATURE
        );
    }

    #[test]
    fn test_decode_v1_skips_null_messages() {
        let buf = build_v1_header(&[
            (0x00, 0x00, &[0; 8]), // null message (type 0)
            (0x03, 0x00, &[1, 2]),
        ]);
        let (hdr, _) = ObjectHeader::decode_v1(&buf).unwrap();
        assert_eq!(hdr.messages.len(), 1);
        assert_eq!(hdr.messages[0].msg_type, 0x03);
    }

    #[test]
    fn test_decode_any_v2() {
        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x01, 0x00, vec![1, 2, 3]);
        let encoded = hdr.encode().unwrap();
        let (decoded, _) = ObjectHeader::decode_any(&encoded).unwrap();
        assert_eq!(decoded.messages[0].msg_type, 0x01);
        assert!(decoded.messages[1..].iter().all(|m| m.msg_type == MSG_NIL));
    }

    #[test]
    fn test_decode_any_v1() {
        let buf = build_v1_header(&[(0x03, 0x00, &[1, 2])]);
        let (decoded, _) = ObjectHeader::decode_any(&buf).unwrap();
        assert_eq!(decoded.messages.len(), 1);
        assert_eq!(decoded.messages[0].msg_type, 0x03);
    }

    #[test]
    fn test_decode_v1_bad_version() {
        let mut buf = build_v1_header(&[]);
        buf[0] = 5;
        assert!(matches!(
            ObjectHeader::decode_v1(&buf).unwrap_err(),
            FormatError::InvalidVersion(5)
        ));
    }

    fn refused<T: std::fmt::Debug>(result: FormatResult<T>) -> String {
        match result.unwrap_err() {
            FormatError::InvalidData(why) => why,
            other => panic!("{other:?}"),
        }
    }

    fn set_u16(buf: &mut [u8], at: usize, v: u16) {
        buf[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn a_v1_chunk_is_refused_where_h5o_chunk_deserialize_refuses_it() {
        let one = build_v1_header(&[(0x03, 0x00, &[1; 8])]);
        let two = build_v1_header(&[(0x03, 0x00, &[1; 8]), (0x01, 0x00, &[2; 8])]);

        let mut unaligned = one.clone();
        set_u16(&mut unaligned, 18, 3);
        assert_eq!(
            refused(ObjectHeader::decode_v1(&unaligned)),
            "message not aligned"
        );

        let mut overrun = one.clone();
        set_u16(&mut overrun, 18, 16);
        assert_eq!(
            refused(ObjectHeader::decode_v1(&overrun)),
            "message size exceeds buffer end"
        );

        let mut gap = one.clone();
        gap[8] += 4;
        gap.extend_from_slice(&[0; 4]);
        assert_eq!(
            refused(ObjectHeader::decode_v1(&gap)),
            "gap found in early version of file format"
        );

        let mut uncounted = two.clone();
        set_u16(&mut uncounted, 2, 1);
        assert_eq!(
            refused(ObjectHeader::decode_v1(&uncounted)),
            "bad object header message count"
        );

        let mut counted_into_continuations = two;
        set_u16(&mut counted_into_continuations, 2, 3);
        assert_eq!(
            ObjectHeader::decode_v1(&counted_into_continuations)
                .unwrap()
                .0
                .messages
                .len(),
            2
        );

        let mut empty_area = build_v1_header(&[]);
        set_u16(&mut empty_area, 2, 1);
        assert_eq!(
            refused(ObjectHeader::decode_v1(&empty_area)),
            "bad object header chunk size"
        );
        let mut no_count = one;
        set_u16(&mut no_count, 2, 0);
        assert_eq!(
            refused(ObjectHeader::decode_v1(&no_count)),
            "bad object header chunk size"
        );
    }

    #[test]
    fn a_v2_chunk_tail_is_a_gap_only_in_a_chunk_without_null_messages() {
        use crate::format::ObjectFormat::Modern;
        let datatype_then_gap = [0x03, 0, 0, 0, 0xEE, 0xEE];
        let null_then_gap = [0x00, 0, 0, 0, 0xEE, 0xEE];
        assert_eq!(
            decode_chunk_messages(Modern, false, &datatype_then_gap, false)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            refused(decode_chunk_messages(Modern, false, &null_then_gap, false)),
            "gap in chunk with no null messages"
        );
        assert_eq!(
            refused(decode_chunk_messages(Modern, false, &[0x03, 0], false)),
            "ran off end of input buffer while decoding"
        );
    }

    #[test]
    fn test_decode_v1_buffer_too_short() {
        assert!(matches!(
            ObjectHeader::decode_v1(&[1, 0, 0]).unwrap_err(),
            FormatError::BufferTooShort { .. }
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `hdr` without the NIL a header short of `H5O_MIN_SIZE` is padded with.
    fn unpadded(mut hdr: ObjectHeader) -> ObjectHeader {
        hdr.messages.retain(|m| m.msg_type != MSG_NIL);
        hdr
    }

    #[test]
    fn test_empty_header_roundtrip() {
        let hdr = ObjectHeader::new();
        let encoded = hdr.encode().unwrap();

        // OHDR(4) + version(1) + flags(1) + chunk0_size(1) + checksum(4) = 11,
        // around the minimum area, one NIL, as `H5O_apply_ohdr` sizes it.
        assert_eq!(encoded.len(), 11 + MIN_CHUNK_AREA);
        assert_eq!(&encoded[..4], b"OHDR");
        assert_eq!(encoded[4], 2); // version
        assert_eq!(encoded[5] & FLAG_SIZE_MASK, 0);

        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.messages.len(), 1);
        assert_eq!(decoded.messages[0].msg_type, MSG_NIL);
        assert_eq!(unpadded(decoded), hdr);
    }

    #[test]
    fn test_single_message_roundtrip() {
        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x01, 0x00, vec![0xAA, 0xBB, 0xCC]);

        let encoded = hdr.encode().unwrap();
        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        let decoded = unpadded(decoded);
        assert_eq!(decoded.messages.len(), 1);
        assert_eq!(decoded.messages[0].msg_type, 0x01);
        assert_eq!(decoded.messages[0].flags, 0x00);
        assert_eq!(decoded.messages[0].data, vec![0xAA, 0xBB, 0xCC]);
    }

    #[test]
    fn test_multiple_messages_roundtrip() {
        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x01, 0x00, vec![1, 2, 3, 4]);
        hdr.add_message(0x03, 0x01, vec![10, 20]);
        hdr.add_message(0x0C, 0x00, vec![]);

        let encoded = hdr.encode().unwrap();
        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        assert_eq!(unpadded(decoded), hdr);
    }

    #[test]
    fn test_with_creation_order() {
        let mut hdr = ObjectHeader {
            flags: 0x02 | FLAG_ATTR_CREATION_ORDER_TRACKED,
            times: None,
            attr_phase_change: None,
            messages: Vec::new(),
        };
        hdr.add_message(0x01, 0x00, vec![0xFF; 8]);
        hdr.add_message(0x03, 0x00, vec![0xEE; 4]);

        let encoded = hdr.encode().unwrap();
        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.messages.len(), 2);
        assert_eq!(decoded.messages[0].data, vec![0xFF; 8]);
        assert_eq!(decoded.messages[1].data, vec![0xEE; 4]);
    }

    /// The per-message creation index survives a round trip, and lands where
    /// libhdf5 puts it: right after the message flags byte, ahead of the
    /// message data.
    #[test]
    fn a_tracked_header_round_trips_each_message_creation_index() {
        let mut hdr = ObjectHeader::new();
        hdr.set_attribute_creation_order(CreationOrder::Indexed);
        hdr.add_message_indexed(0x0C, 0x00, vec![0xAA; 6], 0);
        hdr.add_message_indexed(0x0C, 0x00, vec![0xBB; 6], 1);
        hdr.add_message_indexed(0x0C, 0x00, vec![0xCC; 6], 2);

        let encoded = hdr.encode().unwrap();
        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, hdr);
        let indices: Vec<u16> = decoded.messages.iter().map(|m| m.creation_index).collect();
        assert_eq!(indices, vec![0, 1, 2]);

        // Off: no index is written, and every message decodes with 0.
        let mut plain = ObjectHeader::new();
        plain.add_message(0x0C, 0x00, vec![0xAA; 6]);
        assert!(plain.encode().unwrap().len() < encoded.len());
        let (plain_back, _) = ObjectHeader::decode(&plain.encode().unwrap()).unwrap();
        assert_eq!(plain_back.messages[0].creation_index, 0);
    }

    /// The two flag bits are set and read back independently, so a header that
    /// tracks without indexing survives a decode as exactly that — the state
    /// `H5Pset_attr_creation_order(H5P_CRT_ORDER_TRACKED)` produces.
    #[test]
    fn each_attribute_creation_order_state_round_trips_through_the_flags() {
        for order in [
            CreationOrder::Untracked,
            CreationOrder::Tracked,
            CreationOrder::Indexed,
        ] {
            let mut hdr = ObjectHeader::new();
            hdr.set_attribute_creation_order(order);
            hdr.add_message_indexed(0x0C, 0x00, vec![0xAA; 6], 3);
            let (decoded, _) = ObjectHeader::decode(&hdr.encode().unwrap()).unwrap();
            assert_eq!(decoded.attribute_creation_order(), order);
            let want_index = if order.is_tracked() { 3 } else { 0 };
            assert_eq!(decoded.messages[0].creation_index, want_index);
        }
    }

    /// Setting a policy clears whatever the previous one left behind, so a
    /// header recovered as indexed and re-declared untracked does not keep a
    /// stale bit.
    #[test]
    fn setting_a_weaker_policy_clears_the_stronger_one() {
        let mut hdr = ObjectHeader::new();
        hdr.set_attribute_creation_order(CreationOrder::Indexed);
        hdr.set_attribute_creation_order(CreationOrder::Untracked);
        assert_eq!(hdr.attribute_creation_order(), CreationOrder::Untracked);
        assert_eq!(hdr.flags, 0);
    }

    /// The four times survive a round trip in `H5O__cache_serialize` order,
    /// and their presence is what sets `H5O_HDR_STORE_TIMES` in the file.
    #[test]
    fn stored_times_round_trip_and_set_the_flag() {
        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x01, 0x00, vec![1, 2, 3]);
        let without = hdr.encode().unwrap();

        hdr.times = Some(ObjectTimes {
            access: 0x0A0A_0A0A,
            modification: 0x0B0B_0B0B,
            change: 0x0C0C_0C0C,
            birth: 0x0D0D_0D0D,
        });
        let with = hdr.encode().unwrap();

        assert_eq!(with.len(), without.len() + 16);
        assert_eq!(with[5] & FLAG_STORE_TIMESTAMPS, FLAG_STORE_TIMESTAMPS);
        assert_eq!(&with[6..10], &0x0A0A_0A0Au32.to_le_bytes());
        assert_eq!(&with[10..14], &0x0B0B_0B0Bu32.to_le_bytes());
        assert_eq!(&with[14..18], &0x0C0C_0C0Cu32.to_le_bytes());
        assert_eq!(&with[18..22], &0x0D0D_0D0Du32.to_le_bytes());

        let (decoded, consumed) = ObjectHeader::decode(&with).expect("decode failed");
        assert_eq!(consumed, with.len());
        assert_eq!(unpadded(decoded), hdr);
    }

    #[test]
    fn attribute_phase_change_round_trips_and_sets_the_flag() {
        let mut hdr = ObjectHeader::new();
        hdr.flags |= FLAG_NON_DEFAULT_ATTR_THRESHOLDS;
        hdr.add_message(0x01, 0x00, vec![1, 2, 3]);
        let without = hdr.encode().unwrap();
        assert_eq!(without[5] & FLAG_NON_DEFAULT_ATTR_THRESHOLDS, 0);

        hdr.attr_phase_change = Some(AttrPhaseChange {
            max_compact: 20,
            min_dense: 10,
        });
        let with = hdr.encode().unwrap();
        assert_eq!(with.len(), without.len() + 4);
        assert_eq!(
            with[5] & FLAG_NON_DEFAULT_ATTR_THRESHOLDS,
            FLAG_NON_DEFAULT_ATTR_THRESHOLDS
        );
        assert_eq!(&with[6..10], &[20, 0, 10, 0]);

        let (decoded, consumed) = ObjectHeader::decode(&with).expect("decode failed");
        assert_eq!(consumed, with.len());
        assert_eq!(decoded.attr_phase_change, hdr.attr_phase_change);
        assert_eq!(decoded.flags & FLAG_NON_DEFAULT_ATTR_THRESHOLDS, 0);
        assert!(matches!(
            decoded.encode_v1(1).unwrap_err(),
            FormatError::InvalidData(_)
        ));
    }

    #[test]
    fn a_max_compact_below_min_dense_does_not_decode() {
        let mut hdr = ObjectHeader::new();
        hdr.attr_phase_change = Some(AttrPhaseChange {
            max_compact: 3,
            min_dense: 4,
        });
        hdr.add_message(0x01, 0x00, vec![1, 2, 3]);
        assert!(matches!(
            ObjectHeader::decode(&hdr.encode().unwrap()).unwrap_err(),
            FormatError::InvalidData(_)
        ));
    }

    /// The flag cannot be set without the times behind it: bit 5 poked into
    /// `flags` by hand is dropped at encode rather than announcing sixteen
    /// bytes that are not there — the shape that made a rewrite emit zero
    /// timestamps.
    #[test]
    fn the_timestamps_flag_is_never_written_without_times() {
        let mut hdr = ObjectHeader::new();
        hdr.flags |= FLAG_STORE_TIMESTAMPS;
        hdr.add_message(0x01, 0x00, vec![1, 2, 3]);

        let encoded = hdr.encode().unwrap();
        assert_eq!(encoded[5] & FLAG_STORE_TIMESTAMPS, 0);
        let (decoded, _) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(decoded.times, None);
        assert_eq!(decoded.flags & FLAG_STORE_TIMESTAMPS, 0);
    }

    /// `H5O_touch_oh` on a version-2 header moves access and change time to
    /// now and leaves modification and birth time alone.
    #[test]
    fn touching_moves_access_and_change_time_only() {
        let before = ObjectTimes {
            access: 100,
            modification: 200,
            change: 300,
            birth: 400,
        };
        assert_eq!(
            before.touched(999),
            ObjectTimes {
                access: 999,
                modification: 200,
                change: 999,
                birth: 400,
            }
        );
        assert_eq!(
            ObjectTimes::created_at(7).touched(7),
            ObjectTimes::created_at(7)
        );
    }

    #[test]
    fn test_chunk0_size_1byte() {
        // flags bits 0-1 = 0 => 1-byte chunk0 size
        let mut hdr = ObjectHeader {
            flags: 0x00,
            times: None,
            attr_phase_change: None,
            messages: Vec::new(),
        };
        hdr.add_message(0x01, 0x00, vec![42]);

        let encoded = hdr.encode().unwrap();
        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.messages[0].data, vec![42]);
    }

    #[test]
    fn test_chunk0_size_2byte() {
        // flags bits 0-1 = 1 => 2-byte chunk0 size
        let mut hdr = ObjectHeader {
            flags: 0x01,
            times: None,
            attr_phase_change: None,
            messages: Vec::new(),
        };
        hdr.add_message(0x01, 0x00, vec![1, 2, 3]);

        let encoded = hdr.encode().unwrap();
        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.messages[0].data, vec![1, 2, 3]);
    }

    #[test]
    fn test_chunk0_size_8byte() {
        // flags bits 0-1 = 3 => 8-byte chunk0 size
        let mut hdr = ObjectHeader {
            flags: 0x03,
            times: None,
            attr_phase_change: None,
            messages: Vec::new(),
        };
        hdr.add_message(0x01, 0x00, vec![0xDE, 0xAD]);

        let encoded = hdr.encode().unwrap();
        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.messages[0].data, vec![0xDE, 0xAD]);
    }

    #[test]
    fn test_decode_bad_signature() {
        let mut data = vec![0u8; 20];
        data[0..4].copy_from_slice(b"XHDR");
        let err = ObjectHeader::decode(&data).unwrap_err();
        assert!(matches!(err, FormatError::InvalidSignature));
    }

    #[test]
    fn test_decode_bad_version() {
        let hdr = ObjectHeader::new();
        let mut encoded = hdr.encode().unwrap();
        encoded[4] = 99; // corrupt version
        let err = ObjectHeader::decode(&encoded).unwrap_err();
        assert!(matches!(err, FormatError::InvalidVersion(99)));
    }

    #[test]
    fn test_decode_checksum_mismatch() {
        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x01, 0x00, vec![1, 2, 3]);
        let mut encoded = hdr.encode().unwrap();
        // Corrupt a message byte
        let last_data = encoded.len() - 5;
        encoded[last_data] ^= 0xFF;
        let err = ObjectHeader::decode(&encoded).unwrap_err();
        assert!(matches!(err, FormatError::ChecksumMismatch { .. }));
    }

    #[test]
    fn test_decode_buffer_too_short() {
        let err = ObjectHeader::decode(&[0u8; 5]).unwrap_err();
        assert!(matches!(err, FormatError::BufferTooShort { .. }));
    }

    #[test]
    fn test_decode_with_trailing_data() {
        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x01, 0x00, vec![7, 8, 9]);
        let mut encoded = hdr.encode().unwrap();
        let original_len = encoded.len();
        encoded.extend_from_slice(&[0xBB; 50]); // trailing garbage

        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, original_len);
        assert_eq!(unpadded(decoded), hdr);
    }

    #[test]
    fn test_large_message_payload() {
        let mut hdr = ObjectHeader::new();
        let big_data = vec![0x42; 1000];
        hdr.add_message(0x0C, 0x00, big_data.clone());

        let encoded = hdr.encode().unwrap();
        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.messages[0].data.len(), 1000);
        assert_eq!(decoded.messages[0].data, big_data);
    }

    /// The largest payload the size field can express still round-trips.
    #[test]
    fn test_message_payload_at_size_limit() {
        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x0C, 0x00, vec![0x42; MAX_MESSAGE_SIZE]);

        let encoded = hdr.encode().expect("encode at the limit must succeed");
        let (decoded, consumed) = ObjectHeader::decode(&encoded).expect("decode failed");
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.messages[0].data.len(), MAX_MESSAGE_SIZE);
    }

    /// One byte past the limit is refused. Encoding it would store the length
    /// modulo 65536 — here 0 — and every message after it would decode from
    /// the middle of this one's payload, with a checksum that still matches.
    #[test]
    fn test_message_payload_over_size_limit_is_refused() {
        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x01, 0x00, vec![7; 4]);
        hdr.add_message(0x0C, 0x00, vec![0x42; MAX_MESSAGE_SIZE + 1]);

        let err = hdr.encode().expect_err("over the limit must not encode");
        let msg = err.to_string();
        assert!(msg.contains("0x0C"), "{msg}");
        assert!(msg.contains(&(MAX_MESSAGE_SIZE + 1).to_string()), "{msg}");
    }

    /// A version-2 envelope has one byte for the type, so a type only a
    /// version-1 header can hold is refused rather than stored as its low byte.
    #[test]
    fn a_type_past_one_byte_does_not_encode_in_version_2() {
        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x103, 0x00, vec![7; 4]);
        let err = hdr.encode().expect_err("0x103 must not encode as 0x03");
        assert!(err.to_string().contains("0x103"), "{err}");
        assert_eq!(hdr.encode_v1(1).map(|_| ()).ok(), Some(()));
    }

    #[test]
    fn test_default() {
        let hdr = ObjectHeader::default();
        assert_eq!(hdr.flags, 0);
        assert!(hdr.messages.is_empty());
    }

    /// A header with three 40-byte messages, for the chunking tests below.
    fn chunked_header() -> ObjectHeader {
        let mut hdr = ObjectHeader::new();
        for (i, t) in [0x02u16, 0x0A, 0x0C].iter().enumerate() {
            hdr.add_message(*t, 0x00, vec![i as u8; 40]);
        }
        hdr
    }

    /// A capacity that covers every message leaves one chunk, and the image is
    /// the one `encode` produces on its own.
    #[test]
    fn a_capacity_that_fits_every_message_plans_one_chunk() {
        let hdr = chunked_header();
        let ctx = FormatContext::default_v3();
        let plan = hdr.plan_chunks(ObjectFormat::Modern, 1024, &ctx).unwrap();
        assert_eq!(plan.continuation_size, 0);
        let (chunk0, continuation) = hdr
            .encode_chunked(&plan, ObjectFormat::Modern, &ctx, 0x1000, 1)
            .unwrap();
        assert!(continuation.is_none());
        assert_eq!(chunk0, hdr.encode().unwrap());
        assert_eq!(chunk0.len(), plan.chunk0_size);
    }

    /// Past the capacity the tail of the message list moves into an `OCHK`
    /// chunk, chunk 0 names it by address and length, and both chunks carry a
    /// checksum over their own image.
    #[test]
    fn messages_past_the_capacity_move_into_a_continuation_chunk() {
        let hdr = chunked_header();
        let ctx = FormatContext::default_v3();
        // Room for one 44-byte message and the 20-byte continuation message.
        let plan = hdr.plan_chunks(ObjectFormat::Modern, 64, &ctx).unwrap();
        assert_eq!(plan.continuation_size, 4 + 2 * 44 + 4);
        let (chunk0, continuation) = hdr
            .encode_chunked(&plan, ObjectFormat::Modern, &ctx, 0x2000, 1)
            .unwrap();
        let continuation = continuation.unwrap();
        assert_eq!(chunk0.len(), plan.chunk0_size);
        assert_eq!(continuation.len(), plan.continuation_size);
        assert_eq!(&continuation[..4], &OCHK_SIGNATURE);

        let (decoded, consumed) = ObjectHeader::decode(&chunk0).unwrap();
        assert_eq!(consumed, chunk0.len());
        assert_eq!(
            decoded.messages.len(),
            2,
            "the first message and the pointer"
        );
        assert_eq!(decoded.messages[0], hdr.messages[0]);
        let pointer = &decoded.messages[1];
        assert_eq!(pointer.msg_type, MSG_CONTINUATION);
        assert_eq!(
            u64::from_le_bytes(pointer.data[..8].try_into().unwrap()),
            0x2000
        );
        assert_eq!(
            u64::from_le_bytes(pointer.data[8..16].try_into().unwrap()),
            plan.continuation_size as u64
        );

        let body = &continuation[..continuation.len() - 4];
        let stored = u32::from_le_bytes(continuation[continuation.len() - 4..].try_into().unwrap());
        assert_eq!(stored, checksum_metadata(body));
    }

    /// Space left in chunk 0 becomes a NIL message when a message envelope
    /// fits in it, and zero bytes — a "gap" — when it does not.
    #[test]
    fn leftover_chunk_zero_space_is_a_nil_message_or_a_gap() {
        let hdr = chunked_header();
        let ctx = FormatContext::default_v3();

        // 44 (message) + 20 (continuation) + 8 leaves room for a NIL.
        let (chunk0, _) = hdr
            .encode_chunked(
                &hdr.plan_chunks(ObjectFormat::Modern, 72, &ctx).unwrap(),
                ObjectFormat::Modern,
                &ctx,
                0x2000,
                1,
            )
            .unwrap();
        let tail = &chunk0[chunk0.len() - 4 - 8..chunk0.len() - 4];
        assert_eq!(tail, [MSG_NIL as u8, 4, 0, 0, 0, 0, 0, 0]);

        // Three bytes over is one short of an envelope, so they stay a gap.
        let (chunk0, _) = hdr
            .encode_chunked(
                &hdr.plan_chunks(ObjectFormat::Modern, 67, &ctx).unwrap(),
                ObjectFormat::Modern,
                &ctx,
                0x2000,
                1,
            )
            .unwrap();
        assert_eq!(&chunk0[chunk0.len() - 4 - 3..chunk0.len() - 4], [0, 0, 0]);
        // A gap is not a message: the decoder stops at it.
        let (decoded, _) = ObjectHeader::decode(&chunk0).unwrap();
        assert_eq!(decoded.messages.len(), 2);
    }

    /// A block with no room for the message naming the continuation cannot
    /// be planned: chunk 0 would spill with nothing pointing at the spill. A
    /// fresh header never meets this, since its area is at least
    /// `H5O_MIN_SIZE`; a kept block from an older writer can.
    #[test]
    fn a_capacity_below_the_continuation_message_is_refused() {
        let hdr = chunked_header();
        let err = hdr
            .plan_chunks_in(
                ObjectFormat::Modern,
                7 + 19 + 4,
                &FormatContext::default_v3(),
            )
            .expect_err("19 bytes cannot hold a 20-byte continuation message");
        assert!(err.to_string().contains("continuation chunk"), "{err}");
    }

    /// `H5O_MIN_SIZE` is the least message area libhdf5 gives a chunk, and
    /// it grows a header on that assumption. Short of it, the rest is a NIL
    /// where its envelope fits and a gap where it does not; at it, nothing.
    #[test]
    fn chunk_zero_gets_at_least_the_minimum_area() {
        let ctx = FormatContext::default_v3();
        for (body, nil) in [(12usize, Some(2usize)), (15, None), (18, None)] {
            let mut hdr = ObjectHeader::new();
            hdr.add_message(0x03, 0x00, vec![1; body]);
            let plan = hdr
                .plan_chunks(ObjectFormat::Modern, usize::MAX, &ctx)
                .unwrap();
            let (chunk0, _) = hdr
                .encode_chunked(&plan, ObjectFormat::Modern, &ctx, 0, 1)
                .unwrap();
            assert_eq!(usize::from(chunk0[6]), MIN_CHUNK_AREA, "body {body}");
            let (decoded, _) = ObjectHeader::decode(&chunk0).unwrap();
            assert_eq!(
                decoded.messages.get(1).map(|m| m.data.len()),
                nil,
                "body {body}"
            );
        }

        let mut hdr = ObjectHeader::new();
        hdr.add_message(0x03, 0x00, vec![1; 8]);
        let v1 = hdr.encode_v1(1).unwrap();
        assert_eq!(v1.len(), V1_PREFIX_SIZE + align_old(MIN_CHUNK_AREA));
        assert_eq!(u16::from_le_bytes([v1[2], v1[3]]), 2, "the NIL is counted");
        let (decoded, _) = ObjectHeader::decode_v1(&v1).unwrap();
        assert_eq!(decoded.messages, hdr.messages);
    }

    /// The times a version-2 header stores sit in its prefix, ahead of the
    /// message area a plan divides — so a header carrying them reserves
    /// sixteen more bytes for chunk 0 and spills at exactly the same message.
    ///
    /// `chunk0_capacity` in the writer budgets the *message* area, and the
    /// prefix is added on top of it here; a plan that folded the times into
    /// that budget would size chunk 0 sixteen bytes short of the image
    /// `encode_chunked` then produces, which `check_header_size` refuses.
    #[test]
    fn the_times_prefix_widens_chunk_zero_without_moving_the_split() {
        let ctx = FormatContext::default_v3();
        let plain = chunked_header();
        let mut timed = chunked_header();
        timed.times = Some(ObjectTimes::created_at(0x5EED_1234));

        for capacity in [72usize, 120, 1024] {
            let a = plain
                .plan_chunks(ObjectFormat::Modern, capacity, &ctx)
                .unwrap();
            let b = timed
                .plan_chunks(ObjectFormat::Modern, capacity, &ctx)
                .unwrap();
            assert_eq!(a.split, b.split, "capacity {capacity}: same split");
            assert_eq!(
                a.continuation_size, b.continuation_size,
                "capacity {capacity}: same continuation"
            );
            assert_eq!(
                b.chunk0_size,
                a.chunk0_size + 16,
                "capacity {capacity}: four times of four bytes"
            );
        }

        // And the plan describes the image: chunk 0 is the length the plan
        // said, times included.
        let plan = timed.plan_chunks(ObjectFormat::Modern, 72, &ctx).unwrap();
        let (chunk0, continuation) = timed
            .encode_chunked(&plan, ObjectFormat::Modern, &ctx, 0x2000, 1)
            .unwrap();
        assert_eq!(chunk0.len(), plan.chunk0_size);
        assert_eq!(continuation.unwrap().len(), plan.continuation_size);
        let (decoded, _) = ObjectHeader::decode(&chunk0).unwrap();
        assert_eq!(decoded.times, timed.times);
    }

    /// A version-1 header planned with no bound is one chunk, and the image
    /// is the one `encode_v1` produces on its own — which is how the writer
    /// lays out a fresh legacy header whatever it holds.
    #[test]
    fn a_version_one_plan_with_no_bound_is_one_chunk() {
        let hdr = chunked_header();
        let ctx = FormatContext::default_v3();
        let plan = hdr
            .plan_chunks(ObjectFormat::Legacy, usize::MAX, &ctx)
            .unwrap();
        assert_eq!(plan.continuation_size, 0);
        let (chunk0, continuation) = hdr
            .encode_chunked(&plan, ObjectFormat::Legacy, &ctx, 0x2000, 3)
            .unwrap();
        assert!(continuation.is_none());
        assert_eq!(chunk0, hdr.encode_v1(3).unwrap());
        assert_eq!(chunk0.len(), plan.chunk0_size);
    }

    /// Past the capacity a version-1 header spills into a bare continuation
    /// chunk — messages with no signature and no checksum — and chunk 0's
    /// prefix counts every message in the header: its own, the one naming
    /// the continuation, the NIL filling the rest of the area, and the
    /// spilled ones, which is the count `H5O_protect` checks the chunks
    /// against (H5Oint.c:1094).
    #[test]
    fn a_version_one_header_spills_into_a_bare_continuation_chunk() {
        let hdr = chunked_header();
        let ctx = FormatContext::default_v3();
        // Each message is 8 + 40 bytes; the continuation message is 8 + 16.
        // 80 bytes hold one of each and leave 8: a NIL with an empty body.
        let plan = hdr.plan_chunks(ObjectFormat::Legacy, 80, &ctx).unwrap();
        assert_eq!(plan.chunk0_size, 16 + 80);
        assert_eq!(plan.continuation_size, 2 * 48);
        let (chunk0, continuation) = hdr
            .encode_chunked(&plan, ObjectFormat::Legacy, &ctx, 0x2000, 1)
            .unwrap();
        let continuation = continuation.unwrap();
        assert_eq!(chunk0.len(), plan.chunk0_size);
        assert_eq!(continuation.len(), plan.continuation_size);
        assert_eq!(u16::from_le_bytes([chunk0[2], chunk0[3]]), 5, "nmesgs");
        assert_eq!(&chunk0[8..12], &80u32.to_le_bytes());
        // The NIL closes the area: type 0, an empty padded body.
        assert_eq!(&chunk0[16 + 48 + 24..], &[0u8; 8]);

        let (decoded, consumed) = ObjectHeader::decode_v1(&chunk0).unwrap();
        assert_eq!(consumed, chunk0.len());
        assert_eq!(
            decoded.messages.len(),
            2,
            "the first message and the pointer"
        );
        assert_eq!(decoded.messages[0], hdr.messages[0]);
        let pointer = &decoded.messages[1];
        assert_eq!(pointer.msg_type, MSG_CONTINUATION);
        assert_eq!(
            u64::from_le_bytes(pointer.data[..8].try_into().unwrap()),
            0x2000
        );
        assert_eq!(
            u64::from_le_bytes(pointer.data[8..16].try_into().unwrap()),
            plan.continuation_size as u64
        );
        // Bare messages: the second message's envelope opens the chunk.
        assert_eq!(&continuation[..4], &[0x0A, 0, 40, 0]);
        assert_eq!(&continuation[8..48], &hdr.messages[1].data[..]);
        assert_eq!(&continuation[48..52], &[0x0C, 0, 40, 0]);
    }

    /// A plan into an existing block holds chunk 0 to the block: a header
    /// that fits leaves the rest as a NIL message (version 2) or a NIL whose
    /// padded body fills it (version 1), and a block the messages outgrow
    /// spills exactly as a capacity would.
    #[test]
    fn a_plan_into_a_block_holds_chunk_zero_to_it() {
        let hdr = chunked_header();
        let ctx = FormatContext::default_v3();

        // Version 2 under a one-byte size field: 4 + 1 + 1 + 1 of prefix, the
        // three 44-byte messages, 20 bytes to spare, and the checksum.
        let block = 7 + 3 * 44 + 20 + 4;
        let plan = hdr
            .plan_chunks_in(ObjectFormat::Modern, block, &ctx)
            .unwrap();
        assert_eq!((plan.chunk0_size, plan.continuation_size), (block, 0));
        let (chunk0, continuation) = hdr
            .encode_chunked(&plan, ObjectFormat::Modern, &ctx, 0, 1)
            .unwrap();
        assert!(continuation.is_none());
        assert_eq!(chunk0.len(), block);
        let (decoded, consumed) = ObjectHeader::decode(&chunk0).unwrap();
        assert_eq!(consumed, block);
        assert_eq!(decoded.messages[..3], hdr.messages[..]);
        assert_eq!(decoded.messages[3].msg_type, MSG_NIL);
        assert_eq!(decoded.messages[3].data.len(), 20 - 4);

        // The same block split: 7 + area + 4 with area = 44 + 20 (pointer) + 8.
        let plan = hdr
            .plan_chunks_in(ObjectFormat::Modern, 7 + 72 + 4, &ctx)
            .unwrap();
        assert_eq!(plan.chunk0_size, 7 + 72 + 4);
        assert_eq!(plan.continuation_size, 4 + 2 * 44 + 4);

        // Version 1: 16 of prefix, three 48-byte messages, and 16 to spare —
        // a NIL with an 8-byte padded body.
        let block = 16 + 3 * 48 + 16;
        let plan = hdr
            .plan_chunks_in(ObjectFormat::Legacy, block, &ctx)
            .unwrap();
        assert_eq!((plan.chunk0_size, plan.continuation_size), (block, 0));
        let (chunk0, _) = hdr
            .encode_chunked(&plan, ObjectFormat::Legacy, &ctx, 0, 1)
            .unwrap();
        assert_eq!(chunk0.len(), block);
        assert_eq!(u16::from_le_bytes([chunk0[2], chunk0[3]]), 4, "nmesgs");
        assert_eq!(&chunk0[block - 16..block - 12], &[0, 0, 8, 0]);
        let (decoded, consumed) = ObjectHeader::decode_v1(&chunk0).unwrap();
        assert_eq!(consumed, block);
        assert_eq!(decoded.messages, hdr.messages);

        // A version-1 area that is not a multiple of eight has no legal
        // padding; a block too short for either prefix has no chunk 0.
        for (format, block) in [
            (ObjectFormat::Legacy, 16 + 3 * 48 + 12),
            (ObjectFormat::Legacy, 8),
            (ObjectFormat::Modern, 10),
        ] {
            hdr.plan_chunks_in(format, block, &ctx)
                .expect_err("an undescribable block");
        }
    }

    /// A plan into a block takes the narrowest chunk-0 size field that can
    /// express the area, whatever width the header's own flags name: a
    /// header libhdf5 sized exactly for its messages — under a one-byte
    /// field — takes them back without spilling, and a block past 255 bytes
    /// of area widens the field rather than being refused.
    #[test]
    fn a_plan_into_a_block_takes_the_narrowest_size_field() {
        let mut hdr = chunked_header();
        // The header's own field would be the widest: the plan ignores it.
        hdr.flags |= 3;
        let ctx = FormatContext::default_v3();

        // libhdf5's exact fit for these messages: a one-byte field.
        let exact = 7 + 3 * 44 + 4;
        let plan = hdr
            .plan_chunks_in(ObjectFormat::Modern, exact, &ctx)
            .unwrap();
        assert_eq!(plan.continuation_size, 0);
        let (chunk0, _) = hdr
            .encode_chunked(&plan, ObjectFormat::Modern, &ctx, 0, 1)
            .unwrap();
        assert_eq!(chunk0.len(), exact);
        assert_eq!(chunk0[5] & FLAG_SIZE_MASK, 0);
        let (decoded, _) = ObjectHeader::decode(&chunk0).unwrap();
        assert_eq!(decoded.messages, hdr.messages);

        // 300 bytes of area need a two-byte field.
        let plan = hdr
            .plan_chunks_in(ObjectFormat::Modern, 8 + 300 + 4, &ctx)
            .unwrap();
        let (chunk0, _) = hdr
            .encode_chunked(&plan, ObjectFormat::Modern, &ctx, 0, 1)
            .unwrap();
        assert_eq!(chunk0.len(), 8 + 300 + 4);
        assert_eq!(chunk0[5] & FLAG_SIZE_MASK, 1);
        let (decoded, consumed) = ObjectHeader::decode(&chunk0).unwrap();
        assert_eq!(consumed, chunk0.len());
        assert_eq!(decoded.messages[..3], hdr.messages[..]);

        // The header itself is left as it was.
        assert_eq!(hdr.flags & FLAG_SIZE_MASK, 3);
    }
}
