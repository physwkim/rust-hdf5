//! Attribute message (type 0x0C) -- describes an attribute attached to an object.
//!
//! Binary layout (version 3, no shared datatypes):
//!
//! ```text
//!   Byte 0:    version = 3
//!   Byte 1:    flags (0 for non-shared)
//!   Bytes 2-3: name_size (u16 LE, including null terminator)
//!   Bytes 4-5: datatype_size (u16 LE)
//!   Bytes 6-7: dataspace_size (u16 LE)
//!   Byte 8:    name character set encoding (0=ASCII, 1=UTF-8)
//!   <name: name_size bytes, null-terminated>
//!   <encoded datatype message: datatype_size bytes>
//!   <encoded dataspace message: dataspace_size bytes>
//!   <raw attribute data>
//! ```

use crate::format::messages::dataspace::DataspaceMessage;
use crate::format::messages::datatype::DatatypeMessage;
use crate::format::{FormatContext, FormatError, FormatResult, LibverBound};

const ATTR_VERSION: u8 = 3;

/// `H5O_ATTR_FLAG_TYPE_SHARED` (H5Oattr.c:88): the datatype field holds a
/// shared-message pointer rather than the datatype message.
pub const ATTR_FLAG_TYPE_SHARED: u8 = 0x01;
/// `H5O_ATTR_FLAG_SPACE_SHARED` (H5Oattr.c:89), the same for the dataspace.
pub const ATTR_FLAG_SPACE_SHARED: u8 = 0x02;

/// One attribute message body, and where its datatype and dataspace fields
/// sit inside it.
///
/// The offsets are what a caller that put a shared-message pointer in either
/// field needs in order to fill the pointer's heap ID in later, once the heap
/// it points into has been laid out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedAttribute {
    /// The message payload.
    pub body: Vec<u8>,
    /// Offset of the datatype field in `body`.
    pub datatype_at: usize,
    /// Offset of the dataspace field in `body`.
    pub dataspace_at: usize,
}

/// An HDF5 attribute message.
#[derive(Debug, Clone, PartialEq)]
pub struct AttributeMessage {
    /// Attribute name.
    pub name: String,
    /// The `H5T_cset_t` of `name`: 0 ASCII, which libhdf5 and h5py give every
    /// attribute they create, 1 UTF-8. `H5O__attr_decode` takes any value.
    pub cset: u8,
    /// Datatype of the attribute value.
    pub datatype: DatatypeMessage,
    /// Dataspace (scalar or simple).
    pub dataspace: DataspaceMessage,
    /// Raw attribute value data.
    pub data: Vec<u8>,
}

impl AttributeMessage {
    /// Create a scalar string attribute with the given name and value.
    ///
    /// Uses a null-terminated UTF-8 fixed-length string datatype with
    /// size = value.len() + 1 (for the null terminator), and a scalar
    /// dataspace.
    pub fn scalar_string(name: &str, value: &str) -> Self {
        let str_size = (value.len() + 1) as u32; // +1 for null terminator
        let datatype = DatatypeMessage::fixed_string_utf8(str_size);
        let dataspace = DataspaceMessage::scalar();

        // Data: string bytes + null terminator
        let mut data = Vec::with_capacity(str_size as usize);
        data.extend_from_slice(value.as_bytes());
        data.push(0); // null terminator

        Self {
            name: name.to_string(),
            cset: 0,
            datatype,
            dataspace,
            data,
        }
    }

    /// Create a scalar numeric attribute with raw bytes as value.
    pub fn scalar_numeric(name: &str, datatype: DatatypeMessage, data: Vec<u8>) -> Self {
        Self {
            name: name.to_string(),
            cset: 0,
            datatype,
            dataspace: DataspaceMessage::scalar(),
            data,
        }
    }

    /// Create a numeric array attribute with a simple dataspace.
    ///
    /// `dims` are the dimension sizes (e.g. `&[3]` for the 1-D array
    /// attributes AreaDetector writes). `data` is the row-major raw bytes and
    /// must hold `product(dims) * datatype.element_size()` bytes — the caller
    /// owns that invariant. An empty `dims` yields a scalar dataspace; prefer
    /// [`Self::scalar_numeric`] for that case.
    pub fn array_numeric(
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        data: Vec<u8>,
    ) -> Self {
        debug_assert_eq!(
            Some(data.len() as u64),
            super::dataspace::element_count(dims)
                .and_then(|n| n.checked_mul(datatype.element_size() as u64)),
            "array_numeric data length must equal product(dims) * element_size"
        );
        Self {
            name: name.to_string(),
            cset: 0,
            datatype,
            dataspace: DataspaceMessage::simple(dims),
            data,
        }
    }

    /// Encode the attribute message into a byte vector.
    ///
    /// The result is the raw payload for an object header message of type
    /// 0x0C (MSG_ATTRIBUTE). It does NOT include the object header message
    /// envelope (type, size, flags bytes); that is handled by the caller.
    pub fn encode(&self, ctx: &FormatContext) -> Vec<u8> {
        self.encode_at(ctx, LibverBound::Earliest)
    }

    /// Encode the attribute message for a file whose low libver bound is
    /// `libver`, which the datatype message inside it follows.
    pub fn encode_at(&self, ctx: &FormatContext, libver: LibverBound) -> Vec<u8> {
        self.encode_for(ctx, libver, crate::format::ObjectFormat::Modern)
    }

    /// Encode the attribute message at the version a file of this `format`
    /// calls for, with the datatype inside it at `libver`.
    pub fn encode_for(
        &self,
        ctx: &FormatContext,
        libver: LibverBound,
        format: crate::format::ObjectFormat,
    ) -> Vec<u8> {
        let encoded_dt = self.datatype.encode_at(ctx, libver);
        let encoded_ds = self.dataspace.encode_for(ctx, format);
        self.encode_with_fields(format, 0x00, &encoded_dt, &encoded_ds)
            .body
    }

    /// The body with its datatype and dataspace fields supplied.
    ///
    /// `H5O__attr_encode` writes each of the two through its message class's
    /// encoder, which is the *shared* encoder when that piece is a shared
    /// message — the field then holds a `H5O_shared_t` and the attribute's own
    /// flags byte says so (`H5O_ATTR_FLAG_TYPE_SHARED` /
    /// `H5O_ATTR_FLAG_SPACE_SHARED`, H5Oattr.c:358-359). Whichever it is, the
    /// size fields record what is actually stored, so the caller supplies the
    /// bytes and the matching flag bits and this lays the message out around
    /// them, at the version `H5A__set_version` gives those flags in a file of
    /// this `format`.
    pub fn encode_with_fields(
        &self,
        format: crate::format::ObjectFormat,
        flags: u8,
        datatype: &[u8],
        dataspace: &[u8],
    ) -> EncodedAttribute {
        let version = self.version(format, flags != 0);
        // Version 1 pads the name, datatype and dataspace to eight bytes each
        // (`H5O_ALIGN_OLD`), while its size fields keep the unpadded lengths.
        let pad = |buf: &mut Vec<u8>| {
            if version == 1 {
                buf.resize((buf.len() + 7) & !7, 0);
            }
        };
        let name_bytes = self.name.as_bytes();
        let name_size = name_bytes.len() + 1;
        let mut buf =
            Vec::with_capacity(33 + name_size + datatype.len() + dataspace.len() + self.data.len());
        buf.push(version);
        buf.push(flags);
        buf.extend_from_slice(&(name_size as u16).to_le_bytes());
        buf.extend_from_slice(&(datatype.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(dataspace.len() as u16).to_le_bytes());
        if version >= 3 {
            buf.push(self.cset);
        }
        buf.extend_from_slice(name_bytes);
        buf.push(0x00);
        pad(&mut buf);
        let datatype_at = buf.len();
        buf.extend_from_slice(datatype);
        pad(&mut buf);
        let dataspace_at = buf.len();
        buf.extend_from_slice(dataspace);
        pad(&mut buf);
        buf.extend_from_slice(&self.data);
        EncodedAttribute {
            body: buf,
            datatype_at,
            dataspace_at,
        }
    }

    /// `H5A__set_version`: a name that is not ASCII needs version 3 for its
    /// character set, a shared field version 2 for its flag.
    fn version(&self, format: crate::format::ObjectFormat, shared: bool) -> u8 {
        let needed = match (self.cset, shared) {
            (0, false) => 1,
            (0, true) => 2,
            _ => 3,
        };
        needed.max(format.attribute_version())
    }

    pub(crate) fn encode_named_type(
        &self,
        ctx: &FormatContext,
        format: crate::format::ObjectFormat,
        pointer: &[u8],
    ) -> Vec<u8> {
        let dataspace = self.dataspace.encode_for(ctx, format);
        self.encode_with_fields(format, ATTR_FLAG_TYPE_SHARED, pointer, &dataspace)
            .body
    }

    /// Decode an attribute message from a byte buffer.
    ///
    /// Supports versions 1, 2, and 3:
    /// - v1: 8-byte header, each field padded to 8-byte alignment
    /// - v2: 8-byte header, no alignment padding
    /// - v3: 9-byte header (adds charset byte), no alignment padding
    ///
    /// Its datatype decodes as one outside an object header does; see
    /// [`DatatypeMessage::decode`].
    pub fn decode(buf: &[u8], ctx: &FormatContext) -> FormatResult<(Self, usize)> {
        Self::decode_in(buf, ctx, true)
    }

    /// [`decode`](Self::decode), its datatype decoded as
    /// [`DatatypeMessage::decode_in`] does with `relaxed`.
    pub(crate) fn decode_in(
        buf: &[u8],
        ctx: &FormatContext,
        relaxed: bool,
    ) -> FormatResult<(Self, usize)> {
        let AttributeHeader {
            name,
            cset,
            flags,
            datatype_size,
            dataspace_size,
            align,
            mut pos,
        } = AttributeHeader::decode(buf)?;

        // A field stored shared is a reference, which a body decode would
        // read as a datatype or dataspace of its own. Resolving it needs the
        // file it points into; an attribute read out of a file has been
        // resolved before it gets here (`decode_attribute`).
        if flags & (ATTR_FLAG_TYPE_SHARED | ATTR_FLAG_SPACE_SHARED) != 0 {
            let what = if flags & ATTR_FLAG_TYPE_SHARED != 0 {
                "datatype"
            } else {
                "dataspace"
            };
            return Err(FormatError::UnsupportedFeature(format!(
                "attribute whose {what} is a shared-message reference"
            )));
        }

        // Datatype
        let needed = pos + datatype_size;
        if buf.len() < needed {
            return Err(FormatError::BufferTooShort {
                needed,
                available: buf.len(),
            });
        }
        let (datatype, _) = DatatypeMessage::decode_in(&buf[pos..pos + datatype_size], || {
            Ok::<_, FormatError>(relaxed)
        })?;
        pos += datatype_size;
        if align > 1 {
            pos = (pos + align - 1) & !(align - 1);
        }

        // Dataspace
        let needed = pos + dataspace_size;
        if buf.len() < needed {
            return Err(FormatError::BufferTooShort {
                needed,
                available: buf.len(),
            });
        }
        let (dataspace, _) = DataspaceMessage::decode(&buf[pos..pos + dataspace_size], ctx)?;
        pos += dataspace_size;
        if align > 1 {
            pos = (pos + align - 1) & !(align - 1);
        }

        // Data: remaining bytes = datatype.element_size() * number_of_elements
        let data_size = crate::format::bytes::to_usize(
            dataspace
                .extent_npoints()
                .saturating_mul(datatype.element_size() as u64),
        )?;
        let needed = pos.saturating_add(data_size);
        if buf.len() < needed {
            return Err(FormatError::BufferTooShort {
                needed,
                available: buf.len(),
            });
        }
        let data = buf[pos..pos + data_size].to_vec();
        pos += data_size;

        Ok((
            Self {
                name,
                cset,
                datatype,
                dataspace,
                data,
            },
            pos,
        ))
    }
}

/// The part of an attribute message that identifies it: the envelope and the
/// name, both of which sit ahead of the datatype.
///
/// Split out because that ordering is what makes an undecodable attribute
/// nameable — see [`AttributeEntry::parse`].
struct AttributeHeader {
    name: String,
    cset: u8,
    /// `H5O_ATTR_FLAG_*`; 0 before version 2, which has no flags.
    flags: u8,
    datatype_size: usize,
    dataspace_size: usize,
    /// Field alignment: 8 for version 1, 1 for versions 2 and 3.
    align: usize,
    /// Offset just past the (aligned) name, where the datatype begins.
    pos: usize,
}

impl AttributeHeader {
    fn decode(buf: &[u8]) -> FormatResult<Self> {
        if buf.len() < 8 {
            return Err(FormatError::BufferTooShort {
                needed: 8,
                available: buf.len(),
            });
        }

        let version = buf[0];
        if !(1..=ATTR_VERSION).contains(&version) {
            return Err(FormatError::InvalidVersion(version));
        }

        // Byte 1 holds the flags from version 2 on and is unused before
        // (H5Oattr.c:153-161 at eeba6ab8).
        let flags = if version >= 2 { buf[1] } else { 0 };
        if flags & !(ATTR_FLAG_TYPE_SHARED | ATTR_FLAG_SPACE_SHARED) != 0 {
            return Err(FormatError::InvalidData(format!(
                "unknown flag {flags:#04x} for attribute message"
            )));
        }
        let name_size = u16::from_le_bytes([buf[2], buf[3]]) as usize;
        let datatype_size = u16::from_le_bytes([buf[4], buf[5]]) as usize;
        let dataspace_size = u16::from_le_bytes([buf[6], buf[7]]) as usize;

        let mut pos = if version >= 3 {
            // v3 has charset byte at offset 8
            9
        } else {
            // v1, v2: no charset byte
            8
        };

        // v1 pads each field to 8-byte alignment
        let align = if version == 1 { 8 } else { 1 };

        // Name
        let needed = pos + name_size;
        if buf.len() < needed {
            return Err(FormatError::BufferTooShort {
                needed,
                available: buf.len(),
            });
        }
        // The length counts a terminator libhdf5 never reads; the bytes before
        // it are the name, and hold no NUL (H5Oattr.c:186-191). A length of 1
        // names "" as 1.14.6 reads it; eeba6ab8 and 2.0 refuse it (:171-172).
        let name_bytes = name_size
            .checked_sub(1)
            .map(|len| &buf[pos..pos + len])
            .filter(|name| !name.contains(&0))
            .ok_or_else(|| {
                FormatError::InvalidData(
                    "attribute name has different length than stored length".into(),
                )
            })?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        let cset = if version >= 3 { buf[8] } else { 0 };
        pos += name_size;
        // v1 alignment
        if align > 1 {
            pos = (pos + align - 1) & !(align - 1);
        }

        Ok(Self {
            name,
            cset,
            flags,
            datatype_size,
            dataspace_size,
            align,
            pos,
        })
    }
}

/// One attribute as an object header holds it: the message, plus the creation
/// index the file records for it.
///
/// [`AttributeMessage::decode`] fails on a payload this crate cannot model —
/// an object-reference datatype, say — but the name sits ahead of the datatype
/// in the message, so such an attribute is still identifiable. Carrying the
/// unreadable case in the same list is what lets a listing answer "this object
/// has an attribute named X that I cannot read" instead of answering as though
/// X were not there.
///
/// The creation index is a property of the attribute, exactly as its name is —
/// `H5A_shared_t::crt_idx`, stored in the object header message envelope when
/// the set is compact and in the index records when it is dense. Keeping it
/// here is what stops a rewrite from re-deriving it from the position an
/// attribute happens to occupy in a list: a dense set is read back in name-hash
/// order, so a position-derived index re-stamps the whole set with the order
/// the hash walk took.
#[derive(Debug, Clone)]
pub struct AttributeEntry {
    body: AttributeBody,
    /// The index this attribute was created with, when its object tracks
    /// creation order. `None` when the object does not, which is what
    /// `H5O_MAX_CRT_ORDER_IDX` says on disk.
    creation_index: Option<u16>,
    /// Whether the value is one read from a file, which goes on naming the
    /// value's heap objects until the attribute's header is written again.
    in_file: bool,
}

/// Two attributes are the same wherever their values came from.
impl PartialEq for AttributeEntry {
    fn eq(&self, other: &Self) -> bool {
        self.body == other.body && self.creation_index == other.creation_index
    }
}

/// The message an [`AttributeEntry`] carries, decoded or not.
#[derive(Debug, Clone, PartialEq)]
enum AttributeBody {
    /// Decoded, and usable through the typed accessors. `named_type` is the
    /// header address of the committed datatype the stored type field
    /// pointed to, as read; the message holds that type's content.
    Readable {
        message: AttributeMessage,
        named_type: Option<u64>,
    },
    /// Named, with the reason it could not be decoded and the message payload
    /// verbatim — so a header rewrite puts back exactly what it read rather
    /// than dropping what it could not model.
    Unreadable {
        name: String,
        raw: Vec<u8>,
        reason: String,
    },
}

impl AttributeEntry {
    /// Parse one attribute message. The entry carries no creation index —
    /// only the envelope or index record it came out of knows one, so the
    /// caller that has it attaches it with
    /// [`with_creation_index`](Self::with_creation_index).
    ///
    /// A payload libhdf5 reads but this crate does not model
    /// ([`FormatError::UnsupportedFeature`]) is named, never an absence. A
    /// payload libhdf5 refuses is an error, as `H5O__attr_decode` fails the
    /// whole message on it.
    pub fn parse(buf: &[u8], ctx: &FormatContext) -> FormatResult<Self> {
        Self::parse_named(buf, ctx, None, true)
    }

    /// [`parse`](Self::parse) for a body whose type field was a pointer to
    /// the committed datatype at `named_type`, now replaced by its content,
    /// its datatype decoded as [`AttributeMessage::decode_in`] does.
    pub(crate) fn parse_named(
        buf: &[u8],
        ctx: &FormatContext,
        named_type: Option<u64>,
        relaxed: bool,
    ) -> FormatResult<Self> {
        let body = match AttributeMessage::decode_in(buf, ctx, relaxed) {
            Ok((message, _)) => AttributeBody::Readable {
                message,
                named_type,
            },
            Err(unmodelled @ FormatError::UnsupportedFeature(_)) => {
                let header = AttributeHeader::decode(buf)?;
                AttributeBody::Unreadable {
                    name: header.name,
                    raw: buf.to_vec(),
                    reason: unmodelled.to_string(),
                }
            }
            Err(malformed) => return Err(malformed),
        };
        Ok(Self {
            body,
            creation_index: None,
            in_file: true,
        })
    }

    /// `raw` is what a header rewrite puts back.
    pub(crate) fn unreadable(name: String, raw: Vec<u8>, reason: String) -> Self {
        Self {
            body: AttributeBody::Unreadable { name, raw, reason },
            creation_index: None,
            in_file: false,
        }
    }

    /// This entry with `creation_index` attached.
    pub fn with_creation_index(mut self, creation_index: Option<u16>) -> Self {
        self.creation_index = creation_index;
        self
    }

    /// Attach `creation_index` in place.
    pub fn set_creation_index(&mut self, creation_index: Option<u16>) {
        self.creation_index = creation_index;
    }

    /// The index this attribute was created with, or `None` when its object
    /// does not track creation order.
    pub fn creation_index(&self) -> Option<u16> {
        self.creation_index
    }

    /// The attribute's name, whether or not its payload decoded.
    pub fn name(&self) -> &str {
        match &self.body {
            AttributeBody::Readable { message, .. } => &message.name,
            AttributeBody::Unreadable { name, .. } => name,
        }
    }

    /// The decoded message, or the reason there is none — exactly one of the
    /// two, so a caller reporting the failure never needs a branch for an
    /// attribute that is neither.
    pub fn decoded(&self) -> Result<&AttributeMessage, &str> {
        match &self.body {
            AttributeBody::Readable { message, .. } => Ok(message),
            AttributeBody::Unreadable { reason, .. } => Err(reason),
        }
    }

    pub(crate) fn named_type(&self) -> Option<u64> {
        match &self.body {
            AttributeBody::Readable { named_type, .. } => *named_type,
            AttributeBody::Unreadable { .. } => None,
        }
    }

    /// The decoded message, or `None` when only the name is known.
    pub fn readable(&self) -> Option<&AttributeMessage> {
        self.decoded().ok()
    }

    /// Put `data` in place of a decoded attribute's value, returning the one
    /// it held; `None`, and nothing changed, for one that did not decode.
    pub(crate) fn replace_value(&mut self, data: Vec<u8>) -> Option<Vec<u8>> {
        match &mut self.body {
            AttributeBody::Readable { message, .. } => {
                self.in_file = false;
                Some(std::mem::replace(&mut message.data, data))
            }
            AttributeBody::Unreadable { .. } => None,
        }
    }

    /// Whether the file names the heap objects of this value.
    pub(crate) fn in_file(&self) -> bool {
        self.in_file
    }

    /// Why this attribute cannot be read, or `None` when it can be.
    pub fn unreadable_reason(&self) -> Option<&str> {
        self.decoded().err()
    }

    /// The message payload to write back into an object header.
    ///
    /// An unreadable attribute returns the bytes it was read from: re-encoding
    /// is impossible without a decoded form, and dropping it would delete an
    /// attribute the caller never asked to change.
    pub fn encode(&self, ctx: &FormatContext) -> Vec<u8> {
        self.encode_at(ctx, LibverBound::Earliest)
    }

    /// The same, for a file whose low libver bound is `libver`: the datatype
    /// message inside a readable attribute follows it. An unreadable one is
    /// bytes, and bytes have no version to choose.
    pub fn encode_at(&self, ctx: &FormatContext, libver: LibverBound) -> Vec<u8> {
        self.encode_for(ctx, libver, crate::format::ObjectFormat::Modern)
    }

    /// The same, at the message version `format` calls for.
    pub fn encode_for(
        &self,
        ctx: &FormatContext,
        libver: LibverBound,
        format: crate::format::ObjectFormat,
    ) -> Vec<u8> {
        match &self.body {
            AttributeBody::Readable { message, .. } => message.encode_for(ctx, libver, format),
            AttributeBody::Unreadable { raw, .. } => raw.clone(),
        }
    }
}

impl From<AttributeMessage> for AttributeEntry {
    fn from(attr: AttributeMessage) -> Self {
        Self {
            body: AttributeBody::Readable {
                message: attr,
                named_type: None,
            },
            creation_index: None,
            in_file: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> FormatContext {
        FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        }
    }

    /// A datatype stored as a reference cannot be followed without the file,
    /// but the name ahead of it still decodes, so the attribute is named.
    #[test]
    fn parse_names_an_attribute_whose_type_is_a_reference() {
        let msg =
            AttributeMessage::scalar_numeric("a", DatatypeMessage::i32_type(), vec![7, 0, 0, 0]);
        let pointer = crate::format::sohm::SharedMessagePointer::encode_committed(0x400, &ctx());
        let body = msg.encode_named_type(&ctx(), crate::format::ObjectFormat::Modern, &pointer);
        assert_eq!(body[1], ATTR_FLAG_TYPE_SHARED);
        let entry = AttributeEntry::parse(&body, &ctx()).unwrap();
        assert_eq!(entry.name(), "a");
        let reason = entry.unreadable_reason().unwrap();
        assert!(reason.contains("shared-message reference"), "{reason}");
    }

    #[test]
    fn scalar_string_roundtrip() {
        let msg = AttributeMessage::scalar_string("my_attr", "hello");
        let encoded = msg.encode(&ctx());
        let (decoded, consumed) = AttributeMessage::decode(&encoded, &ctx()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.name, "my_attr");
        assert_eq!(decoded.data, b"hello\0");
        assert_eq!(decoded, msg);
    }

    #[test]
    fn scalar_string_empty() {
        let msg = AttributeMessage::scalar_string("empty", "");
        let encoded = msg.encode(&ctx());
        let (decoded, consumed) = AttributeMessage::decode(&encoded, &ctx()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.name, "empty");
        assert_eq!(decoded.data, b"\0");
        assert_eq!(decoded, msg);
    }

    #[test]
    fn version_is_three() {
        let msg = AttributeMessage::scalar_string("test", "val");
        let encoded = msg.encode(&ctx());
        assert_eq!(encoded[0], 3);
    }

    #[test]
    fn decode_buffer_too_short() {
        let buf = [0u8; 4];
        let err = AttributeMessage::decode(&buf, &ctx()).unwrap_err();
        match err {
            FormatError::BufferTooShort { .. } => {}
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn decode_bad_version() {
        let msg = AttributeMessage::scalar_string("x", "y");
        let mut encoded = msg.encode(&ctx());
        encoded[0] = 0; // invalid version
        let err = AttributeMessage::decode(&encoded, &ctx()).unwrap_err();
        match err {
            FormatError::InvalidVersion(0) => {}
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn array_numeric_1d_roundtrip() {
        use crate::format::messages::datatype::DatatypeMessage;
        // Three int32 values, 1-D array attribute (NDArrayDimOffset-style).
        let vals: [i32; 3] = [10, -20, 30];
        let mut data = Vec::new();
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let msg = AttributeMessage::array_numeric(
            "dim_offset",
            DatatypeMessage::i32_type(),
            &[3],
            data.clone(),
        );
        assert_eq!(msg.dataspace.dims, vec![3]);
        let encoded = msg.encode(&ctx());
        let (decoded, consumed) = AttributeMessage::decode(&encoded, &ctx()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.name, "dim_offset");
        assert_eq!(decoded.dataspace.dims, vec![3]);
        assert_eq!(decoded.data, data);
        // The attribute's dataspace comes back naming the maximum dimensions
        // a simple extent is always written with, which `array_numeric` left
        // to the encoder to fill in.
        assert_eq!(decoded.dataspace.max_dims, Some(vec![3]));
        assert_eq!(decoded.datatype, msg.datatype);
        assert_eq!(decoded.dataspace.class, msg.dataspace.class);
    }

    #[test]
    fn scalar_string_utf8_content() {
        let msg = AttributeMessage::scalar_string("desc", "caf\u{00e9}");
        let encoded = msg.encode(&ctx());
        let (decoded, _) = AttributeMessage::decode(&encoded, &ctx()).unwrap();
        assert_eq!(decoded.name, "desc");
        // "caf\u{e9}" is 5 bytes in UTF-8 + null = 6
        assert_eq!(decoded.data.len(), 6);
        assert_eq!(&decoded.data[..5], "caf\u{00e9}".as_bytes());
        assert_eq!(decoded.data[5], 0);
    }

    /// The 48 bytes libhdf5 1.14.6 wrote for `f.attrs["ra"] = 42` on the root
    /// group of a default (superblock-0) file. Version 1 pads the name, the
    /// datatype and the dataspace each out to eight bytes while the size
    /// fields keep the unpadded lengths, so the byte comparison is the only
    /// thing that catches a padding rule applied in the wrong place.
    #[test]
    fn a_legacy_attribute_matches_the_bytes_libhdf5_wrote() {
        let ctx = FormatContext::default_v3();
        let attr = AttributeMessage::scalar_numeric(
            "ra",
            DatatypeMessage::i64_type(),
            42i64.to_le_bytes().to_vec(),
        );
        let buf = attr.encode_for(
            &ctx,
            LibverBound::Earliest,
            crate::format::ObjectFormat::Legacy,
        );
        assert_eq!(
            buf,
            vec![
                0x01, 0x00, 0x03, 0x00, 0x0c, 0x00, 0x08, 0x00, 0x72, 0x61, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x10, 0x08, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2a, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            ]
        );
        let (back, consumed) = AttributeMessage::decode(&buf, &ctx).unwrap();
        assert_eq!(consumed, buf.len());
        assert_eq!(back.name, "ra");
        assert_eq!(back.data, 42i64.to_le_bytes().to_vec());
    }

    /// The bytes libhdf5 1.14.6 wrote for a UTF-8 named scalar `i32` attribute
    /// in a superblock-0 file: version 3 with the character set, around a
    /// version-1 dataspace.
    #[test]
    fn a_utf8_name_keeps_version_3_in_a_legacy_header() {
        let ctx = FormatContext::default_v3();
        let attr = AttributeMessage {
            cset: 1,
            ..AttributeMessage::scalar_numeric("u", DatatypeMessage::i32_type(), vec![7, 0, 0, 0])
        };
        let buf = attr.encode_for(
            &ctx,
            LibverBound::Earliest,
            crate::format::ObjectFormat::Legacy,
        );
        assert_eq!(
            buf,
            vec![
                0x03, 0x00, 0x02, 0x00, 0x0c, 0x00, 0x08, 0x00, 0x01, 0x75, 0x00, 0x10, 0x08, 0x00,
                0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00,
            ]
        );
        assert_eq!(AttributeMessage::decode(&buf, &ctx).unwrap().0, attr);
    }

    /// A name whose padded length differs from the datatype's, so a decoder
    /// that pads one field and not the other lands mid-value.
    #[test]
    fn a_legacy_attribute_round_trips_at_every_field_padding() {
        let ctx = FormatContext::default_v3();
        for name in ["a", "ab", "abcdefg", "abcdefgh", "abcdefghi"] {
            let attr = AttributeMessage::array_numeric(
                name,
                DatatypeMessage::i32_type(),
                &[3],
                vec![1u8, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0],
            );
            let buf = attr.encode_for(
                &ctx,
                LibverBound::Earliest,
                crate::format::ObjectFormat::Legacy,
            );
            assert_eq!(buf[0], 1, "{name}");
            let (back, consumed) = AttributeMessage::decode(&buf, &ctx).unwrap();
            assert_eq!(consumed, buf.len(), "{name}");
            assert_eq!(back.name, name);
            assert_eq!(back.data, attr.data, "{name}");
            assert_eq!(back.dataspace.dims, vec![3], "{name}");
        }
    }
}
