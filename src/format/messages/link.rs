//! Link message (type 0x06) — encodes a single link within a group.
//!
//! Binary layout (version 1):
//!   Byte 0: version = 1
//!   Byte 1: flags
//!     bits 0-1: size of name-length field (0=1B, 1=2B, 2=4B, 3=8B)
//!     bit 2:    creation order present
//!     bit 3:    link type present
//!     bit 4:    charset field present
//!   [if bit 3]: link_type u8 (0=hard, 1=soft, 64+=external)
//!   [if bit 2]: creation_order i64 LE
//!   [if bit 4]: charset u8 (0=ASCII, 1=UTF-8)
//!   name_length: 1/2/4/8 bytes per bits 0-1
//!   name:        name_length bytes (UTF-8)
//!   [hard link]:  address (sizeof_addr bytes)
//!   [soft link]:  target_length u16 LE + target string
//!   [ud link]:    udata_length u16 LE + udata bytes
//!
//! The external link is the one user-defined link class libhdf5 ships
//! (`H5L_TYPE_EXTERNAL` = 64). Its udata is a version/flags byte followed by
//! the NUL-terminated target file name and the NUL-terminated object path
//! within that file (`H5Lexternal.c`).

use crate::format::bytes::read_le_uint as read_uint;
use crate::format::{FormatContext, FormatError, FormatResult};

const VERSION: u8 = 1;

const FLAG_NAME_LEN_MASK: u8 = 0x03;
const FLAG_CREATION_ORDER: u8 = 0x04;
const FLAG_LINK_TYPE: u8 = 0x08;
const FLAG_CHARSET: u8 = 0x10;

const LINK_TYPE_HARD: u8 = 0;
const LINK_TYPE_SOFT: u8 = 1;
/// `H5L_TYPE_EXTERNAL` — also `H5L_TYPE_UD_MIN`, the bottom of the
/// user-defined link range (64..=255).
pub(crate) const LINK_TYPE_EXTERNAL: u8 = 64;

/// Version nibble of the external-link udata (`H5L_EXT_VERSION`).
const EXT_VERSION: u8 = 0;
/// The flag bits an external-link value may set (`H5L_EXT_FLAGS_ALL`).
const EXT_FLAGS_ALL: u8 = 0;

/// The character set a link name is stored in — `H5T_cset_t` narrowed to the
/// two values `H5O__link_decode` accepts (`lnk->cset < H5T_CSET_ASCII ||
/// lnk->cset > H5T_CSET_UTF8` is a hard error there, so a third value is not
/// a link message at all).
///
/// It is a property of the *link*, not of the name bytes: it comes from the
/// link creation property list (`H5Pset_char_encoding`), and libhdf5 happily
/// stores a name with high bytes under `Ascii` when that is what the property
/// list said. It is also the axis that decides a group's storage — see
/// [`LinkMessage::fits_symbol_table`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CharacterSet {
    /// `H5T_CSET_ASCII`, and `H5F_DEFAULT_CSET`: the value a link carries
    /// when the message has no character set field.
    #[default]
    Ascii,
    /// `H5T_CSET_UTF8`.
    Utf8,
}

impl CharacterSet {
    /// The character set h5py picks for a name it is given as `str`: ASCII
    /// when `name.encode('ascii')` succeeds, UTF-8 when it raises
    /// (`CommonStateObject._e`). A Rust `&str` is the same input, so this is
    /// the rule for every link this crate creates.
    pub fn for_name(name: &str) -> Self {
        if name.is_ascii() {
            Self::Ascii
        } else {
            Self::Utf8
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::Ascii => 0,
            Self::Utf8 => 1,
        }
    }

    fn from_code(code: u8) -> FormatResult<Self> {
        match code {
            0 => Ok(Self::Ascii),
            1 => Ok(Self::Utf8),
            other => Err(FormatError::InvalidData(format!(
                "link name character set {other} is neither ASCII nor UTF-8"
            ))),
        }
    }
}

/// Link target discriminant.
#[derive(Debug, Clone, PartialEq)]
pub enum LinkTarget {
    /// Hard link — points to an object header at `address`.
    Hard { address: u64 },
    /// Soft link — points to a path string, resolved at traversal time.
    Soft { target: String },
    /// External link — points to `path` inside the file named `file`.
    External { file: String, path: String },
    /// A user-defined link whose value is kept verbatim: any class 65..=255,
    /// which libhdf5 needs a registered link class to interpret, and an
    /// external link whose value `H5Lunpack_elink_val` refuses, which libhdf5
    /// also keeps until the link is followed. Either way the link still has a
    /// name and still belongs in a listing.
    UserDefined { link_type: u8, udata: Vec<u8> },
}

impl LinkTarget {
    /// Why `H5G_link_to_info` cannot build this link's info, which every
    /// listing of its group builds for each link. Only an external link
    /// whose value `H5L__extern_query` refuses has none; a class with no
    /// registered handler is asked no query and reports a value size of 0.
    pub(crate) fn info_error(&self) -> Option<&'static str> {
        match self {
            Self::UserDefined {
                link_type: LINK_TYPE_EXTERNAL,
                udata,
            } => external_query(udata).err(),
            _ => None,
        }
    }
}

/// Link message payload.
#[derive(Debug, Clone, PartialEq)]
pub struct LinkMessage {
    pub name: String,
    pub target: LinkTarget,
    /// Creation order within the parent group, present only when the group
    /// tracks it (`H5O_LINK_STORE_CORDER`). `H5G_obj_insert` stamps it from
    /// the Link Info message's running maximum.
    pub creation_order: Option<i64>,
    /// Character set of `name` (`H5O_LINK_STORE_NAME_CSET`).
    pub cset: CharacterSet,
}

impl LinkMessage {
    /// Create a hard link.
    pub fn hard(name: &str, address: u64) -> Self {
        Self {
            name: name.to_string(),
            target: LinkTarget::Hard { address },
            creation_order: None,
            cset: CharacterSet::for_name(name),
        }
    }

    /// Create a soft link.
    pub fn soft(name: &str, target: &str) -> Self {
        Self {
            name: name.to_string(),
            target: LinkTarget::Soft {
                target: target.to_string(),
            },
            creation_order: None,
            cset: CharacterSet::for_name(name),
        }
    }

    /// Create an external link to `path` inside `file`.
    pub fn external(name: &str, file: &str, path: &str) -> Self {
        Self {
            name: name.to_string(),
            target: LinkTarget::External {
                file: file.to_string(),
                path: path.to_string(),
            },
            creation_order: None,
            cset: CharacterSet::for_name(name),
        }
    }

    /// The same link, stamped with its creation order.
    pub fn with_creation_order(mut self, corder: i64) -> Self {
        self.creation_order = Some(corder);
        self
    }

    /// Restamp the creation order inside an already-encoded link message,
    /// touching no other byte. `false` when the message carries no creation
    /// order field, as a link from a group that does not track it does not.
    pub fn restamp_encoded_creation_order(encoded: &mut [u8], corder: i64) -> bool {
        if encoded.len() < 2 || encoded[0] != VERSION || encoded[1] & FLAG_CREATION_ORDER == 0 {
            return false;
        }
        let at = 2 + usize::from(encoded[1] & FLAG_LINK_TYPE != 0);
        let Some(field) = encoded.get_mut(at..at + 8) else {
            return false;
        };
        field.copy_from_slice(&corder.to_le_bytes());
        true
    }

    /// The same link, stamped with a character set the name does not imply.
    ///
    /// The one producer that needs it is the symbol table: an entry carries no
    /// character set field, so `H5G__ent_to_link` gives every link it builds
    /// `H5F_DEFAULT_CSET` (H5Gent.c:372) whatever the name's bytes are. A
    /// group libhdf5 wrote can therefore hold a high-byte name under `Ascii`,
    /// and re-deriving the set from the name would convert that group out of
    /// its symbol table on a rewrite.
    pub fn with_cset(mut self, cset: CharacterSet) -> Self {
        self.cset = cset;
        self
    }

    /// Whether a version-1 symbol table entry can express this link.
    ///
    /// `H5G_obj_insert` asks it as one condition with two halves
    /// (`obj_lnk->cset != H5T_CSET_ASCII || obj_lnk->type >
    /// H5L_TYPE_BUILTIN_MAX`, H5Gobj.c:514), and converts the whole group to
    /// link messages the moment either holds.
    ///
    /// The entry has three cache types — nothing cached, an object header
    /// address with the target group's own symbol table beside it, and a soft
    /// link's offset into the local heap — and no room for a fourth, so the
    /// user-defined classes, `H5L_TYPE_EXTERNAL` among them, exist only as
    /// link messages. It has no character set field either, so a link whose
    /// set is not the file default cannot be stored in one without losing it.
    pub fn fits_symbol_table(&self) -> bool {
        self.cset == CharacterSet::Ascii
            && matches!(
                self.target,
                LinkTarget::Hard { .. } | LinkTarget::Soft { .. }
            )
    }

    // ------------------------------------------------------------------ encode

    pub fn encode(&self, ctx: &FormatContext) -> Vec<u8> {
        encode_link(
            self.name.as_bytes(),
            Ok(&self.target),
            self.creation_order,
            self.cset,
            ctx,
        )
    }

    // ------------------------------------------------------------------ decode

    pub fn decode(buf: &[u8], ctx: &FormatContext) -> FormatResult<(Self, usize)> {
        let (link, used) = decode_link(buf, ctx)?;
        let link = link.utf8().map_err(|NotUtf8(link)| {
            FormatError::InvalidData(match (std::str::from_utf8(&link.name), link.target) {
                (Err(e), _) => format!("invalid UTF-8 link name: {e}"),
                (Ok(_), target) => format!(
                    "invalid UTF-8 soft link target: {}",
                    std::str::from_utf8(&target.unwrap_err()).unwrap_err()
                ),
            })
        })?;
        Ok((link, used))
    }
}

/// A link as its group stores it (`H5O_link_t`), its name and a soft link's
/// value as the bytes they are: libhdf5 lists, compares and follows both so
/// (`H5O__link_decode`, `H5G__ent_to_link`), while this crate names a link
/// only in UTF-8 ([`StoredLink::utf8`]).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StoredLink {
    pub(crate) name: Vec<u8>,
    /// A soft link's value as its bytes when they are not UTF-8.
    pub(crate) target: Result<LinkTarget, Vec<u8>>,
    pub(crate) creation_order: Option<i64>,
    pub(crate) cset: CharacterSet,
}

impl StoredLink {
    /// The link a symbol table entry stands for, which has no creation order
    /// and the file default character set (`H5G__ent_to_link`, H5Gent.c:372
    /// at eeba6ab8).
    pub(crate) fn entry(name: Vec<u8>, target: Result<LinkTarget, Vec<u8>>) -> Self {
        Self {
            name,
            target,
            creation_order: None,
            cset: CharacterSet::Ascii,
        }
    }

    /// The link as this crate names it, when its name and value are UTF-8.
    pub(crate) fn utf8(self) -> Result<LinkMessage, NotUtf8> {
        let name = match String::from_utf8(self.name) {
            Ok(name) => name,
            Err(e) => {
                return Err(NotUtf8(Self {
                    name: e.into_bytes(),
                    ..self
                }))
            }
        };
        match self.target {
            Ok(target) => Ok(LinkMessage {
                name,
                target,
                creation_order: self.creation_order,
                cset: self.cset,
            }),
            Err(value) => Err(NotUtf8(Self {
                name: name.into_bytes(),
                target: Err(value),
                ..self
            })),
        }
    }

    /// Why this crate cannot name the link, when it cannot.
    pub(crate) fn not_utf8(&self) -> Option<String> {
        match (std::str::from_utf8(&self.name), &self.target) {
            (Err(_), _) => Some(format!(
                "the link '{}' has a name that is not UTF-8",
                self.name.escape_ascii()
            )),
            (Ok(name), Err(_)) => Some(format!(
                "the soft link '{name}' has a value that is not UTF-8"
            )),
            (Ok(_), Ok(_)) => None,
        }
    }

    /// The object header the link names, when it is a hard link.
    pub(crate) fn hard(&self) -> Option<u64> {
        match self.target {
            Ok(LinkTarget::Hard { address }) => Some(address),
            _ => None,
        }
    }

    pub(crate) fn encode(&self, ctx: &FormatContext) -> Vec<u8> {
        encode_link(
            &self.name,
            self.target.as_ref().map_err(Vec::as_slice),
            self.creation_order,
            self.cset,
            ctx,
        )
    }
}

impl From<LinkMessage> for StoredLink {
    fn from(link: LinkMessage) -> Self {
        Self {
            name: link.name.into_bytes(),
            target: Ok(link.target),
            creation_order: link.creation_order,
            cset: link.cset,
        }
    }
}

/// A soft link's value as [`StoredLink`] holds it.
pub(crate) fn soft_target(value: Vec<u8>) -> Result<LinkTarget, Vec<u8>> {
    String::from_utf8(value)
        .map(|target| LinkTarget::Soft { target })
        .map_err(std::string::FromUtf8Error::into_bytes)
}

/// A link whose name, or soft link value, is not UTF-8, which this crate
/// cannot name.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NotUtf8(StoredLink);

impl NotUtf8 {
    /// Why this crate cannot present the link.
    pub(crate) fn why(&self) -> String {
        self.0
            .not_utf8()
            .expect("only StoredLink::utf8 makes one, of a link it cannot name")
    }

    /// The name's bytes, which a lookup compares.
    pub(crate) fn name(&self) -> &[u8] {
        &self.0.name
    }

    /// The object header the link names, when it is a hard link.
    pub(crate) fn hard(&self) -> Option<u64> {
        self.0.hard()
    }

    /// The name of a soft link whose name is UTF-8 and whose value is not,
    /// which a lookup can reach.
    pub(crate) fn soft_named(&self) -> Option<&str> {
        std::str::from_utf8(&self.0.name).ok()
    }
}

/// Decode a link message as `H5O__link_decode` does, which takes its name
/// and a soft link's value as bytes and refuses either empty (H5Olink.c:200,
/// :226 at eeba6ab8).
pub(crate) fn decode_link(buf: &[u8], ctx: &FormatContext) -> FormatResult<(StoredLink, usize)> {
    if buf.len() < 2 {
        return Err(FormatError::BufferTooShort {
            needed: 2,
            available: buf.len(),
        });
    }

    let version = buf[0];
    if version != VERSION {
        return Err(FormatError::InvalidVersion(version));
    }

    let flags = buf[1];
    let name_len_code = flags & FLAG_NAME_LEN_MASK;
    let has_creation_order = (flags & FLAG_CREATION_ORDER) != 0;
    let has_link_type = (flags & FLAG_LINK_TYPE) != 0;
    let has_charset = (flags & FLAG_CHARSET) != 0;

    let mut pos = 2;

    // link type
    let link_type = if has_link_type {
        check_len(buf, pos, 1)?;
        let lt = buf[pos];
        pos += 1;
        lt
    } else {
        LINK_TYPE_HARD // default
    };

    // creation order — an 8-byte signed integer (H5Olink.c INT64DECODE),
    // not 4.
    let creation_order = if has_creation_order {
        check_len(buf, pos, 8)?;
        let v = i64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
        pos += 8;
        Some(v)
    } else {
        None
    };

    // charset — absent means the file default, `H5T_CSET_ASCII`
    let cset = if has_charset {
        check_len(buf, pos, 1)?;
        let c = CharacterSet::from_code(buf[pos])?;
        pos += 1;
        c
    } else {
        CharacterSet::Ascii
    };

    // name length
    let name_len_size: usize = match name_len_code {
        0 => 1,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    check_len(buf, pos, name_len_size)?;
    let name_len = crate::format::bytes::to_usize(read_uint(&buf[pos..], name_len_size))?;
    pos += name_len_size;
    if name_len == 0 {
        return Err(FormatError::InvalidData(
            "a link message's name is empty".into(),
        ));
    }

    // name
    check_len(buf, pos, name_len)?;
    let name = buf[pos..pos + name_len].to_vec();
    pos += name_len;

    // target; a soft link's value that is not UTF-8 as its bytes
    let target = match link_type {
        LINK_TYPE_HARD => {
            let sa = ctx.sizeof_addr as usize;
            check_len(buf, pos, sa)?;
            let address = read_uint(&buf[pos..], sa);
            pos += sa;
            Ok(LinkTarget::Hard { address })
        }
        LINK_TYPE_SOFT => {
            check_len(buf, pos, 2)?;
            let tlen = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
            pos += 2;
            if tlen == 0 {
                return Err(FormatError::InvalidData(
                    "a soft link message's value is empty".into(),
                ));
            }
            check_len(buf, pos, tlen)?;
            let value = buf[pos..pos + tlen].to_vec();
            pos += tlen;
            soft_target(value)
        }
        // User-defined links (64..=255) all carry a u16-prefixed opaque
        // value; only the external-link class is interpreted here. A type
        // below the user-defined range is not a link libhdf5 would have
        // written (`H5O__link_decode` rejects it too).
        ud if ud >= LINK_TYPE_EXTERNAL => {
            check_len(buf, pos, 2)?;
            let ulen = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
            pos += 2;
            check_len(buf, pos, ulen)?;
            let udata = &buf[pos..pos + ulen];
            pos += ulen;
            Ok(if ud == LINK_TYPE_EXTERNAL {
                // `H5O__link_decode` refuses only a value under 3 bytes.
                match decode_external_udata(udata) {
                    Ok((file, path)) => LinkTarget::External { file, path },
                    Err(e) if udata.len() < 3 => return Err(e),
                    Err(_) => LinkTarget::UserDefined {
                        link_type: ud,
                        udata: udata.to_vec(),
                    },
                }
            } else {
                LinkTarget::UserDefined {
                    link_type: ud,
                    udata: udata.to_vec(),
                }
            })
        }
        other => {
            return Err(FormatError::InvalidData(format!(
                "unknown link type {}",
                other
            )));
        }
    };

    let link = StoredLink {
        name,
        target,
        creation_order,
        cset,
    };
    Ok((link, pos))
}

/// Encode a link message as `H5O__link_encode` does; `target` is a soft
/// link's value as bytes when it is not UTF-8.
fn encode_link(
    name_bytes: &[u8],
    target: Result<&LinkTarget, &[u8]>,
    creation_order: Option<i64>,
    cset: CharacterSet,
    ctx: &FormatContext,
) -> Vec<u8> {
    let name_len = name_bytes.len();
    let name_len_size = min_bytes_for_value(name_len as u64);
    let name_len_code = match name_len_size {
        1 => 0u8,
        2 => 1,
        4 => 2,
        _ => 3, // 8
    };

    let link_type = match target {
        Ok(LinkTarget::Hard { .. }) => LINK_TYPE_HARD,
        Ok(LinkTarget::Soft { .. }) | Err(_) => LINK_TYPE_SOFT,
        Ok(LinkTarget::External { .. }) => LINK_TYPE_EXTERNAL,
        Ok(LinkTarget::UserDefined { link_type, .. }) => *link_type,
    };

    // Every optional field is present exactly when its value is not the
    // default one the decoder assumes in its absence — `H5O__link_encode`
    // sets each flag from that test, so a hard link with an ASCII name
    // carries neither the type byte nor the character set byte.
    let mut flags: u8 = name_len_code & FLAG_NAME_LEN_MASK;
    if link_type != LINK_TYPE_HARD {
        flags |= FLAG_LINK_TYPE;
    }
    if cset != CharacterSet::Ascii {
        flags |= FLAG_CHARSET;
    }
    if creation_order.is_some() {
        flags |= FLAG_CREATION_ORDER;
    }

    let mut buf = Vec::with_capacity(32);
    buf.push(VERSION);
    buf.push(flags);

    // link type
    if flags & FLAG_LINK_TYPE != 0 {
        buf.push(link_type);
    }

    // creation order, before the charset byte (`H5O__link_encode`)
    if let Some(corder) = creation_order {
        buf.extend_from_slice(&corder.to_le_bytes());
    }

    if flags & FLAG_CHARSET != 0 {
        buf.push(cset.code());
    }

    // name length
    match name_len_size {
        1 => buf.push(name_len as u8),
        2 => buf.extend_from_slice(&(name_len as u16).to_le_bytes()),
        4 => buf.extend_from_slice(&(name_len as u32).to_le_bytes()),
        _ => buf.extend_from_slice(&(name_len as u64).to_le_bytes()),
    }

    // name
    buf.extend_from_slice(name_bytes);

    // link info
    match target {
        Ok(LinkTarget::Hard { address }) => {
            let sa = ctx.sizeof_addr as usize;
            buf.extend_from_slice(&address.to_le_bytes()[..sa]);
        }
        Ok(LinkTarget::Soft { target }) => {
            buf.extend_from_slice(&(target.len() as u16).to_le_bytes());
            buf.extend_from_slice(target.as_bytes());
        }
        Err(value) => {
            buf.extend_from_slice(&(value.len() as u16).to_le_bytes());
            buf.extend_from_slice(value);
        }
        Ok(LinkTarget::External { file, path }) => {
            let udata = encode_external_udata(file, path);
            buf.extend_from_slice(&(udata.len() as u16).to_le_bytes());
            buf.extend_from_slice(&udata);
        }
        Ok(LinkTarget::UserDefined { udata, .. }) => {
            buf.extend_from_slice(&(udata.len() as u16).to_le_bytes());
            buf.extend_from_slice(udata);
        }
    }

    buf
}

// ========================================================================= helpers

/// Strip duplicate and trailing slashes from an object path, the way
/// `H5G_normalize` does before `H5Lcreate_external` stores it.
///
/// The stored value is what a reader gets back from `H5Lget_val`, so a link
/// this crate writes and one libhdf5 writes from the same arguments have to
/// agree here or the two files differ in a field a comparison reports.
pub(crate) fn normalize_object_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let mut last_slash = false;
    for c in path.chars() {
        if c == '/' && last_slash {
            continue;
        }
        last_slash = c == '/';
        out.push(c);
    }
    // The root path is the one trailing slash that stays.
    if out.len() > 1 && out.ends_with('/') {
        out.pop();
    }
    out
}

/// Encode the external-link value: `(version << 4) | flags`, then the
/// NUL-terminated file name and the NUL-terminated object path (`H5L.c`,
/// `H5L__create_ud` for `H5L_TYPE_EXTERNAL`).
fn encode_external_udata(file: &str, path: &str) -> Vec<u8> {
    let mut udata = Vec::with_capacity(1 + file.len() + path.len() + 2);
    udata.push(EXT_VERSION << 4);
    udata.extend_from_slice(file.as_bytes());
    udata.push(0);
    udata.extend_from_slice(path.as_bytes());
    udata.push(0);
    udata
}

/// The external class's query callback, `H5L__extern_query`
/// (H5Lexternal.c:283-286): it reads only the value's first byte, and
/// refuses a version or a flag it does not know with these messages.
fn external_query(udata: &[u8]) -> Result<(), &'static str> {
    let head = udata.first().copied().unwrap_or_default();
    if head >> 4 != EXT_VERSION {
        Err("bad version number for external link")
    } else if head & 0x0f & !EXT_FLAGS_ALL != 0 {
        Err("bad flags for external link")
    } else {
        Ok(())
    }
}

/// Decode the external-link value written by `encode_external_udata`.
/// libhdf5 rejects a value shorter than 3 bytes, a version above
/// `H5L_EXT_VERSION`, any flag bit set (`H5L_EXT_FLAGS_ALL` is 0), a last
/// byte that is not NUL, and a file name whose NUL is that last byte
/// (`H5Lunpack_elink_val`).
fn decode_external_udata(udata: &[u8]) -> FormatResult<(String, String)> {
    if udata.len() < 3 {
        return Err(FormatError::InvalidData(format!(
            "external link value is {} bytes, below the 3-byte minimum",
            udata.len()
        )));
    }
    external_query(udata).map_err(|why| FormatError::InvalidData(why.into()))?;
    let Some((&0, strings)) = udata[1..].split_last() else {
        return Err(FormatError::InvalidData(
            "external link value is not NUL-terminated".into(),
        ));
    };
    let split = strings
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| FormatError::InvalidData("external link value has no object path".into()))?;
    let file = str_from_utf8(&strings[..split], "external link file name")?;
    let rest = &strings[split + 1..];
    let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
    let path = str_from_utf8(&rest[..end], "external link object path")?;
    Ok((file, path))
}

fn str_from_utf8(bytes: &[u8], what: &str) -> FormatResult<String> {
    std::str::from_utf8(bytes)
        .map(|s| s.to_string())
        .map_err(|e| FormatError::InvalidData(format!("invalid UTF-8 {what}: {e}")))
}

fn check_len(buf: &[u8], pos: usize, need: usize) -> FormatResult<()> {
    // `need` can be a file-derived length up to 8 bytes wide; a checked add
    // ensures `pos + need` cannot wrap to a small value that spuriously
    // passes the bound check (and then panics a slice in the caller).
    match pos.checked_add(need) {
        Some(end) if end <= buf.len() => Ok(()),
        _ => Err(FormatError::BufferTooShort {
            needed: pos.saturating_add(need),
            available: buf.len(),
        }),
    }
}

/// Minimum number of bytes (1, 2, 4, or 8) to represent `v`.
fn min_bytes_for_value(v: u64) -> usize {
    if v <= u8::MAX as u64 {
        1
    } else if v <= u16::MAX as u64 {
        2
    } else if v <= u32::MAX as u64 {
        4
    } else {
        8
    }
}

// ======================================================================= tests

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx8() -> FormatContext {
        FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        }
    }

    #[test]
    fn restamp_rewrites_only_the_creation_order_field() {
        let soft = LinkMessage::soft("s", "/a").with_creation_order(7);
        let mut encoded = soft.encode(&ctx8());
        assert!(LinkMessage::restamp_encoded_creation_order(&mut encoded, 2));
        assert_eq!(encoded, soft.with_creation_order(2).encode(&ctx8()));

        let hard = LinkMessage::hard("h", 0x1000);
        let mut encoded = hard.encode(&ctx8());
        let before = encoded.clone();
        assert!(!LinkMessage::restamp_encoded_creation_order(
            &mut encoded,
            2
        ));
        assert_eq!(encoded, before);
    }

    fn ctx4() -> FormatContext {
        FormatContext {
            sizeof_addr: 4,
            sizeof_size: 4,
        }
    }

    #[test]
    fn roundtrip_hard_link() {
        let msg = LinkMessage::hard("dataset1", 0x1000);
        let encoded = msg.encode(&ctx8());
        let (decoded, consumed) = LinkMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_hard_link_ctx4() {
        let msg = LinkMessage::hard("grp", 0x2000);
        let encoded = msg.encode(&ctx4());
        let (decoded, consumed) = LinkMessage::decode(&encoded, &ctx4()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_soft_link() {
        let msg = LinkMessage::soft("alias", "/group/dataset");
        let encoded = msg.encode(&ctx8());
        let (decoded, consumed) = LinkMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    #[test]
    fn an_empty_name_or_soft_value_does_not_decode() {
        for msg in [LinkMessage::hard("", 0x100), LinkMessage::soft("v", "")] {
            let encoded = msg.encode(&ctx8());
            assert!(LinkMessage::decode(&encoded, &ctx8()).is_err(), "{msg:?}");
        }
    }

    #[test]
    fn roundtrip_long_name() {
        // name longer than 255 bytes triggers 2-byte name length
        let long_name: String = "a".repeat(300);
        let msg = LinkMessage::hard(&long_name, 0xABCD);
        let encoded = msg.encode(&ctx8());
        let (decoded, consumed) = LinkMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_unicode_name() {
        let msg = LinkMessage::hard("日本語データ", 0x4000);
        let encoded = msg.encode(&ctx8());
        let (decoded, _) = LinkMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_external_link() {
        let msg = LinkMessage::external("ext", "sibling.h5", "/payload");
        let encoded = msg.encode(&ctx8());
        let (decoded, consumed) = LinkMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    /// The exact bytes h5py wrote for `f['ext'] = h5py.ExternalLink(...)`:
    /// version 1, flags 0x08 (link type present, 1-byte name length), type 64,
    /// then the udata (version/flags byte, NUL-terminated file, NUL-terminated
    /// path). Rejecting this message dropped the link from the listing.
    #[test]
    fn decode_h5py_external_link_bytes() {
        let mut buf = vec![1u8, 0x08, 64, 3];
        buf.extend_from_slice(b"ext");
        let udata = {
            let mut u = vec![0u8];
            u.extend_from_slice(b"link_external_ext.h5\0");
            u.extend_from_slice(b"/payload\0");
            u
        };
        assert_eq!(udata.len(), 31);
        buf.extend_from_slice(&(udata.len() as u16).to_le_bytes());
        buf.extend_from_slice(&udata);

        let (decoded, consumed) = LinkMessage::decode(&buf, &ctx8()).unwrap();
        assert_eq!(consumed, buf.len());
        assert_eq!(decoded.name, "ext");
        assert_eq!(
            decoded.target,
            LinkTarget::External {
                file: "link_external_ext.h5".into(),
                path: "/payload".into(),
            }
        );
    }

    /// The other half of [`decode_h5py_external_link_bytes`]: for the same
    /// arguments this encoder now produces the whole message h5py wrote, not
    /// just the same value inside a wider envelope.
    ///
    /// [`decode_h5py_external_link_bytes`]: self::tests::decode_h5py_external_link_bytes
    #[test]
    fn encoded_external_link_is_the_message_h5lcreate_external_builds() {
        let encoded =
            LinkMessage::external("ext", "link_external_ext.h5", "/payload").encode(&ctx8());
        let mut want = vec![1u8, 0x08, 64, 3];
        want.extend_from_slice(b"ext");
        let udata = {
            let mut u = vec![0u8];
            u.extend_from_slice(b"link_external_ext.h5\0");
            u.extend_from_slice(b"/payload\0");
            u
        };
        want.extend_from_slice(&(udata.len() as u16).to_le_bytes());
        want.extend_from_slice(&udata);
        assert_eq!(encoded, want);
    }

    /// A user-defined class other than the external link keeps its value
    /// verbatim so the link still has a name and still appears in a listing.
    #[test]
    fn roundtrip_unregistered_user_defined_link() {
        let msg = LinkMessage {
            name: "ud".into(),
            target: LinkTarget::UserDefined {
                link_type: 200,
                udata: vec![9, 8, 7],
            },
            creation_order: None,
            cset: CharacterSet::Ascii,
        };
        let encoded = msg.encode(&ctx8());
        let (decoded, consumed) = LinkMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    #[test]
    fn decode_unknown_link_type_below_user_defined_range() {
        let buf = [1u8, 0x08, 7, 1, b'x'];
        match LinkMessage::decode(&buf, &ctx8()).unwrap_err() {
            FormatError::InvalidData(ref s) => assert!(s.contains("link type 7"), "{s}"),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn decode_external_value_too_short() {
        let mut buf = vec![1u8, 0x08, 64, 1, b'e'];
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&[0u8, 0]);
        match LinkMessage::decode(&buf, &ctx8()).unwrap_err() {
            FormatError::InvalidData(ref s) => assert!(s.contains("3-byte minimum"), "{s}"),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn an_external_value_that_does_not_unpack_is_kept_verbatim() {
        for udata in [
            &[0x10u8, b'f', 0, b'/', 0][..],
            &[0x01, b'f', 0, b'/', 0],
            &[0, b'f', 0, b'/'],
            &[0, b'f', 0],
        ] {
            let mut buf = vec![1u8, 0x08, 64, 1, b'e'];
            buf.extend_from_slice(&(udata.len() as u16).to_le_bytes());
            buf.extend_from_slice(udata);
            assert!(decode_external_udata(udata).is_err());
            let (link, used) = LinkMessage::decode(&buf, &ctx8()).unwrap();
            assert_eq!(used, buf.len());
            assert_eq!(
                link.target,
                LinkTarget::UserDefined {
                    link_type: 64,
                    udata: udata.to_vec()
                }
            );
            assert_eq!(link.encode(&ctx8()), buf);
        }
    }

    /// `H5Lunpack_elink_val`'s verdicts on the payloads upstream's
    /// `external_link_malformed` stores, and on two it does not.
    #[test]
    fn decode_external_value_strings() {
        let refused = |udata: &[u8]| match decode_external_udata(udata).unwrap_err() {
            FormatError::InvalidData(s) => s,
            other => panic!("unexpected error: {other:?}"),
        };
        assert!(refused(&[0, b'a', b'a']).contains("not NUL-terminated"));
        assert!(refused(&[0, b'a', 0, b'/']).contains("not NUL-terminated"));
        assert!(refused(&[0, b'a', 0]).contains("no object path"));
        assert_eq!(
            decode_external_udata(&[0, b'a', 0, 0]).unwrap(),
            ("a".to_string(), String::new())
        );
    }

    #[test]
    fn decode_bad_version() {
        let buf = [2u8, 0]; // version 2 unsupported
        let err = LinkMessage::decode(&buf, &ctx8()).unwrap_err();
        match err {
            FormatError::InvalidVersion(2) => {}
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn decode_buffer_too_short() {
        let buf = [1u8];
        let err = LinkMessage::decode(&buf, &ctx8()).unwrap_err();
        match err {
            FormatError::BufferTooShort { .. } => {}
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn version_byte() {
        let encoded = LinkMessage::hard("x", 0).encode(&ctx8());
        assert_eq!(encoded[0], 1);
    }

    #[test]
    fn roundtrip_with_creation_order() {
        let msg = LinkMessage::hard("d00", 0x1000).with_creation_order(7);
        let encoded = msg.encode(&ctx8());
        // The flag byte announces it, and the value costs eight bytes.
        assert_eq!(encoded[1] & FLAG_CREATION_ORDER, FLAG_CREATION_ORDER);
        assert_eq!(
            encoded.len(),
            LinkMessage::hard("d00", 0x1000).encode(&ctx8()).len() + 8
        );
        let (decoded, consumed) = LinkMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
        assert_eq!(decoded.creation_order, Some(7));
    }

    /// The creation order sits between the link type and the charset byte, so
    /// a decoder that skipped the wrong span would misread the name. A
    /// non-ASCII name is what puts the charset byte there at all.
    #[test]
    fn creation_order_precedes_the_charset_byte() {
        let msg = LinkMessage::soft("별칭", "/orig").with_creation_order(-3);
        let encoded = msg.encode(&ctx8());
        assert_eq!(
            encoded[1],
            FLAG_CREATION_ORDER | FLAG_LINK_TYPE | FLAG_CHARSET
        );
        assert_eq!(&encoded[3..11], &(-3i64).to_le_bytes());
        assert_eq!(encoded[11], 1, "charset follows the creation order");
        assert_eq!(LinkMessage::decode(&encoded, &ctx8()).unwrap().0, msg);
    }

    /// The exact bytes libhdf5 1.14.6 wrote for the ASCII-named hard link
    /// `plain` in a group it had just converted out of a symbol table: no
    /// link-type byte and no charset byte, because a hard link with an ASCII
    /// name is default on both axes (`H5O__link_encode`). Writing them anyway
    /// is what this encoder used to do.
    #[test]
    fn ascii_hard_link_is_encoded_the_way_libhdf5_wrote_it() {
        let encoded = LinkMessage::hard("plain", 800).encode(&ctx8());
        let mut want = vec![1u8, 0x00, 5];
        want.extend_from_slice(b"plain");
        want.extend_from_slice(&800u64.to_le_bytes());
        assert_eq!(encoded, want);
    }

    /// The same group's non-ASCII link, from the same file: flags 0x10 and a
    /// charset byte of 1, still with no link-type byte.
    #[test]
    fn non_ascii_hard_link_carries_the_utf8_charset_byte() {
        let encoded = LinkMessage::hard("비ascii", 1832).encode(&ctx8());
        let name = "비ascii".as_bytes();
        assert_eq!(name.len(), 8);
        let mut want = vec![1u8, 0x10, 1, 8];
        want.extend_from_slice(name);
        want.extend_from_slice(&1832u64.to_le_bytes());
        assert_eq!(encoded, want);
    }

    /// `H5G_obj_insert`'s two-half condition (H5Gobj.c:514): a UTF-8 name
    /// takes a group out of its symbol table exactly as an external link does.
    #[test]
    fn a_utf8_name_does_not_fit_a_symbol_table() {
        assert!(LinkMessage::hard("plain", 1).fits_symbol_table());
        assert!(LinkMessage::soft("plain", "/x").fits_symbol_table());
        assert!(!LinkMessage::hard("비ascii", 1).fits_symbol_table());
        assert!(!LinkMessage::soft("비ascii", "/x").fits_symbol_table());
        assert!(!LinkMessage::external("ext", "f.h5", "/p").fits_symbol_table());
    }

    /// A symbol table entry has no charset field, so `H5G__ent_to_link` gives
    /// every link it builds `H5F_DEFAULT_CSET` whatever the name's bytes are —
    /// and such a link still belongs in a symbol table on a rewrite.
    #[test]
    fn a_symbol_table_name_keeps_the_default_charset() {
        let msg = LinkMessage::hard("한글", 0x40).with_cset(CharacterSet::Ascii);
        assert!(msg.fits_symbol_table());
        let encoded = msg.encode(&ctx8());
        assert_eq!(encoded[1] & FLAG_CHARSET, 0);
        assert_eq!(LinkMessage::decode(&encoded, &ctx8()).unwrap().0, msg);
    }

    /// `H5O__link_decode` rejects a character set outside `H5T_CSET_ASCII ..=
    /// H5T_CSET_UTF8` rather than carrying the value through.
    #[test]
    fn decode_rejects_an_unknown_charset() {
        let buf = [1u8, 0x10, 7, 1, b'x', 0, 0, 0, 0, 0, 0, 0, 0];
        match LinkMessage::decode(&buf, &ctx8()).unwrap_err() {
            FormatError::InvalidData(ref s) => assert!(s.contains("character set 7"), "{s}"),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    /// `H5G_normalize`: duplicate slashes collapse, one trailing slash goes,
    /// and the root path keeps its only character.
    #[test]
    fn object_paths_normalize_like_h5g_normalize() {
        assert_eq!(normalize_object_path("/payload"), "/payload");
        assert_eq!(normalize_object_path("//a///b"), "/a/b");
        assert_eq!(normalize_object_path("/a/b/"), "/a/b");
        assert_eq!(normalize_object_path("/a/b//"), "/a/b");
        assert_eq!(normalize_object_path("/"), "/");
        assert_eq!(normalize_object_path("//"), "/");
        assert_eq!(normalize_object_path("a/b"), "a/b");
        assert_eq!(normalize_object_path(""), "");
    }

    #[test]
    fn min_bytes_for_value_checks() {
        assert_eq!(min_bytes_for_value(0), 1);
        assert_eq!(min_bytes_for_value(255), 1);
        assert_eq!(min_bytes_for_value(256), 2);
        assert_eq!(min_bytes_for_value(65535), 2);
        assert_eq!(min_bytes_for_value(65536), 4);
        assert_eq!(min_bytes_for_value(u32::MAX as u64), 4);
        assert_eq!(min_bytes_for_value(u32::MAX as u64 + 1), 8);
    }
}
