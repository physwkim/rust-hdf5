//! Object header continuation message (type 0x10).
//!
//! Binary layout:
//!   offset: sizeof_addr bytes (LE) — address of continuation block
//!   length: sizeof_size bytes (LE) — length of continuation block

use crate::format::bytes::{read_le_addr, read_le_uint as read_uint};
use crate::format::{FormatContext, FormatError, FormatResult, UNDEF_ADDR};

/// Object header continuation message payload.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuationMessage {
    /// File offset of the continuation block.
    pub offset: u64,
    /// Length of the continuation block in bytes.
    pub length: u64,
}

impl ContinuationMessage {
    pub fn new(offset: u64, length: u64) -> Self {
        Self { offset, length }
    }

    // ------------------------------------------------------------------ encode

    pub fn encode(&self, ctx: &FormatContext) -> Vec<u8> {
        let sa = ctx.sizeof_addr as usize;
        let ss = ctx.sizeof_size as usize;
        let mut buf = Vec::with_capacity(sa + ss);
        buf.extend_from_slice(&self.offset.to_le_bytes()[..sa]);
        buf.extend_from_slice(&self.length.to_le_bytes()[..ss]);
        buf
    }

    // ------------------------------------------------------------------ decode

    pub fn decode(buf: &[u8], ctx: &FormatContext) -> FormatResult<(Self, usize)> {
        let sa = ctx.sizeof_addr as usize;
        let ss = ctx.sizeof_size as usize;
        let needed = sa + ss;
        if buf.len() < needed {
            return Err(FormatError::BufferTooShort {
                needed,
                available: buf.len(),
            });
        }

        let offset = read_le_addr(&buf[0..], sa);
        let length = read_uint(&buf[sa..], ss);

        // `H5O__cont_decode`, plus address 0, which is the superblock's.
        if length == 0 {
            return Err(FormatError::InvalidData(
                "continuation chunk size is 0".into(),
            ));
        }
        if offset == UNDEF_ADDR {
            return Err(FormatError::InvalidData(
                "continuation chunk address is undefined".into(),
            ));
        }
        if offset == 0 {
            return Err(FormatError::InvalidData(
                "continuation chunk address 0 is the superblock".into(),
            ));
        }
        if offset
            .checked_add(length)
            .is_none_or(|end| end == UNDEF_ADDR)
        {
            return Err(FormatError::InvalidData(format!(
                "continuation chunk address {offset:#x} plus size {length} overflows"
            )));
        }

        Ok((Self { offset, length }, needed))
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

    fn ctx4() -> FormatContext {
        FormatContext {
            sizeof_addr: 4,
            sizeof_size: 4,
        }
    }

    #[test]
    fn roundtrip_ctx8() {
        let msg = ContinuationMessage::new(0x1000, 256);
        let encoded = msg.encode(&ctx8());
        assert_eq!(encoded.len(), 16);
        let (decoded, consumed) = ContinuationMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, 16);
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_ctx4() {
        let msg = ContinuationMessage::new(0x800, 128);
        let encoded = msg.encode(&ctx4());
        assert_eq!(encoded.len(), 8);
        let (decoded, consumed) = ContinuationMessage::decode(&encoded, &ctx4()).unwrap();
        assert_eq!(consumed, 8);
        assert_eq!(decoded, msg);
    }

    fn refused(offset: u64, length: u64, ctx: &FormatContext) -> String {
        let encoded = ContinuationMessage::new(offset, length).encode(ctx);
        match ContinuationMessage::decode(&encoded, ctx) {
            Err(FormatError::InvalidData(text)) => text,
            other => panic!("({offset:#x}, {length}) decoded to {other:?}"),
        }
    }

    #[test]
    fn a_chunk_of_size_zero_is_refused() {
        assert!(refused(0x1000, 0, &ctx8()).contains("size is 0"));
    }

    #[test]
    fn an_undefined_or_superblock_address_is_refused() {
        refused(UNDEF_ADDR, 256, &ctx8());
        refused(0xFFFF_FFFF, 256, &ctx4());
        refused(0, 256, &ctx8());
    }

    #[test]
    fn an_address_plus_size_that_overflows_is_refused() {
        assert!(refused(0x1000, u64::MAX - 0x10, &ctx8()).contains("overflows"));
        assert!(refused(0x1000, u64::MAX - 0x1000, &ctx8()).contains("overflows"));
        ContinuationMessage::decode(
            &ContinuationMessage::new(0x1000, u64::MAX - 0x1001).encode(&ctx8()),
            &ctx8(),
        )
        .unwrap();
    }

    #[test]
    fn roundtrip_large_values() {
        let msg = ContinuationMessage::new(0xDEAD_BEEF_CAFE_0000, 0x0000_FFFF_0000_1234);
        let encoded = msg.encode(&ctx8());
        let (decoded, _) = ContinuationMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(decoded, msg);
    }

    #[test]
    fn decode_buffer_too_short() {
        let buf = [0u8; 4];
        let err = ContinuationMessage::decode(&buf, &ctx8()).unwrap_err();
        match err {
            FormatError::BufferTooShort {
                needed: 16,
                available: 4,
            } => {}
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn decode_buffer_too_short_ctx4() {
        let buf = [0u8; 6];
        let err = ContinuationMessage::decode(&buf, &ctx4()).unwrap_err();
        match err {
            FormatError::BufferTooShort {
                needed: 8,
                available: 6,
            } => {}
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn encode_size() {
        let msg = ContinuationMessage::new(1, 2);
        assert_eq!(msg.encode(&ctx8()).len(), 16);
        assert_eq!(msg.encode(&ctx4()).len(), 8);
    }
}
