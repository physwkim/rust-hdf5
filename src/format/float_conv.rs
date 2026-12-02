//! A floating-point value from one bit layout to another, as libhdf5's soft
//! conversion `H5T__conv_f_f_loop` does it (H5Tconv_float.c:113-662 at
//! eeba6ab8), for the layouts no Rust float shares.

use crate::format::messages::datatype::{BitPad, ByteOrder, DatatypeMessage, FloatNormalization};

/// A floating-point layout of at most 64 bits, its fields numbered from the
/// least significant bit of the element's bytes taken little-endian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatFields {
    pub size: u32,
    pub offset: u32,
    pub precision: u32,
    pub sign: u32,
    pub epos: u32,
    pub esize: u32,
    pub mpos: u32,
    pub msize: u32,
    pub ebias: u64,
    pub norm: FloatNormalization,
    pub lsb_pad: BitPad,
    pub msb_pad: BitPad,
}

impl FloatFields {
    const fn implied(size: u32, esize: u32, msize: u32, ebias: u64) -> Self {
        Self {
            size,
            offset: 0,
            precision: size * 8,
            sign: size * 8 - 1,
            epos: msize,
            esize,
            mpos: 0,
            msize,
            ebias,
            norm: FloatNormalization::Implied,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        }
    }

    pub(crate) const BINARY16: Self = Self::implied(2, 5, 10, 15);

    pub(crate) const BINARY32: Self = Self::implied(4, 8, 23, 127);

    pub(crate) const BINARY64: Self = Self::implied(8, 11, 52, 1023);

    /// `H5T_VAX_F32` (H5T.c:292-304 at eeba6ab8).
    pub(crate) const VAX_F32: Self = Self::implied(4, 8, 23, 0x81);

    /// `H5T_VAX_F64` (H5T.c:307-319 at eeba6ab8).
    pub(crate) const VAX_F64: Self = Self::implied(8, 11, 52, 0x401);

    pub(crate) fn of(dt: &DatatypeMessage) -> Option<Self> {
        match *dt {
            DatatypeMessage::FloatingPoint {
                size,
                bit_offset,
                bit_precision,
                sign_location,
                exponent_location,
                exponent_size,
                mantissa_location,
                mantissa_size,
                exponent_bias,
                normalization,
                lsb_pad,
                msb_pad,
                ..
            } if size <= 8 => Some(Self {
                size,
                offset: bit_offset.into(),
                precision: bit_precision.into(),
                sign: sign_location.into(),
                epos: exponent_location.into(),
                esize: exponent_size.into(),
                mpos: mantissa_location.into(),
                msize: mantissa_size.into(),
                ebias: exponent_bias.into(),
                norm: normalization,
                lsb_pad,
                msb_pad,
            }),
            _ => None,
        }
    }
}

/// The element `e`, stored in `order`, as little-endian bits. A VAX
/// element's 16-bit words come most significant first
/// (H5Tconv_float.c:258-276).
pub(crate) fn load(e: &[u8], order: ByteOrder) -> u64 {
    let mut le = [0u8; 8];
    match order {
        ByteOrder::LittleEndian => le[..e.len()].copy_from_slice(e),
        ByteOrder::BigEndian => {
            le[..e.len()].copy_from_slice(e);
            le[..e.len()].reverse();
        }
        ByteOrder::Vax => {
            for (i, word) in e.as_chunks::<2>().0.iter().rev().enumerate() {
                le[2 * i..2 * i + 2].copy_from_slice(word);
            }
        }
    }
    u64::from_le_bytes(le)
}

/// The element of `e.len()` bytes in `order` whose bits are `bits`: the
/// inverse of [`load`]. A VAX element is laid out as libhdf5 1.14.6 lays
/// out a converted value (H5Tconv_float.c:580-594 at hdf5_1.14.6).
pub(crate) fn store(bits: u64, order: ByteOrder, e: &mut [u8]) {
    let le = bits.to_le_bytes();
    match order {
        ByteOrder::LittleEndian => e.copy_from_slice(&le[..e.len()]),
        ByteOrder::BigEndian => {
            e.copy_from_slice(&le[..e.len()]);
            e.reverse();
        }
        ByteOrder::Vax => {
            let words = le[..e.len()].as_chunks::<2>().0.iter().rev();
            for (to, from) in e.as_chunks_mut::<2>().0.iter_mut().zip(words) {
                *to = *from;
            }
        }
    }
}

fn mask(len: u32) -> u64 {
    if len >= 64 {
        u64::MAX
    } else {
        (1 << len) - 1
    }
}

fn get(v: u64, pos: u32, len: u32) -> u64 {
    if len == 0 {
        0
    } else {
        (v >> pos) & mask(len)
    }
}

fn set(v: &mut u64, pos: u32, len: u32, value: u64) {
    if len > 0 {
        let m = mask(len) << pos;
        *v = (*v & !m) | ((value << pos) & m);
    }
}

/// `H5T__bit_inc`: adds one to the field, returning the carry out of it.
fn inc(v: &mut u64, pos: u32, len: u32) -> bool {
    let next = get(*v, pos, len).wrapping_add(1) & mask(len);
    set(v, pos, len, next);
    next == 0
}

/// `bits` of layout `src` as layout `dst`, as `H5T__conv_f_f_loop` converts
/// one element with no exception callback: zeros keep their sign, an all-ones
/// exponent is an infinity or a NaN whatever the layout, a value too large
/// for `dst` becomes an infinity, and one too small its subnormal or zero.
/// The bits of `dst` outside its precision take its padding; those inside it
/// that no field holds stay zero, which libhdf5 leaves as it found them.
///
/// `None` for a value of an `MsbSet` source that has a nonzero exponent and
/// is no special value: libhdf5 converts none of those, failing with
/// "normalization method not implemented yet" (H5Tconv_float.c:376-378).
/// An `MsbSet` destination is written as an `Implied` one, as libhdf5 does.
pub(crate) fn convert(bits: u64, src: &FloatFields, dst: &FloatFields) -> Option<u64> {
    let mut d = fields(bits, src, dst)?;
    // H5Tconv_float.c:573-594.
    let fill = |pad: BitPad| match pad {
        BitPad::Zero => 0,
        BitPad::One => u64::MAX,
    };
    if dst.offset > 0 {
        set(&mut d, 0, dst.offset, fill(dst.lsb_pad));
    }
    let top = dst.offset + dst.precision;
    if top < dst.size * 8 {
        set(&mut d, top, dst.size * 8 - top, fill(dst.msb_pad));
    }
    Some(d)
}

/// The sign, exponent and mantissa of [`convert`]'s result.
fn fields(bits: u64, src: &FloatFields, dst: &FloatFields) -> Option<u64> {
    let mut s = bits;
    let mut d = 0u64;
    let expo_max = (1i64 << dst.esize) - 1;
    let sign = get(s, src.sign, 1);
    let mantissa = get(s, src.mpos, src.msize);
    let exponent = get(s, src.epos, src.esize);
    let exponent_ones = exponent == mask(src.esize);
    let src_none = src.norm == FloatNormalization::None;
    let dst_none = dst.norm == FloatNormalization::None;

    // H5T__conv_float_find_special (H5Tconv_float.c:679-718), then the
    // special values (:284-325).
    set(&mut d, dst.sign, 1, sign);
    let infinity = if mantissa == 0 {
        if exponent == 0 {
            return Some(d);
        }
        exponent_ones
    } else {
        exponent_ones && src_none && get(s, src.mpos, src.msize - 1) == 0
    };
    if infinity {
        set(&mut d, dst.epos, dst.esize, u64::MAX);
        if dst_none {
            set(&mut d, dst.mpos + dst.msize - 1, 1, 1);
        }
        return Some(d);
    }
    if exponent_ones {
        set(&mut d, dst.epos, dst.esize, u64::MAX);
        set(&mut d, dst.mpos, dst.msize, u64::MAX);
        return Some(d);
    }

    let mut expo = exponent as i64;
    let mut denormalized = expo == 0;
    let mut implied = 1u64;
    let mpos = src.mpos;
    let mut mrsh = 0u32;
    let mut msize = 0u32;
    if expo == 0 || src_none {
        // The leading 1 is stored: count the mantissa below it. A NONE
        // mantissa may hold none, which libhdf5 takes as a bit number of -1.
        let bitno = match mantissa.checked_ilog2() {
            Some(0) => {
                msize = 1;
                set(&mut s, src.mpos, 1, 0);
                0
            }
            Some(bitno) => {
                msize = bitno;
                i64::from(bitno)
            }
            None => -1,
        };
        expo -= (src.ebias as i64 - 1) + (i64::from(src.msize) - bitno);
    } else if src.norm == FloatNormalization::Implied {
        msize = src.msize;
        expo -= src.ebias as i64;
    } else {
        return None;
    }
    if dst_none {
        mrsh += 1;
    }
    expo += dst.ebias as i64;

    if expo < -i64::from(dst.msize) {
        expo = 0;
        msize = 0;
    } else if expo <= 0 {
        mrsh += (1 - expo) as u32;
        expo = 0;
        denormalized = true;
    } else if expo >= expo_max {
        expo = expo_max;
        msize = 0;
    }

    let mut carry = false;
    if msize > 0 && mrsh <= dst.msize && mrsh + msize > dst.msize {
        let bitno = mrsh + msize - dst.msize;
        if get(s, mpos + bitno - 1, 1) == 1 {
            if !denormalized {
                // Not when rounding would turn the largest value infinite.
                if get(s, mpos + bitno, msize - bitno) != mask(msize - bitno) || expo < expo_max - 1
                {
                    carry = inc(&mut s, mpos + bitno - 1, 1 + msize - bitno);
                    if carry {
                        implied = 2;
                    }
                }
            } else {
                // A subnormal rounds without carrying into the exponent.
                inc(&mut s, mpos + bitno - 1, 1 + msize - bitno);
            }
        }
    }

    if mrsh > dst.msize + 1 {
        set(&mut d, dst.mpos, dst.msize, 0);
    } else if mrsh == dst.msize + 1 {
        set(&mut d, dst.mpos + 1, dst.msize - 1, 0);
        set(&mut d, dst.mpos, 1, 1);
    } else if mrsh == dst.msize {
        set(&mut d, dst.mpos, dst.msize, 0);
        set(&mut d, dst.mpos, dst.msize.min(2), implied);
    } else {
        if mrsh > 0 {
            set(&mut d, dst.mpos + dst.msize - mrsh, mrsh, 0);
            set(&mut d, dst.mpos + dst.msize - mrsh, 2, implied);
        }
        if mrsh + msize >= dst.msize {
            let len = dst.msize - mrsh;
            let from = get(s, mpos + msize + mrsh - dst.msize, len);
            set(&mut d, dst.mpos, len, from);
        } else {
            let from = get(s, mpos, msize);
            set(&mut d, dst.mpos + dst.msize - (mrsh + msize), msize, from);
            set(&mut d, dst.mpos, dst.msize - (mrsh + msize), 0);
        }
    }

    if carry {
        expo += 1;
        if expo >= expo_max {
            expo = expo_max;
            set(&mut d, dst.mpos, dst.msize, 0);
        }
    }
    set(&mut d, dst.epos, dst.esize, expo as u64);
    Some(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// IEEE to IEEE through the soft path is the exact widening.
    #[test]
    fn binary32_widens_to_binary64_exactly() {
        for v in [
            1.0f32,
            -2.5,
            0.15625,
            3.0e30,
            f32::MIN_POSITIVE,
            1.0e-40,
            -0.0,
        ] {
            let got = convert(
                u64::from(v.to_bits()),
                &FloatFields::BINARY32,
                &FloatFields::BINARY64,
            )
            .unwrap();
            assert_eq!(f64::from_bits(got), f64::from(v), "{v}");
            assert_eq!(f64::from_bits(got).is_sign_negative(), v.is_sign_negative());
        }
    }

    #[test]
    fn vax_words_reverse() {
        for (bits, e) in [
            (0x4080_0000, &[0x80, 0x40, 0, 0][..]),
            (
                0x4010_0000_0000_0201,
                &[0x10, 0x40, 0, 0, 0, 0, 0x01, 0x02][..],
            ),
        ] {
            let mut stored = vec![0; e.len()];
            store(bits, ByteOrder::Vax, &mut stored);
            assert_eq!(stored, e);
        }
        assert_eq!(load(&[0x80, 0x40, 0, 0], ByteOrder::Vax), 0x4080_0000);
        assert_eq!(load(&[0, 0, 0x80, 0x40], ByteOrder::Vax), 0x4080);
        assert_eq!(
            load(&[0x10, 0x40, 0, 0, 0, 0, 0x01, 0x02], ByteOrder::Vax),
            0x4010_0000_0000_0201
        );
    }
}
