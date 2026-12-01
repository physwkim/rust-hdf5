//! Object modification time message (`H5O_MTIME_NEW`, type 0x12).
//!
//! Where a version-1 object header records the one time it keeps. A version-2
//! header has four time fields in its prefix instead and never carries this
//! message — `H5O_touch_oh` branches on `oh->version == H5O_VERSION_1` and
//! writes the prefix fields otherwise (H5Oint.c:1290-1345).
//!
//! The message is only ever *created* by a forced touch, which happens at one
//! place in the library: `H5D__update_oh_info` calls `H5O_touch_oh(file, oh,
//! true)` for a dataset whose file is below the v1.8 bound (H5Dint.c:1022-1026).
//! Every other caller passes `force = false` (H5Oattribute.c:376, :909, :1158,
//! :1517, :1603; H5Omessage.c:1193, :1799), which updates a message that is
//! already there and creates nothing — which is why a version-1 group or
//! committed datatype has no modification time even though its object header
//! is tracking times.
//!
//! The form before 1.6, `H5O_MTIME` (type 0x0E), stores the time as a date
//! string. Nothing since writes a new one, but `H5O_touch_oh` updates one a
//! header already carries in that form rather than adding the other.

use crate::format::{FormatError, FormatResult};

/// `H5O_MTIME_VERSION` (H5Omtime.c) — the only version this message has.
const MTIME_VERSION: u8 = 1;

/// Encoded size of the message: version, three reserved bytes, and a 32-bit
/// time (`H5O__mtime_new_size`, H5Omtime.c returns 8).
pub const MTIME_MESSAGE_SIZE: usize = 8;

/// The seconds-since-the-epoch a modification time message carries.
///
/// A 32-bit count, as `H5O__mtime_new_encode` writes it (H5Omtime.c): the
/// value saturates in 2106 whatever the platform's `time_t` is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModificationTime(pub u32);

impl ModificationTime {
    /// The message body: version 1, three reserved zero bytes, then the time
    /// (`H5O__mtime_new_encode`, H5Omtime.c).
    pub fn encode(self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(MTIME_MESSAGE_SIZE);
        buf.push(MTIME_VERSION);
        buf.extend_from_slice(&[0, 0, 0]);
        buf.extend_from_slice(&self.0.to_le_bytes());
        buf
    }

    /// Read a message body (`H5O__mtime_new_decode`, H5Omtime.c).
    pub fn decode(buf: &[u8]) -> FormatResult<Self> {
        if buf.len() < MTIME_MESSAGE_SIZE {
            return Err(FormatError::BufferTooShort {
                needed: MTIME_MESSAGE_SIZE,
                available: buf.len(),
            });
        }
        if buf[0] != MTIME_VERSION {
            return Err(FormatError::InvalidVersion(buf[0]));
        }
        Ok(Self(u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]])))
    }
}

/// `H5O_MTIME` (type 0x0E): `YYYYMMDDhhmmss` in UTC as ASCII digits, then two
/// reserved bytes (`H5O__mtime_size` is 16).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OldModificationTime(pub u32);

const OLD_MTIME_MESSAGE_SIZE: usize = 16;
const SECONDS_PER_DAY: i64 = 86_400;

impl OldModificationTime {
    /// `H5O__mtime_encode`.
    pub(crate) fn encode(self) -> Vec<u8> {
        let secs = i64::from(self.0);
        let (year, month, day) = civil_from_days(secs.div_euclid(SECONDS_PER_DAY));
        let rem = secs.rem_euclid(SECONDS_PER_DAY);
        let mut buf = format!(
            "{year:04}{month:02}{day:02}{:02}{:02}{:02}",
            rem / 3600,
            rem / 60 % 60,
            rem % 60
        )
        .into_bytes();
        buf.resize(OLD_MTIME_MESSAGE_SIZE, 0);
        buf
    }

    /// `H5O__mtime_decode`. Its `mktime` carries a field past its range into
    /// the next one instead of refusing it, and so does this.
    pub(crate) fn decode(buf: &[u8]) -> FormatResult<Self> {
        let Some(digits) = buf
            .get(..14)
            .filter(|_| buf.len() >= OLD_MTIME_MESSAGE_SIZE)
        else {
            return Err(FormatError::BufferTooShort {
                needed: OLD_MTIME_MESSAGE_SIZE,
                available: buf.len(),
            });
        };
        if !digits.iter().all(u8::is_ascii_digit) {
            return Err(FormatError::InvalidData(
                "badly formatted modification time message".into(),
            ));
        }
        let num = |r: std::ops::Range<usize>| {
            digits[r]
                .iter()
                .fold(0i64, |n, d| n * 10 + i64::from(d - b'0'))
        };
        let month0 = num(4..6) - 1;
        let days = days_from_civil(num(0..4) + month0.div_euclid(12), month0.rem_euclid(12) + 1)
            + num(6..8)
            - 1;
        let secs = days * SECONDS_PER_DAY + num(8..10) * 3600 + num(10..12) * 60 + num(12..14);
        u32::try_from(secs).map(Self).map_err(|_| {
            FormatError::InvalidData(format!(
                "modification time {secs} is outside the 32-bit range an object header stores"
            ))
        })
    }
}

/// Days from 1970-01-01 to the first of `month` (1-12) in `year`, proleptic
/// Gregorian.
fn days_from_civil(year: i64, month: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// The `(year, month, day)` `days` after 1970-01-01.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MTIME1` is what libhdf5's `test/mtime.c` reads out of tmtimeo.h5.
    #[test]
    fn old_form_round_trips_as_h5o_mtime_encode_writes_it() {
        for (text, secs) in [
            (&b"20030613191746"[..], 1_055_531_866u32),
            (b"19700101000000", 0),
            (b"20000229235959", 951_868_799),
            (b"21060207062815", u32::MAX),
        ] {
            let mut buf = text.to_vec();
            buf.extend([0, 0]);
            assert_eq!(OldModificationTime::decode(&buf).unwrap().0, secs);
            assert_eq!(OldModificationTime(secs).encode(), buf);
        }
        let carried = OldModificationTime::decode(b"19991332250000\0\0").unwrap();
        assert_eq!(carried.encode(), b"20000202010000\0\0");
    }

    #[test]
    fn old_form_refuses_what_h5o_mtime_decode_refuses() {
        assert!(OldModificationTime::decode(b"1999112303424\0\0").is_err());
        assert!(OldModificationTime::decode(b"1999-1-23034248\0\0").is_err());
        assert!(OldModificationTime::decode(b"19691231235959\0\0").is_err());
    }

    #[test]
    fn round_trips_through_the_eight_bytes_upstream_writes() {
        let encoded = ModificationTime(0x5F00_1234).encode();
        assert_eq!(encoded.len(), MTIME_MESSAGE_SIZE);
        assert_eq!(&encoded[..4], &[1, 0, 0, 0], "version then three reserved");
        assert_eq!(ModificationTime::decode(&encoded).unwrap().0, 0x5F00_1234);
    }

    /// `H5O__mtime_new_decode` fails the message rather than guessing when the
    /// version is not the one version it has.
    #[test]
    fn a_foreign_version_is_refused() {
        let mut encoded = ModificationTime(1).encode();
        encoded[0] = 2;
        assert!(ModificationTime::decode(&encoded).is_err());
    }

    #[test]
    fn a_short_body_is_refused() {
        assert!(ModificationTime::decode(&[1, 0, 0, 0, 0]).is_err());
    }
}
