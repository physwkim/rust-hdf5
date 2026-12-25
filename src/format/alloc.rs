//! Buffers whose length a file or a caller names, claimed with an error where
//! `vec!`, `to_vec` and `with_capacity` abort the process.
//!
//! Every buffer that holds element data, or grows with it, comes from here.
//! What a format bounds to a few KiB, and the lists that keep one small entry
//! per chunk, link or attribute, allocate as usual.

use std::alloc::Layout;
use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::Hash;

/// The allocator refused `bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NoRoom {
    bytes: usize,
}

impl NoRoom {
    fn of<T>(n: usize) -> Self {
        Self {
            bytes: n.saturating_mul(std::mem::size_of::<T>()),
        }
    }
}

impl std::fmt::Display for NoRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot allocate {} bytes", self.bytes)
    }
}

impl From<NoRoom> for super::FormatError {
    fn from(e: NoRoom) -> Self {
        Self::InvalidData(e.to_string())
    }
}

impl From<NoRoom> for String {
    fn from(e: NoRoom) -> Self {
        e.to_string()
    }
}

impl From<NoRoom> for std::io::Error {
    fn from(e: NoRoom) -> Self {
        Self::new(std::io::ErrorKind::OutOfMemory, e.to_string())
    }
}

impl From<NoRoom> for crate::io::IoError {
    fn from(e: NoRoom) -> Self {
        Self::Io(e.into())
    }
}

impl From<NoRoom> for crate::error::Hdf5Error {
    fn from(e: NoRoom) -> Self {
        Self::Io(e.into())
    }
}

/// Room for `extra` more elements in `v`, grown as `Vec::reserve` grows it.
#[inline]
pub(crate) fn reserve<T>(v: &mut Vec<T>, extra: usize) -> Result<(), NoRoom> {
    v.try_reserve(extra)
        .map_err(|_| NoRoom::of::<T>(v.len().saturating_add(extra)))
}

/// An empty vector with room for `n` elements.
#[inline]
pub(crate) fn with_room<T>(n: usize) -> Result<Vec<T>, NoRoom> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| NoRoom::of::<T>(n))?;
    Ok(v)
}

/// A copy of `s`.
#[inline]
pub(crate) fn copied<T: Copy>(s: &[T]) -> Result<Vec<T>, NoRoom> {
    let mut v = with_room(s.len())?;
    v.extend_from_slice(s);
    Ok(v)
}

/// `item` pushed onto `v`.
#[inline]
pub(crate) fn push<T>(v: &mut Vec<T>, item: T) -> Result<(), NoRoom> {
    reserve(v, 1)?;
    v.push(item);
    Ok(())
}

/// `s` appended to `v`.
#[inline]
pub(crate) fn append<T: Copy>(v: &mut Vec<T>, s: &[T]) -> Result<(), NoRoom> {
    reserve(v, s.len())?;
    v.extend_from_slice(s);
    Ok(())
}

/// `v` resized to `len` elements, new ones set to `value`.
#[inline]
pub(crate) fn resize<T: Copy>(v: &mut Vec<T>, len: usize, value: T) -> Result<(), NoRoom> {
    reserve(v, len.saturating_sub(v.len()))?;
    v.resize(len, value);
    Ok(())
}

/// `len` zero bytes, which the allocator may hand out zeroed already.
pub(crate) fn zeroed(len: usize) -> Result<Vec<u8>, NoRoom> {
    // SAFETY: a zero byte is a `u8`.
    unsafe { zeroed_of(len) }
}

/// `n` elements of all zero bytes.
///
/// # Safety
///
/// `size_of::<T>()` zero bytes are a valid `T`.
pub(crate) unsafe fn zeroed_of<T: Copy>(n: usize) -> Result<Vec<T>, NoRoom> {
    const { assert!(std::mem::size_of::<T>() > 0) };
    if n == 0 {
        return Ok(Vec::new());
    }
    let layout = Layout::array::<T>(n).map_err(|_| NoRoom::of::<T>(n))?;
    // SAFETY: neither `n` nor `T` has size zero.
    let p = unsafe { std::alloc::alloc_zeroed(layout) };
    if p.is_null() {
        return Err(NoRoom::of::<T>(n));
    }
    // SAFETY: `p` is a live allocation of the global allocator with the
    // layout of a `Vec<T>` of capacity `n`, and its zero bytes are `n`
    // elements by this function's contract.
    Ok(unsafe { Vec::from_raw_parts(p.cast(), n, n) })
}

/// The items of `iter`, `n` of them or fewer.
pub(crate) fn collected<T>(n: usize, iter: impl Iterator<Item = T>) -> Result<Vec<T>, NoRoom> {
    let mut v = with_room(n)?;
    v.extend(iter.take(n));
    Ok(v)
}

/// [`collected`] for items that may fail: up to the first that does.
pub(crate) fn try_collected<T, E: From<NoRoom>>(
    n: usize,
    iter: impl Iterator<Item = Result<T, E>>,
) -> Result<Vec<T>, E> {
    let mut v = with_room(n)?;
    for item in iter.take(n) {
        v.push(item?);
    }
    Ok(v)
}

/// A map of `entries`, a later one in place of an earlier one of its key.
pub(crate) fn map_of<K: Eq + Hash, V>(
    entries: impl ExactSizeIterator<Item = (K, V)>,
) -> Result<HashMap<K, V>, NoRoom> {
    let mut map = HashMap::new();
    map.try_reserve(entries.len())
        .map_err(|_| NoRoom::of::<(K, V)>(entries.len()))?;
    map.extend(entries);
    Ok(map)
}

/// The bytes of `image`, copied when it borrows them.
pub(crate) fn owned(image: Cow<'_, [u8]>) -> Result<Vec<u8>, NoRoom> {
    match image {
        Cow::Borrowed(bytes) => copied(bytes),
        Cow::Owned(bytes) => Ok(bytes),
    }
}

/// `String::from_utf8_lossy(bytes)`, owned.
pub(crate) fn lossy_string(bytes: &[u8]) -> Result<String, NoRoom> {
    let mut out = String::new();
    let refused = |_| NoRoom::of::<u8>(bytes.len());
    out.try_reserve_exact(bytes.len()).map_err(refused)?;
    for chunk in bytes.utf8_chunks() {
        let replaced = if chunk.invalid().is_empty() {
            ""
        } else {
            "\u{FFFD}"
        };
        out.try_reserve(chunk.valid().len() + replaced.len())
            .map_err(refused)?;
        out.push_str(chunk.valid());
        out.push_str(replaced);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lossy_string_is_the_standard_one() {
        for bytes in [
            &b""[..],
            b"plain",
            "h\u{e9}t\u{e9}rog\u{e8}ne".as_bytes(),
            b"\xff",
            b"a\xf0\x90\x80b\xc3",
            b"\xff\xfe\xfd\xfc\xfb\xfa\xf9\xf8 many replacements outgrow the bytes",
        ] {
            assert_eq!(
                lossy_string(bytes).unwrap(),
                String::from_utf8_lossy(bytes),
                "{bytes:?}"
            );
        }
    }

    #[test]
    fn a_length_no_allocator_holds_is_an_error() {
        // Past `isize::MAX` bytes the layout itself is refused, below it the
        // allocator refuses.
        for len in [usize::MAX, isize::MAX as usize, isize::MAX as usize - 4096] {
            let text = format!("cannot allocate {len} bytes");
            assert_eq!(zeroed(len).unwrap_err().to_string(), text);
            assert_eq!(with_room::<u8>(len).unwrap_err().to_string(), text);
            assert_eq!(
                reserve(&mut Vec::<u8>::new(), len).unwrap_err().to_string(),
                text
            );
            assert_eq!(
                resize(&mut Vec::new(), len, 7u8).unwrap_err().to_string(),
                text
            );
        }
        assert_eq!(
            with_room::<u64>(usize::MAX).unwrap_err(),
            NoRoom { bytes: usize::MAX }
        );
    }

    #[test]
    fn what_fits_is_what_vec_makes() {
        assert_eq!(zeroed(0).unwrap(), Vec::<u8>::new());
        assert_eq!(zeroed(3).unwrap(), vec![0u8; 3]);
        assert_eq!(copied(&[1u32, 2]).unwrap(), vec![1, 2]);
        assert_eq!(collected(2, 0..9).unwrap(), vec![0, 1]);
        let mut v = copied(&[1u8]).unwrap();
        append(&mut v, &[2, 3]).unwrap();
        resize(&mut v, 5, 9).unwrap();
        assert_eq!(v, vec![1, 2, 3, 9, 9]);
        resize(&mut v, 1, 0).unwrap();
        assert_eq!(v, vec![1]);
    }
}
