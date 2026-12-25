//! Mapping from Rust types to HDF5 datatype messages.

use std::borrow::Cow;
use std::ops::Range;

use crate::format::alloc::zeroed;
use crate::format::messages::datatype::DatatypeMessage;

/// Trait for Rust types that have a corresponding HDF5 datatype.
///
/// The library provides implementations for all standard numeric types,
/// [`HBool`], [`Complex32`] and [`Complex64`]. A typed read copies the stored
/// bytes straight into a `[Self]`, checking only that their sizes match, so
/// implementing it for another type is `unsafe`; a safe impl is refused:
///
/// ```compile_fail,E0200
/// use rust_hdf5::{DatatypeMessage, H5Type};
///
/// #[derive(Clone, Copy)]
/// #[repr(transparent)]
/// struct Celsius(f32);
///
/// impl H5Type for Celsius {
///     fn hdf5_type() -> DatatypeMessage {
///         DatatypeMessage::f32_type()
///     }
///     fn element_size() -> usize {
///         4
///     }
/// }
/// ```
///
/// `element_size()` must return `size_of::<Self>()`, and `hdf5_type()` must
/// describe `Self`'s in-memory layout, every member at the offset and in the
/// byte order `Self` holds it. The crate refuses a size or a datatype that
/// does not fit in `Self`; a description wrong otherwise reads and writes
/// wrong values.
///
/// # Safety
///
/// - Any `size_of::<Self>()` bytes form a valid `Self`, so `Self` has no
///   `bool`, enum, `char` or reference fields.
/// - Every byte `hdf5_type()` describes is initialized in every `Self`, since
///   a typed write reads it: a field's byte, never padding, and never part of
///   a `MaybeUninit` or union field, so not `struct Lazy(MaybeUninit<u64>)`
///   described as a `u64`.
pub unsafe trait H5Type: Sized + Copy + 'static {
    /// Return the HDF5 datatype message describing this type.
    fn hdf5_type() -> DatatypeMessage;

    /// Return the size of a single element in bytes.
    fn element_size() -> usize;
}

/// `size_of::<T>()`, refused when `T::element_size()` claims another width;
/// every byte view over a `[T]` is sized by the former.
pub(crate) fn element_width<T: H5Type>() -> crate::Result<usize> {
    let width = size_of::<T>();
    match T::element_size() {
        claimed if claimed == width => Ok(width),
        claimed => Err(crate::Hdf5Error::TypeMismatch(format!(
            "{} claims {claimed}-byte elements but is {width} bytes",
            std::any::type_name::<T>()
        ))),
    }
}

/// The image of `values` as `T::hdf5_type()` elements: their own bytes when
/// the datatype describes every byte of `T`, otherwise each described byte
/// over zeros, since a byte no member describes is padding and holds no value.
/// Refuses a `T` whose `element_size()` or datatype does not fit in it.
pub(crate) fn described_image<T: H5Type>(values: &[T]) -> crate::Result<Cow<'_, [u8]>> {
    let size = element_width::<T>()?;
    let datatype = T::hdf5_type();
    let described = match described_ranges(&datatype) {
        Some(ranges) if datatype.element_size() as usize == size => ranges,
        _ => {
            return Err(crate::Hdf5Error::TypeMismatch(format!(
                "{} is {size} bytes, which its datatype {datatype} does not fit",
                std::any::type_name::<T>()
            )))
        }
    };
    let base = values.as_ptr().cast::<u8>();
    if covers(&described, size) {
        // SAFETY: every byte of `T` is described, so each is initialized
        // (`H5Type`'s contract); the extent is the slice's own.
        let bytes = unsafe { std::slice::from_raw_parts(base, size_of_val(values)) };
        return Ok(Cow::Borrowed(bytes));
    }
    let mut image = zeroed(size_of_val(values))?;
    for (i, element) in image.chunks_exact_mut(size).enumerate() {
        for range in &described {
            // SAFETY: a described range ends within `size`, as checked above,
            // so it is inside element `i` of `values`, and its bytes are
            // initialized (`H5Type`'s contract).
            let bytes = unsafe {
                std::slice::from_raw_parts(base.add(i * size + range.start), range.len())
            };
            element[range.clone()].copy_from_slice(bytes);
        }
    }
    Ok(Cow::Owned(image))
}

/// The bytes of one `datatype` element that its members, or its base,
/// describe, sorted and merged; `None` when one reaches past the element.
fn described_ranges(datatype: &DatatypeMessage) -> Option<Vec<Range<usize>>> {
    let size = datatype.element_size() as usize;
    let mut ranges: Vec<Range<usize>> = match datatype {
        DatatypeMessage::Compound { members, .. } => {
            let mut ranges = Vec::new();
            for m in members {
                let at = m.offset as usize;
                for r in described_ranges(&m.datatype)? {
                    ranges.push(at.checked_add(r.start)?..at.checked_add(r.end)?);
                }
            }
            ranges
        }
        DatatypeMessage::Array { dims, base } => {
            let width = base.element_size() as usize;
            let count = dims
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d as usize))?;
            let all = count.checked_mul(width)?;
            let each = described_ranges(base)?;
            if covers(&each, width) {
                std::iter::once(0..all).collect()
            } else if all > size {
                return None;
            } else {
                (0..count)
                    .flat_map(|i| {
                        each.iter()
                            .map(move |r| r.start + i * width..r.end + i * width)
                    })
                    .collect()
            }
        }
        _ => std::iter::once(0..size).collect(),
    };
    if ranges.iter().any(|r| r.end > size) {
        return None;
    }
    ranges.sort_by_key(|r| r.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for r in ranges.into_iter().filter(|r| !r.is_empty()) {
        match merged.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => merged.push(r),
        }
    }
    Some(merged)
}

/// Whether sorted, merged `ranges` cover all `width` bytes.
fn covers(ranges: &[Range<usize>], width: usize) -> bool {
    width == 0 || matches!(ranges, [r] if r.start == 0 && r.end == width)
}

unsafe impl H5Type for u8 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::u8_type()
    }
    fn element_size() -> usize {
        1
    }
}

unsafe impl H5Type for i8 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::i8_type()
    }
    fn element_size() -> usize {
        1
    }
}

unsafe impl H5Type for u16 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::u16_type()
    }
    fn element_size() -> usize {
        2
    }
}

unsafe impl H5Type for i16 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::i16_type()
    }
    fn element_size() -> usize {
        2
    }
}

unsafe impl H5Type for u32 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::u32_type()
    }
    fn element_size() -> usize {
        4
    }
}

unsafe impl H5Type for i32 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::i32_type()
    }
    fn element_size() -> usize {
        4
    }
}

unsafe impl H5Type for u64 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::u64_type()
    }
    fn element_size() -> usize {
        8
    }
}

unsafe impl H5Type for i64 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::i64_type()
    }
    fn element_size() -> usize {
        8
    }
}

unsafe impl H5Type for f32 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::f32_type()
    }
    fn element_size() -> usize {
        4
    }
}

unsafe impl H5Type for f64 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::f64_type()
    }
    fn element_size() -> usize {
        8
    }
}

/// HDF5 boolean type, stored as u8 (0=false, 1=true).
///
/// This is a `Copy` type that can be used with `H5Type`:
/// ```
/// use rust_hdf5::types::HBool;
/// let t: HBool = true.into();
/// let b: bool = t.into();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct HBool(pub u8);

impl From<bool> for HBool {
    fn from(b: bool) -> Self {
        Self(b as u8)
    }
}

impl From<HBool> for bool {
    fn from(h: HBool) -> Self {
        h.0 != 0
    }
}

unsafe impl H5Type for HBool {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::bool_type()
    }
    fn element_size() -> usize {
        1
    }
}

/// Complex number with f32 real and imaginary parts (8 bytes total).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

unsafe impl H5Type for Complex32 {
    fn hdf5_type() -> DatatypeMessage {
        use crate::format::messages::datatype::CompoundMember;
        DatatypeMessage::Compound {
            size: 8,
            members: vec![
                CompoundMember {
                    name: "r".to_string(),
                    offset: 0,
                    datatype: DatatypeMessage::f32_type(),
                },
                CompoundMember {
                    name: "i".to_string(),
                    offset: 4,
                    datatype: DatatypeMessage::f32_type(),
                },
            ],
        }
    }
    fn element_size() -> usize {
        8
    }
}

/// Complex number with f64 real and imaginary parts (16 bytes total).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

unsafe impl H5Type for Complex64 {
    fn hdf5_type() -> DatatypeMessage {
        use crate::format::messages::datatype::CompoundMember;
        DatatypeMessage::Compound {
            size: 16,
            members: vec![
                CompoundMember {
                    name: "r".to_string(),
                    offset: 0,
                    datatype: DatatypeMessage::f64_type(),
                },
                CompoundMember {
                    name: "i".to_string(),
                    offset: 8,
                    datatype: DatatypeMessage::f64_type(),
                },
            ],
        }
    }
    fn element_size() -> usize {
        16
    }
}

/// A description of a compound (struct) type for use with HDF5 datasets.
///
/// Users can build compound types manually to describe structured data.
///
/// # Example
///
/// ```
/// use rust_hdf5::types::CompoundType;
/// use rust_hdf5::format::messages::datatype::{DatatypeMessage, CompoundMember};
///
/// let ct = CompoundType {
///     members: vec![
///         ("x".to_string(), DatatypeMessage::f32_type(), 0),
///         ("y".to_string(), DatatypeMessage::f32_type(), 4),
///     ],
///     total_size: 8,
/// };
/// let dt = ct.to_datatype();
/// assert_eq!(dt.element_size(), 8);
/// ```
#[derive(Debug, Clone)]
pub struct CompoundType {
    /// Members: (name, datatype, byte_offset).
    pub members: Vec<(String, DatatypeMessage, u32)>,
    /// Total size of the compound element in bytes.
    pub total_size: u32,
}

impl CompoundType {
    /// Convert this compound type description to a `DatatypeMessage`.
    pub fn to_datatype(&self) -> DatatypeMessage {
        use crate::format::messages::datatype::CompoundMember;

        let members = self
            .members
            .iter()
            .map(|(name, dt, offset)| CompoundMember {
                name: name.clone(),
                offset: *offset,
                datatype: dt.clone(),
            })
            .collect();

        DatatypeMessage::Compound {
            size: self.total_size,
            members,
        }
    }
}

/// A variable-length Unicode string type.
///
/// This type is used as a marker for the `new_attr` builder API.
/// Internally, attributes with this type use fixed-length string encoding
/// (the string value determines the size), avoiding the complexity of the
/// global heap while maintaining API compatibility with hdf5-metno.
///
/// # Example
///
/// ```no_run
/// use rust_hdf5::types::VarLenUnicode;
///
/// let s: VarLenUnicode = "hello".parse().unwrap();
/// assert_eq!(s.0, "hello");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VarLenUnicode(pub String);

impl std::str::FromStr for VarLenUnicode {
    type Err = std::convert::Infallible;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Ok(Self(s.to_string()))
    }
}

impl From<String> for VarLenUnicode {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for VarLenUnicode {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

impl From<VarLenUnicode> for String {
    fn from(v: VarLenUnicode) -> Self {
        v.0
    }
}

impl std::fmt::Display for VarLenUnicode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u8_type_matches() {
        assert_eq!(u8::element_size(), 1);
        assert_eq!(u8::hdf5_type(), DatatypeMessage::u8_type());
    }

    #[test]
    fn i8_type_matches() {
        assert_eq!(i8::element_size(), 1);
        assert_eq!(i8::hdf5_type(), DatatypeMessage::i8_type());
    }

    #[test]
    fn u16_type_matches() {
        assert_eq!(u16::element_size(), 2);
        assert_eq!(u16::hdf5_type(), DatatypeMessage::u16_type());
    }

    #[test]
    fn i16_type_matches() {
        assert_eq!(i16::element_size(), 2);
        assert_eq!(i16::hdf5_type(), DatatypeMessage::i16_type());
    }

    #[test]
    fn u32_type_matches() {
        assert_eq!(u32::element_size(), 4);
        assert_eq!(u32::hdf5_type(), DatatypeMessage::u32_type());
    }

    #[test]
    fn i32_type_matches() {
        assert_eq!(i32::element_size(), 4);
        assert_eq!(i32::hdf5_type(), DatatypeMessage::i32_type());
    }

    #[test]
    fn u64_type_matches() {
        assert_eq!(u64::element_size(), 8);
        assert_eq!(u64::hdf5_type(), DatatypeMessage::u64_type());
    }

    #[test]
    fn i64_type_matches() {
        assert_eq!(i64::element_size(), 8);
        assert_eq!(i64::hdf5_type(), DatatypeMessage::i64_type());
    }

    #[test]
    fn f32_type_matches() {
        assert_eq!(f32::element_size(), 4);
        assert_eq!(f32::hdf5_type(), DatatypeMessage::f32_type());
    }

    #[test]
    fn f64_type_matches() {
        assert_eq!(f64::element_size(), 8);
        assert_eq!(f64::hdf5_type(), DatatypeMessage::f64_type());
    }

    #[test]
    fn element_size_matches_std_mem() {
        assert_eq!(u8::element_size(), std::mem::size_of::<u8>());
        assert_eq!(i16::element_size(), std::mem::size_of::<i16>());
        assert_eq!(u32::element_size(), std::mem::size_of::<u32>());
        assert_eq!(f64::element_size(), std::mem::size_of::<f64>());
    }
}
