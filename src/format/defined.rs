//! Buffers whose bytes their writer defines, claimed without zeroing them
//! first, as libhdf5's filters `H5MM_malloc` theirs.

use std::mem::MaybeUninit;

/// A byte of the room a writer fills: an initialized `u8`, or a
/// `MaybeUninit<u8>` of a fresh buffer, which is stored to and never read
/// before it is.
pub(crate) trait Byte: Copy + Send + Sync {
    fn of(v: u8) -> Self;

    /// `dst` set to `src`, of the same length.
    fn copy_in(dst: &mut [Self], src: &[u8]);

    /// `dst` as bytes, for a writer that takes only initialized ones: fresh
    /// ones are zeroed first.
    #[cfg(any(feature = "blosc", feature = "zstd"))]
    fn init(dst: &mut [Self]) -> &mut [u8];

    /// `s` as the bytes stored to it.
    ///
    /// # Safety
    ///
    /// Every byte of `s` has been stored to.
    #[cfg(feature = "blosc")]
    unsafe fn written(s: &[Self]) -> &[u8];

    /// `s` as the bytes stored to it, to change in place.
    ///
    /// # Safety
    ///
    /// Every byte of `s` has been stored to.
    #[cfg(feature = "blosc")]
    unsafe fn written_mut(s: &mut [Self]) -> &mut [u8];

    /// `dst` as room for a writer that stores to fresh bytes.
    ///
    /// # Safety
    ///
    /// Nothing but initialized bytes is stored through the result.
    #[cfg(feature = "deflate")]
    unsafe fn as_uninit(dst: &mut [Self]) -> &mut [MaybeUninit<u8>];

    /// `buf` as room of this kind.
    ///
    /// # Safety
    ///
    /// Nothing but initialized bytes is stored through the result.
    #[cfg(all(feature = "blosc", feature = "parallel"))]
    unsafe fn room(buf: &mut [u8]) -> &mut [Self];
}

impl Byte for u8 {
    #[inline(always)]
    fn of(v: u8) -> Self {
        v
    }

    #[inline(always)]
    fn copy_in(dst: &mut [Self], src: &[u8]) {
        dst.copy_from_slice(src);
    }

    #[cfg(any(feature = "blosc", feature = "zstd"))]
    #[inline(always)]
    fn init(dst: &mut [Self]) -> &mut [u8] {
        dst
    }

    #[cfg(feature = "blosc")]
    #[inline(always)]
    unsafe fn written(s: &[Self]) -> &[u8] {
        s
    }

    #[cfg(feature = "blosc")]
    #[inline(always)]
    unsafe fn written_mut(s: &mut [Self]) -> &mut [u8] {
        s
    }

    #[cfg(feature = "deflate")]
    #[inline(always)]
    unsafe fn as_uninit(dst: &mut [Self]) -> &mut [MaybeUninit<u8>] {
        // SAFETY: same layout; the caller stores only initialized bytes.
        unsafe { &mut *(dst as *mut [u8] as *mut [MaybeUninit<u8>]) }
    }

    #[cfg(all(feature = "blosc", feature = "parallel"))]
    #[inline(always)]
    unsafe fn room(buf: &mut [u8]) -> &mut [Self] {
        buf
    }
}

impl Byte for MaybeUninit<u8> {
    #[inline(always)]
    fn of(v: u8) -> Self {
        MaybeUninit::new(v)
    }

    #[inline(always)]
    fn copy_in(dst: &mut [Self], src: &[u8]) {
        // SAFETY: same layout, and a shared view stores nothing.
        dst.copy_from_slice(unsafe { &*(src as *const [u8] as *const [MaybeUninit<u8>]) });
    }

    #[cfg(any(feature = "blosc", feature = "zstd"))]
    #[inline(always)]
    fn init(dst: &mut [Self]) -> &mut [u8] {
        dst.fill(MaybeUninit::new(0));
        // SAFETY: every byte was just stored to.
        unsafe { &mut *(dst as *mut [MaybeUninit<u8>] as *mut [u8]) }
    }

    #[cfg(feature = "blosc")]
    #[inline(always)]
    unsafe fn written(s: &[Self]) -> &[u8] {
        // SAFETY: the caller's contract.
        unsafe { &*(s as *const [MaybeUninit<u8>] as *const [u8]) }
    }

    #[cfg(feature = "blosc")]
    #[inline(always)]
    unsafe fn written_mut(s: &mut [Self]) -> &mut [u8] {
        // SAFETY: the caller's contract.
        unsafe { &mut *(s as *mut [MaybeUninit<u8>] as *mut [u8]) }
    }

    #[cfg(feature = "deflate")]
    #[inline(always)]
    unsafe fn as_uninit(dst: &mut [Self]) -> &mut [MaybeUninit<u8>] {
        dst
    }

    #[cfg(all(feature = "blosc", feature = "parallel"))]
    #[inline(always)]
    unsafe fn room(buf: &mut [u8]) -> &mut [Self] {
        // SAFETY: same layout; the caller stores only initialized bytes.
        unsafe { &mut *(buf as *mut [u8] as *mut [MaybeUninit<u8>]) }
    }
}

/// Working room one stage of a filter fills and the next reads, grown
/// without zeroing.
#[derive(Default)]
pub(crate) struct Room(Vec<MaybeUninit<u8>>);

impl Room {
    /// The first `len` bytes, the room grown to hold them.
    pub(crate) fn get(&mut self, len: usize) -> &mut [MaybeUninit<u8>] {
        if self.0.len() < len {
            self.0.reserve(len - self.0.len());
            // SAFETY: `reserve` made the room, and a `MaybeUninit<u8>`
            // needs no initializing.
            unsafe { self.0.set_len(len) };
        }
        &mut self.0[..len]
    }

    /// The first `len` bytes, as stored.
    ///
    /// # Safety
    ///
    /// Every one of them has been stored to.
    pub(crate) unsafe fn written(&self, len: usize) -> &[u8] {
        let s = &self.0[..len];
        // SAFETY: the caller's contract.
        unsafe { &*(s as *const [MaybeUninit<u8>] as *const [u8]) }
    }
}

/// Append to `out` the bytes `write` stores at the front of `room` fresh
/// ones, and return how many it reports.
///
/// # Safety
///
/// `write` may return `Ok(n)` only once it has stored to the first `n`
/// bytes of its window. A `write` that fails or panics appends nothing.
pub(crate) unsafe fn append_defined<E>(
    out: &mut Vec<u8>,
    room: usize,
    write: impl FnOnce(&mut [MaybeUninit<u8>]) -> Result<usize, E>,
) -> Result<usize, E> {
    out.reserve(room);
    let n = write(&mut out.spare_capacity_mut()[..room])?;
    assert!(n <= room, "{n} bytes defined in a window of {room}");
    // SAFETY: the caller's contract: the first `n` bytes are stored to.
    unsafe { out.set_len(out.len() + n) };
    Ok(n)
}
