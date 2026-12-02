//! Attribute support.
//!
//! Attributes are small metadata items attached to datasets (or groups).
//! They are created via the [`AttrBuilder`] API obtained from
//! [`H5Dataset::new_attr`](crate::dataset::H5Dataset::new_attr).
//!
//! # Example
//!
//! ```no_run
//! use rust_hdf5::H5File;
//! use rust_hdf5::types::VarLenUnicode;
//!
//! let file = H5File::create("attrs.h5").unwrap();
//! let ds = file.new_dataset::<f32>().shape(&[10]).create("data").unwrap();
//! let attr = ds.new_attr::<VarLenUnicode>().shape(()).create("units").unwrap();
//! attr.write_scalar(&VarLenUnicode("meters".to_string())).unwrap();
//! ```

use std::marker::PhantomData;

use crate::format::messages::attribute::AttributeMessage;
use crate::format::messages::datatype::DatatypeMessage;
use crate::format::reference::Reference;

use crate::error::{Hdf5Error, Result};
use crate::file::{borrow_inner, borrow_inner_mut, clone_inner, H5FileInner, SharedInner};
use crate::types::VarLenUnicode;

/// The scalar attribute message for a caller-supplied datatype and raw value,
/// which every `set_attr_typed` / `set_*_attr_typed` setter builds. `value`
/// must be exactly one element of `datatype`.
pub(crate) fn typed_scalar_attr(
    name: &str,
    datatype: DatatypeMessage,
    value: Vec<u8>,
) -> Result<AttributeMessage> {
    if value.len() as u64 != u64::from(datatype.element_size()) {
        return Err(Hdf5Error::InvalidState(format!(
            "attribute '{name}' was given {} bytes for a datatype whose element is {}",
            value.len(),
            datatype.element_size()
        )));
    }
    Ok(AttributeMessage::scalar_numeric(name, datatype, value))
}

/// A handle to an HDF5 attribute.
///
/// After creating an attribute via [`AttrBuilder::create`], use
/// [`write_scalar`](Self::write_scalar) or [`write_string`](Self::write_string)
/// to set its value.
///
/// In read mode, use [`read_string`](Self::read_string) to read string attributes.
pub struct H5Attribute {
    file_inner: SharedInner,
    owner: Owner,
    name: String,
    /// The attribute's dimensions (empty = scalar or NULL): given to
    /// [`AttrBuilder::shape`] or read from the attribute, and kept, as
    /// `H5A_get_space` copies the dataspace the attribute was created with
    /// (H5Aint.c:1013 at eeba6ab8). The array writers write them.
    dims: Vec<u64>,
    /// A handle opened on an existing attribute: its decoded message and the
    /// path of the object it was opened on.
    read_attr: Option<Opened>,
}

struct Opened {
    object: String,
    message: AttributeMessage,
}

/// What a write through an attribute handle reaches.
pub(crate) enum Owner {
    /// The write session's dataset at this index.
    Dataset(usize),
    /// The group at this path.
    Group(String),
    /// The committed datatype at this path.
    Datatype(String),
    /// The object at this path, which no dataset of a write session models:
    /// an object the reopen kept by its bytes, or any object of a file open
    /// for reading.
    Unmodelled(String),
}

impl H5Attribute {
    /// A handle on `attr_msg`, read from the object `object` names.
    pub(crate) fn new_reader(
        file_inner: SharedInner,
        object: String,
        attr_msg: AttributeMessage,
    ) -> Self {
        Self {
            file_inner,
            owner: Owner::Unmodelled(object.clone()),
            name: attr_msg.name.clone(),
            dims: attr_msg.dataspace.dims.clone(),
            read_attr: Some(Opened {
                object,
                message: attr_msg,
            }),
        }
    }

    /// A handle on `attr_msg`, read from the group at `path`.
    pub(crate) fn new_group(
        file_inner: SharedInner,
        path: String,
        attr_msg: AttributeMessage,
    ) -> Self {
        Self {
            owner: Owner::Group(path.clone()),
            ..Self::new_reader(file_inner, path, attr_msg)
        }
    }

    /// A handle on `attr_msg`, read from the committed datatype at `path`.
    pub(crate) fn new_datatype(
        file_inner: SharedInner,
        path: String,
        attr_msg: AttributeMessage,
    ) -> Self {
        Self {
            owner: Owner::Datatype(path.clone()),
            ..Self::new_reader(file_inner, path, attr_msg)
        }
    }

    pub(crate) fn new_live(
        file_inner: SharedInner,
        ds_index: usize,
        object: String,
        attr_msg: AttributeMessage,
    ) -> Self {
        Self {
            owner: Owner::Dataset(ds_index),
            ..Self::new_reader(file_inner, object, attr_msg)
        }
    }

    fn message(&self) -> Option<&AttributeMessage> {
        self.read_attr.as_ref().map(|o| &o.message)
    }

    /// Return the attribute name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The attribute list a write through this handle goes to.
    fn target(
        &self,
        writer: &crate::io::writer::Hdf5Writer,
    ) -> Result<crate::io::writer::AttrTarget<'_>> {
        match &self.owner {
            Owner::Dataset(index) => Ok(crate::io::writer::AttrTarget::Dataset(*index)),
            Owner::Group(path) if path == "/" => Ok(crate::io::writer::AttrTarget::Root),
            Owner::Group(path) => Ok(crate::io::writer::AttrTarget::Group(path)),
            Owner::Datatype(path) => Ok(crate::io::writer::AttrTarget::Datatype(path)),
            Owner::Unmodelled(path) if writer.is_kept(path) => {
                Ok(crate::io::writer::AttrTarget::Kept(path))
            }
            Owner::Unmodelled(_) => Err(Hdf5Error::InvalidState(format!(
                "attribute '{}' belongs to no dataset of this write session",
                self.name
            ))),
        }
    }

    /// Write a scalar value to the attribute.
    ///
    /// For `VarLenUnicode`, this writes a variable-length UTF-8 string
    /// attribute — the string is stored in a global heap and h5py reads it
    /// back as a Python `str` (matching the `VarLenUnicode` type name).
    pub fn write_scalar(&self, value: &VarLenUnicode) -> Result<()> {
        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Writer(writer) => {
                writer.set_vlen_string_attribute(self.target(writer)?, &self.name, &value.0)?;
                Ok(())
            }
            H5FileInner::Reader(_) => Err(Hdf5Error::InvalidState(
                "cannot write attributes in read mode".into(),
            )),
            H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }

    /// Write a string value to the attribute (convenience method).
    pub fn write_string(&self, value: &str) -> Result<()> {
        self.write_scalar(&VarLenUnicode(value.to_string()))
    }

    /// Write a variable-length UTF-8 string **array** attribute.
    ///
    /// The attribute is given its shape via [`AttrBuilder::shape`] (any rank;
    /// empty = scalar) and `values` must hold exactly the product of those
    /// dimensions, supplied in row-major order. Every element is stored in one
    /// shared global heap collection; h5py reads the attribute back as a numpy
    /// array of Python `str` with that shape. The string-array counterpart of
    /// [`write_string`](Self::write_string) / [`write_array`](Self::write_array).
    pub fn write_string_array(&self, values: &[&str]) -> Result<()> {
        // Product of an empty shape is 1 (a scalar holds one element).
        let expected = crate::dataset::element_count(&self.dims, "shape")?;
        if values.len() != expected {
            return Err(Hdf5Error::InvalidState(format!(
                "attribute '{}' shape {:?} needs {} elements, got {}",
                self.name,
                self.dims,
                expected,
                values.len()
            )));
        }
        let dims_u64: Vec<u64> = self.dims.to_vec();
        let mut inner = borrow_inner_mut(&self.file_inner)?;
        match &mut *inner {
            H5FileInner::Writer(writer) => {
                writer.set_vlen_string_array_attribute(
                    self.target(writer)?,
                    &self.name,
                    values,
                    &dims_u64,
                )?;
                Ok(())
            }
            H5FileInner::Reader(_) => Err(Hdf5Error::InvalidState(
                "cannot write attributes in read mode".into(),
            )),
            H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }

    /// Write an object-reference attribute — h5py's
    /// `ds.attrs['source'] = f['/data'].ref`.
    ///
    /// The attribute is given its shape via [`AttrBuilder::shape`] (empty =
    /// the scalar shape a single reference takes) and `paths` must hold
    /// exactly the product of those dimensions, in row-major order. Each path
    /// names a dataset or a group (`/` is the root group) and must already
    /// exist; what reaches the file is the target's object header address,
    /// which is assigned when the file is finalized.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("refs.h5").unwrap();
    /// let ds = file.new_dataset::<f32>().shape(&[4]).create("data").unwrap();
    /// let attr = ds.new_attr::<u64>().shape(()).create("self").unwrap();
    /// attr.write_object_references(&["/data"]).unwrap();
    /// ```
    pub fn write_object_references(&self, paths: &[&str]) -> Result<()> {
        // Product of an empty shape is 1 (a scalar holds one element).
        let expected = crate::dataset::element_count(&self.dims, "shape")?;
        if paths.len() != expected {
            return Err(Hdf5Error::InvalidState(format!(
                "attribute '{}' shape {:?} needs {} references, got {}",
                self.name,
                self.dims,
                expected,
                paths.len()
            )));
        }
        let dims_u64: Vec<u64> = self.dims.to_vec();
        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Writer(writer) => {
                writer.set_object_reference_attribute(
                    self.target(writer)?,
                    &self.name,
                    paths,
                    &dims_u64,
                )?;
                Ok(())
            }
            H5FileInner::Reader(_) => Err(Hdf5Error::InvalidState(
                "cannot write attributes in read mode".into(),
            )),
            H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }

    /// Write a numeric scalar attribute.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("num_attr.h5").unwrap();
    /// let ds = file.new_dataset::<f32>().shape(&[10]).create("data").unwrap();
    /// ds.write_raw(&[0.0f32; 10]).unwrap();
    /// let attr = ds.new_attr::<f64>().shape(()).create("scale").unwrap();
    /// attr.write_numeric(&3.14f64).unwrap();
    /// ```
    pub fn write_numeric<T: crate::types::H5Type>(&self, value: &T) -> Result<()> {
        let es = T::element_size();
        let raw = unsafe { std::slice::from_raw_parts(value as *const T as *const u8, es) };
        let attr_msg = AttributeMessage::scalar_numeric(&self.name, T::hdf5_type(), raw.to_vec());

        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Writer(writer) => {
                writer.set_attribute(self.target(writer)?, attr_msg)?;
                Ok(())
            }
            H5FileInner::Reader(_) => Err(Hdf5Error::InvalidState(
                "cannot write attributes in read mode".into(),
            )),
            H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }

    /// Write a numeric array attribute.
    ///
    /// The number of `values` must equal the product of the dimensions set
    /// via [`AttrBuilder::shape`]; if no shape was set the attribute is a
    /// scalar and exactly one value is required. The on-disk datatype is
    /// `T::hdf5_type()` and the dataspace is the simple dataspace described by
    /// the shape — matching the 1-D `int32` array attributes AreaDetector
    /// writes (e.g. `NDArrayDimOffset`, `Binning`, `Reverse`).
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("arr_attr.h5").unwrap();
    /// let ds = file.new_dataset::<f32>().shape(&[10]).create("data").unwrap();
    /// ds.write_raw(&[0.0f32; 10]).unwrap();
    /// let attr = ds.new_attr::<i32>().shape([3]).create("dim_offset").unwrap();
    /// attr.write_array(&[0i32, 4, 8]).unwrap();
    /// ```
    pub fn write_array<T: crate::types::H5Type>(&self, values: &[T]) -> Result<()> {
        // Product of an empty shape is 1 (a scalar holds one element).
        let expected = crate::dataset::element_count(&self.dims, "shape")?;
        if values.len() != expected {
            return Err(Hdf5Error::InvalidState(format!(
                "attribute '{}' shape {:?} needs {} elements, got {}",
                self.name,
                self.dims,
                expected,
                values.len()
            )));
        }

        let es = T::element_size();
        // Safety: `T: H5Type` is a `Copy` numeric primitive with a defined
        // byte representation; `element_size()` matches `size_of::<T>()`. The
        // slice borrows `values` only for this call.
        let raw =
            unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * es) };
        let dims_u64: Vec<u64> = self.dims.to_vec();
        let attr_msg =
            AttributeMessage::array_numeric(&self.name, T::hdf5_type(), &dims_u64, raw.to_vec());

        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Writer(writer) => {
                writer.set_attribute(self.target(writer)?, attr_msg)?;
                Ok(())
            }
            H5FileInner::Reader(_) => Err(Hdf5Error::InvalidState(
                "cannot write attributes in read mode".into(),
            )),
            H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }

    /// Read a numeric scalar attribute.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("num_attr.h5").unwrap();
    /// let ds = file.dataset("data").unwrap();
    /// let attr = ds.attr("scale").unwrap();
    /// let val: f64 = attr.read_numeric().unwrap();
    /// ```
    pub fn read_numeric<T: crate::types::H5Type>(&self) -> Result<T> {
        let attr = self
            .message()
            .ok_or_else(|| Hdf5Error::InvalidState("attribute has no read data".into()))?;
        // The byte image is reinterpreted as `T` below, so the stored
        // datatype must be exactly what `T` writes — the same message
        // `write_numeric` would emit. This is what rejects reading a
        // big-endian or differently-classed attribute as `T` bit-for-bit
        // garbage; a converting read is `read_numeric_as`.
        let expected = T::hdf5_type();
        if *attr.datatype.located() != *expected.located() {
            return Err(Hdf5Error::TypeMismatch(format!(
                "attribute datatype '{}' is not the requested type's datatype '{}'; \
                 use read_numeric_as for a converting read or read_raw for the bytes",
                attr.datatype, expected
            )));
        }
        let data = &attr.data;
        let es = T::element_size();
        if data.len() < es {
            return Err(Hdf5Error::TypeMismatch(format!(
                "attribute data {} bytes, need {} for type",
                data.len(),
                es
            )));
        }
        unsafe {
            let mut val = std::mem::MaybeUninit::<T>::uninit();
            std::ptr::copy_nonoverlapping(data.as_ptr(), val.as_mut_ptr() as *mut u8, es);
            Ok(val.assume_init())
        }
    }

    /// Read a numeric attribute as `T`, converting each element from the
    /// stored datatype — the attribute counterpart of
    /// [`H5Dataset::read_numeric_as`](crate::dataset::H5Dataset::read_numeric_as).
    ///
    /// Returns every element (one for a scalar attribute), with the same
    /// policy: integer → integer is checked and errors with the element index
    /// and value instead of wrapping, `f32` → `f64` widens exactly, and
    /// `f64` → `f32`, float ↔ integer, and non-numeric datatypes are
    /// rejected. Big-endian sources are decoded per the stored byte order,
    /// which [`read_numeric`](Self::read_numeric) refuses.
    pub fn read_numeric_as<T: crate::dataset::ReadNumeric>(&self) -> Result<Vec<T>> {
        let attr = self
            .message()
            .ok_or_else(|| Hdf5Error::InvalidState("attribute has no read data".into()))?;
        let kind = crate::dataset::numeric::classify(&attr.datatype)?;
        // `attr.data` is the stored image, which a dataset read gets from
        // the reader already unpacked; `classify` describes the unpacked one.
        crate::dataset::numeric::read(kind, attr.data.len(), |image| {
            image.copy_from_slice(&attr.data);
            Ok(crate::format::nbit_scaleoffset::apply_datatype_conversion(
                image,
                &attr.datatype,
            )?)
        })
    }

    /// Read the attribute value as a string.
    ///
    /// Handles both fixed-length string attributes and variable-length
    /// string attributes (h5py's default), resolving a vlen value through
    /// the global heap. An array attribute is read by
    /// [`read_strings`](Self::read_strings).
    pub fn read_string(&self) -> Result<String> {
        let opened = self.read_attr.as_ref().ok_or_else(|| {
            Hdf5Error::InvalidState("attribute has no read data (write-mode handle?)".into())
        })?;
        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Reader(reader) => Ok(reader
                .attr_on(&opened.object, &opened.message)?
                .string_value()?),
            H5FileInner::Writer(writer) => {
                writer.read_live_object(crate::io::writer::LiveObject::File, |reader| {
                    Ok(reader
                        .attr_in_file(reader, &opened.message)
                        .string_value()?)
                })
            }
            H5FileInner::Closed => {
                // No reader available, so a variable-length value cannot be
                // resolved through the heap — but a fixed-length one is right
                // here, and its padding rule is read the same way it is on the
                // reader path.
                Ok(crate::io::reader::fixed_string_attr_value(&opened.message)?)
            }
        }
    }

    /// Read a string attribute, fixed-width or variable-length, scalar or
    /// array, as one `String` per element in row-major order (none for the
    /// NULL dataspace), by the padding and character-set rules of
    /// [`H5Dataset::read_strings`](crate::dataset::H5Dataset::read_strings):
    /// an element its character set does not allow is an error naming it.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("labels.h5").unwrap();
    /// let names = file.attr("channels").unwrap().read_strings().unwrap();
    /// ```
    pub fn read_strings(&self) -> Result<Vec<String>> {
        self.read_strings_inner(false)
    }

    /// [`read_strings`](Self::read_strings), but bytes that do not decode
    /// under the attribute's character set become U+FFFD instead of an error,
    /// as [`H5Dataset::read_strings_lossy`](crate::dataset::H5Dataset::read_strings_lossy)
    /// does.
    pub fn read_strings_lossy(&self) -> Result<Vec<String>> {
        self.read_strings_inner(true)
    }

    fn read_strings_inner(&self, lossy: bool) -> Result<Vec<String>> {
        let opened = self.read_attr.as_ref().ok_or_else(|| {
            Hdf5Error::InvalidState("attribute has no read data (write-mode handle?)".into())
        })?;
        crate::dataset::decode_strings(
            &opened.message.datatype,
            lossy,
            "attributes",
            || {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Reader(reader) => Ok(reader
                        .attr_on(&opened.object, &opened.message)?
                        .vlen_objects()?),
                    H5FileInner::Writer(writer) => {
                        writer.read_live_object(crate::io::writer::LiveObject::File, |reader| {
                            Ok(reader
                                .attr_in_file(reader, &opened.message)
                                .vlen_objects()?)
                        })
                    }
                    H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
                }
            },
            || Ok(opened.message.data.clone()),
        )
    }

    /// Return the attribute datatype as parsed from the file (read mode only).
    ///
    /// Mirrors [`H5Dataset::datatype`](crate::dataset::H5Dataset::datatype):
    /// it exposes the full datatype — class (integer vs floating-point vs
    /// string vs compound …), signedness, byte order and bit precision — so
    /// callers mapping an attribute to a NumPy / Arrow dtype need not infer a
    /// type from the byte width, which cannot distinguish `u8` from `i8` (both
    /// 1 byte) or `i32` from `f32` (both 4 bytes).
    ///
    /// # Errors
    ///
    /// Returns an error for a write-mode handle, which carries no decoded
    /// attribute message.
    ///
    /// ```no_run
    /// # use rust_hdf5::{H5File, DatatypeMessage};
    /// let file = H5File::open("data.h5").unwrap();
    /// let ds = file.dataset("image").unwrap();
    /// let attr = ds.attr("scale").unwrap();
    /// match attr.datatype().unwrap() {
    ///     DatatypeMessage::FloatingPoint { size, .. } => println!("float: {size} bytes"),
    ///     other => println!("other type: {other}"),
    /// }
    /// ```
    pub fn datatype(&self) -> Result<DatatypeMessage> {
        self.message()
            .map(|a| a.datatype.located().into_owned())
            .ok_or_else(|| {
                Hdf5Error::InvalidState("attribute has no read data (write-mode handle?)".into())
            })
    }

    /// The attribute's dimensions, as `H5Sget_simple_extent_dims` gives them
    /// for `H5Aget_space` (H5S.c:958-964 at eeba6ab8): empty for a scalar
    /// attribute and for one with the NULL dataspace, which
    /// [`is_null`](Self::is_null) tells apart. A handle from
    /// [`AttrBuilder::create`] has the shape it was given, before and after
    /// a write, as `H5Aget_space` gives the dataspace the attribute was
    /// created with.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("data.h5").unwrap();
    /// let attr = file.dataset("image").unwrap().attr("offsets").unwrap();
    /// assert_eq!(attr.shape().unwrap(), [3]);
    /// ```
    pub fn shape(&self) -> Result<Vec<u64>> {
        Ok(self.dims.clone())
    }

    /// Whether the attribute has the NULL dataspace (h5py's `Empty`): no
    /// elements at all, distinct from a scalar attribute (one element) though
    /// both have an empty [`shape`](Self::shape).
    ///
    /// A handle from [`AttrBuilder::create`] is never NULL.
    pub fn is_null(&self) -> Result<bool> {
        Ok(self.message().is_some_and(|m| m.dataspace.is_null()))
    }

    /// Read a reference attribute's elements, each resolved to the object it
    /// names — the attribute counterpart of
    /// [`H5Dataset::read_references`](crate::dataset::H5Dataset::read_references).
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("refs.h5").unwrap();
    /// let ds = file.dataset("image").unwrap();
    /// let target = ds.attr("source").unwrap().read_references().unwrap();
    /// println!("{:?}", target[0].path());
    /// ```
    pub fn read_references(&self) -> Result<Vec<Reference>> {
        let opened = self.read_attr.as_ref().ok_or_else(|| {
            Hdf5Error::InvalidState("attribute has no read data (write-mode handle?)".into())
        })?;
        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Reader(reader) => Ok(reader
                .attr_on(&opened.object, &opened.message)?
                .references()?),
            H5FileInner::Writer(writer) => writer
                .read_live_object(crate::io::writer::LiveObject::File, |reader| {
                    Ok(reader.attr_in_file(reader, &opened.message).references()?)
                }),
            H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }

    /// Read the raw attribute data bytes.
    pub fn read_raw(&self) -> Result<Vec<u8>> {
        self.message().map(|a| a.data.clone()).ok_or_else(|| {
            Hdf5Error::InvalidState("attribute has no read data (write-mode handle?)".into())
        })
    }
}

/// Shapes accepted by [`AttrBuilder::shape`].
///
/// `()` selects a scalar attribute (rank 0). A slice, array, or `Vec` of
/// `u64` selects a simple dataspace with those dimension sizes — e.g.
/// `[3]` for a 1-D array attribute of length 3.
pub trait AttrShape {
    /// Dimension sizes for the attribute; empty for a scalar.
    fn attr_dims(&self) -> Vec<u64>;
}

impl AttrShape for () {
    fn attr_dims(&self) -> Vec<u64> {
        Vec::new()
    }
}

impl AttrShape for &[u64] {
    fn attr_dims(&self) -> Vec<u64> {
        self.to_vec()
    }
}

impl<const N: usize> AttrShape for [u64; N] {
    fn attr_dims(&self) -> Vec<u64> {
        self.to_vec()
    }
}

impl<const N: usize> AttrShape for &[u64; N] {
    fn attr_dims(&self) -> Vec<u64> {
        self.to_vec()
    }
}

impl AttrShape for Vec<u64> {
    fn attr_dims(&self) -> Vec<u64> {
        self.clone()
    }
}

/// A fluent builder for creating attributes on datasets.
///
/// Obtained from [`H5Dataset::new_attr::<T>()`](crate::dataset::H5Dataset::new_attr).
pub struct AttrBuilder<'a, T> {
    file_inner: &'a SharedInner,
    owner: Owner,
    dims: Vec<u64>,
    _marker: PhantomData<T>,
}

impl<'a, T> AttrBuilder<'a, T> {
    pub(crate) fn new(file_inner: &'a SharedInner, owner: Owner) -> Self {
        Self {
            file_inner,
            owner,
            dims: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// Set the attribute shape.
    ///
    /// Use `()` for a scalar attribute, or an array/slice of dimension sizes
    /// for an array attribute (e.g. `[3]` for a 1-D array of length 3). The
    /// shape is consumed by [`H5Attribute::write_array`]; the scalar writers
    /// ([`write_scalar`](H5Attribute::write_scalar),
    /// [`write_numeric`](H5Attribute::write_numeric)) ignore it.
    #[must_use]
    pub fn shape<S: AttrShape>(mut self, shape: S) -> Self {
        self.dims = shape.attr_dims();
        self
    }

    /// Create the attribute with the given name.
    ///
    /// The attribute is created but does not yet have a value.
    /// Call [`H5Attribute::write_scalar`] or
    /// [`H5Attribute::write_array`] to set the value.
    pub fn create(self, name: &str) -> Result<H5Attribute> {
        Ok(H5Attribute {
            file_inner: clone_inner(self.file_inner),
            owner: self.owner,
            name: name.to_string(),
            dims: self.dims,
            read_attr: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_handle_on_no_session_dataset_refuses_instead_of_indexing() {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_attr_no_dataset_{}.h5",
            std::process::id()
        ));
        let file = crate::H5File::create(&path).unwrap();
        let msg = AttributeMessage::scalar_numeric("a", DatatypeMessage::i32_type(), vec![0; 4]);
        let attr = H5Attribute::new_reader(clone_inner(&file.inner), "/".into(), msg);
        assert!(attr.write_numeric(&1i32).is_err());
        assert!(attr.write_array(&[1i32]).is_err());
        assert!(attr.write_string("x").is_err());
        assert!(attr.write_string_array(&["x"]).is_err());
        assert!(attr.write_object_references(&["/"]).is_err());
        drop(attr);
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }
}
