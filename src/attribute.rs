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
use std::sync::{Mutex, PoisonError};

use crate::format::defined::Byte;
use crate::format::messages::attribute::{AttributeEntry, AttributeMessage};
use crate::format::messages::dataspace::DataspaceMessage;
use crate::format::messages::datatype::DatatypeMessage;
use crate::format::reference::Reference;

use crate::error::{Hdf5Error, Result};
use crate::file::{borrow_inner, clone_inner, H5FileInner, SharedInner};
use crate::io::writer::{AttrTarget, AttrValue, Hdf5Writer};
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
    /// The dataspace `H5A_get_space` copies (H5Aint.c:1013 at eeba6ab8),
    /// which every write writes into: the attribute's own, or the one its
    /// [`AttrBuilder`] gave.
    dataspace: DataspaceMessage,
    held: Mutex<Held>,
}

/// What a read through a handle decodes.
#[derive(Clone)]
enum Held {
    /// The attribute as the file holds it, as the handle opened it or as its
    /// last write left it.
    Entry(AttributeEntry),
    /// An [`AttrBuilder`]'s handle, whose attribute no write has created yet:
    /// the first creates it, of the handle's dataspace and the value's type,
    /// replacing one of its name.
    Uncreated,
}

impl Held {
    fn message(&self, name: &str) -> Result<&AttributeMessage> {
        match self {
            Held::Entry(entry) => entry.decoded().map_err(|reason| {
                crate::io::IoError::Unsupported(format!(
                    "attribute '{name}' cannot be decoded: {reason}"
                ))
                .into()
            }),
            Held::Uncreated => Err(Hdf5Error::InvalidState(format!(
                "attribute '{name}' has no value to read until a write creates it"
            ))),
        }
    }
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
        Self::opened(file_inner, Owner::Unmodelled(object), attr_msg)
    }

    /// A handle on `attr_msg`, read from the group at `path`.
    pub(crate) fn new_group(
        file_inner: SharedInner,
        path: String,
        attr_msg: AttributeMessage,
    ) -> Self {
        Self::opened(file_inner, Owner::Group(path), attr_msg)
    }

    /// A handle on `attr_msg`, read from the committed datatype at `path`.
    pub(crate) fn new_datatype(
        file_inner: SharedInner,
        path: String,
        attr_msg: AttributeMessage,
    ) -> Self {
        Self::opened(file_inner, Owner::Datatype(path), attr_msg)
    }

    pub(crate) fn new_live(
        file_inner: SharedInner,
        ds_index: usize,
        attr_msg: AttributeMessage,
    ) -> Self {
        Self::opened(file_inner, Owner::Dataset(ds_index), attr_msg)
    }

    fn opened(file_inner: SharedInner, owner: Owner, message: AttributeMessage) -> Self {
        Self {
            file_inner,
            owner,
            name: message.name.clone(),
            dataspace: message.dataspace.clone(),
            held: Mutex::new(Held::Entry(AttributeEntry::from(message))),
        }
    }

    fn held(&self) -> Held {
        self.held
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The path of the object a read-only file reaches the attribute on.
    fn object(&self) -> Result<&str> {
        match &self.owner {
            Owner::Group(path) | Owner::Datatype(path) | Owner::Unmodelled(path) => Ok(path),
            Owner::Dataset(_) => Err(Hdf5Error::InvalidState(format!(
                "attribute '{}' belongs to a dataset of a write session",
                self.name
            ))),
        }
    }

    /// The values a write gives the attribute: one per element of its
    /// dataspace, as `H5Awrite` takes them (H5Aint.c:853-858 at eeba6ab8).
    /// One of no elements, as the NULL dataspace has, takes none of what it
    /// is given: a stored attribute keeps what it has (`None`), and an
    /// uncreated one is made holding nothing.
    fn values<'v, V>(&self, held: &Held, given: &'v [V], what: &str) -> Result<Option<&'v [V]>> {
        let space = &self.dataspace;
        let n = space.element_count().ok_or_else(|| {
            Hdf5Error::InvalidState(format!(
                "attribute '{}' shape {:?} has more elements than u64",
                self.name, space.dims
            ))
        })?;
        if n == 0 {
            return Ok(match held {
                Held::Entry(_) => None,
                Held::Uncreated => Some(&given[..0]),
            });
        }
        if n != given.len() as u64 {
            return Err(Hdf5Error::InvalidState(format!(
                "attribute '{}' shape {:?} needs {n} {what}, got {}",
                self.name,
                space.dims,
                given.len()
            )));
        }
        Ok(Some(given))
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

    /// Writes `given`, one value per element of the handle's dataspace, by
    /// `write`, handed the writer, the attribute list, what the handle holds
    /// and the values. The handle then holds the attribute as the write left
    /// it, as `H5A__write` keeps the value it wrote for `H5A__read`
    /// (H5Aint.c:912-913, 926 and 769, 799 at eeba6ab8): one created by the
    /// write is the attribute a later write converts into.
    fn write_with<V>(
        &self,
        given: &[V],
        what: &str,
        write: impl FnOnce(&Hdf5Writer, AttrTarget<'_>, &Held, &[V]) -> Result<()>,
    ) -> Result<()> {
        let held = self.held();
        let Some(values) = self.values(&held, given, what)? else {
            return Ok(());
        };
        let inner = borrow_inner(&self.file_inner)?;
        let writer = match &*inner {
            H5FileInner::Writer(writer) => writer,
            H5FileInner::Reader(_) => {
                return Err(Hdf5Error::InvalidState(
                    "cannot write attributes in read mode".into(),
                ))
            }
            H5FileInner::Closed => {
                return Err(Hdf5Error::InvalidState("file is closed".into()));
            }
        };
        let target = self.target(writer)?;
        write(writer, target, &held, values)?;
        let written = writer.live_attribute(target, &self.name)?;
        *self.held.lock().unwrap_or_else(PoisonError::into_inner) = Held::Entry(written);
        Ok(())
    }

    /// Write a scalar value to the attribute.
    ///
    /// For `VarLenUnicode`, this writes a variable-length UTF-8 string
    /// attribute — the string is stored in a global heap and h5py reads it
    /// back as a Python `str` (matching the `VarLenUnicode` type name). An
    /// attribute the handle opened keeps its own string type, as
    /// [`write_string_array`](Self::write_string_array) keeps it.
    pub fn write_scalar(&self, value: &VarLenUnicode) -> Result<()> {
        self.write_string_array(&[&value.0])
    }

    /// Write a string value to the attribute (convenience method).
    pub fn write_string(&self, value: &str) -> Result<()> {
        self.write_scalar(&VarLenUnicode(value.to_string()))
    }

    /// Write a variable-length UTF-8 string **array** attribute.
    ///
    /// `values` holds one element per element of the attribute's dataspace
    /// ([`AttrBuilder::shape`] or the attribute's own), supplied in row-major
    /// order. Every element is stored in one shared global heap collection;
    /// h5py reads the attribute back as a numpy array of Python `str` with
    /// that shape. The string-array counterpart of
    /// [`write_string`](Self::write_string) / [`write_array`](Self::write_array).
    ///
    /// An attribute this handle opened keeps its string type, as `H5Awrite`
    /// converts into it: a variable-length string takes the values as they
    /// are, a fixed-length one cuts or pads each as it declares, and ASCII
    /// strings refuse a value that is not ASCII.
    pub fn write_string_array(&self, values: &[&str]) -> Result<()> {
        self.write_with(
            values,
            "elements",
            |writer, target, held, values| match held {
                Held::Entry(_) => writer.write_attribute_value(target, &self.name, |stored| {
                    string_value(stored, values)
                }),
                Held::Uncreated => Ok(writer.set_vlen_string_array_attribute(
                    target,
                    &self.name,
                    values,
                    &self.dataspace.dims,
                )?),
            },
        )
    }

    /// Write an object-reference attribute — h5py's
    /// `ds.attrs['source'] = f['/data'].ref`.
    ///
    /// `paths` holds one path per element of the attribute's dataspace
    /// ([`AttrBuilder::shape`] or the attribute's own), in row-major order.
    /// Each path names a dataset, a group (`/` is the root group) or a
    /// committed datatype and must already exist; it starts at the object
    /// the attribute belongs to unless it begins with `/`, as
    /// `H5Rcreate_object` starts at its `loc_id`. A dataset or committed
    /// datatype holds no links, so on its attribute `.` names it and no other
    /// relative path names anything. What reaches the file is the target's
    /// object header address, which is assigned when the file is finalized.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("refs.h5").unwrap();
    /// let ds = file.new_dataset::<f32>().shape(&[4]).create("data").unwrap();
    /// let attr = ds.new_attr::<u64>().shape(()).create("self").unwrap();
    /// attr.write_object_references(&["/data"]).unwrap();
    /// ```
    pub fn write_object_references(&self, paths: &[&str]) -> Result<()> {
        self.write_with(paths, "references", |writer, target, held, paths| {
            let joined = match &self.owner {
                Owner::Dataset(index) => {
                    crate::dataset::names_at_dataset(writer, *index, paths.iter().copied())?
                }
                Owner::Group(path) | Owner::Datatype(path) | Owner::Unmodelled(path) => paths
                    .iter()
                    .map(|p| crate::path::join(path, p))
                    .collect::<crate::io::IoResult<Vec<_>>>()?,
            };
            let paths: Vec<&str> = joined.iter().map(String::as_str).collect();
            match held {
                Held::Entry(_) => writer.write_attribute_value(target, &self.name, |stored| {
                    match stored.datatype {
                        DatatypeMessage::Reference {
                            kind: crate::format::messages::datatype::ReferenceKind::Object1,
                            ..
                        } => Ok(AttrValue::ObjectReferences(&paths)),
                        ref other => Err(Hdf5Error::TypeMismatch(format!(
                            "attribute '{}' stores '{other}', which object references do \
                                 not convert to",
                            self.name
                        ))),
                    }
                }),
                Held::Uncreated => Ok(writer.set_object_reference_attribute(
                    target,
                    &self.name,
                    &paths,
                    &self.dataspace.dims,
                )?),
            }
        })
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
        self.write_array(std::slice::from_ref(value))
    }

    /// Write a numeric array attribute.
    ///
    /// `values` holds one value per element of the attribute's dataspace
    /// ([`AttrBuilder::shape`] or the attribute's own; a scalar takes one).
    /// An attribute the handle opened keeps its datatype, a committed one
    /// included, and each value is converted into it as `H5Awrite` converts
    /// it (H5Aint.c:864-904 at eeba6ab8); a created one stores
    /// `T::hdf5_type()` — matching the 1-D `int32` array attributes
    /// AreaDetector writes (e.g. `NDArrayDimOffset`, `Binning`, `Reverse`).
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
        self.write_with(values, "elements", |writer, target, held, values| {
            // Safety: `T: H5Type` is a `Copy` numeric primitive with a defined
            // byte representation. The slice is `values`' own extent and
            // borrows it only for this call.
            let raw = unsafe {
                std::slice::from_raw_parts(values.as_ptr() as *const u8, size_of_val(values))
            };
            match held {
                Held::Entry(_) => writer.write_attribute_value(target, &self.name, |stored| {
                    let image = crate::dataset::converted_image(
                        &T::hdf5_type(),
                        raw,
                        values.len(),
                        &stored.datatype,
                        || Ok(stored.data.clone()),
                    )?;
                    Ok(AttrValue::Image(image.into_owned()))
                }),
                Held::Uncreated => Ok(writer.set_attribute(
                    target,
                    AttributeMessage {
                        name: self.name.clone(),
                        cset: 0,
                        datatype: T::hdf5_type(),
                        dataspace: self.dataspace.clone(),
                        data: raw.to_vec(),
                    },
                )?),
            }
        })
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
        let held = self.held();
        let attr = held.message(&self.name)?;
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
        let es = crate::types::element_width::<T>()?;
        if data.len() < es {
            return Err(Hdf5Error::TypeMismatch(format!(
                "attribute data {} bytes, need {} for type",
                data.len(),
                es
            )));
        }
        // Safety: `es` is `size_of::<T>()`, `data` holds that many bytes, and
        // any `size_of::<T>()` bytes are a valid `T`.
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
        let held = self.held();
        let attr = held.message(&self.name)?;
        let kind = crate::dataset::numeric::classify(&attr.datatype)?;
        // `attr.data` is the stored image, which a dataset read gets from
        // the reader already unpacked; `classify` describes the unpacked one.
        crate::dataset::numeric::read(kind, attr.data.len(), |image| {
            Byte::copy_in(image, &attr.data);
            // SAFETY: every byte was just stored to.
            let image = unsafe { Byte::written_mut(image) };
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
        let held = self.held();
        let message = held.message(&self.name)?;
        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Reader(reader) => {
                Ok(reader.attr_on(self.object()?, message)?.string_value()?)
            }
            H5FileInner::Writer(writer) => writer
                .read_live_object(crate::io::writer::LiveObject::File, |reader| {
                    Ok(reader.attr_in_file(reader, message).string_value()?)
                }),
            H5FileInner::Closed => {
                // No reader available, so a variable-length value cannot be
                // resolved through the heap — but a fixed-length one is right
                // here, and its padding rule is read the same way it is on the
                // reader path.
                Ok(crate::io::reader::fixed_string_attr_value(message)?)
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
        let held = self.held();
        let message = held.message(&self.name)?;
        crate::dataset::decode_strings(
            &message.datatype,
            lossy,
            "attributes",
            || {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Reader(reader) => {
                        Ok(reader.attr_on(self.object()?, message)?.vlen_objects()?)
                    }
                    H5FileInner::Writer(writer) => writer
                        .read_live_object(crate::io::writer::LiveObject::File, |reader| {
                            Ok(reader.attr_in_file(reader, message).vlen_objects()?)
                        }),
                    H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
                }
            },
            || Ok(message.data.clone()),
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
    /// Returns an error for a handle from [`AttrBuilder::create`] before a
    /// write creates its attribute.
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
        Ok(self
            .held()
            .message(&self.name)?
            .datatype
            .located()
            .into_owned())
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
        Ok(self.dataspace.dims.clone())
    }

    /// Whether the attribute has the NULL dataspace (h5py's `Empty`): no
    /// elements at all, distinct from a scalar attribute (one element) though
    /// both have an empty [`shape`](Self::shape).
    ///
    /// A handle from [`AttrBuilder::create`] is never NULL.
    pub fn is_null(&self) -> Result<bool> {
        Ok(self.dataspace.is_null())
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
        let held = self.held();
        let message = held.message(&self.name)?;
        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Reader(reader) => {
                Ok(reader.attr_on(self.object()?, message)?.references()?)
            }
            H5FileInner::Writer(writer) => writer
                .read_live_object(crate::io::writer::LiveObject::File, |reader| {
                    Ok(reader.attr_in_file(reader, message).references()?)
                }),
            H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }

    /// Read the raw attribute data bytes.
    pub fn read_raw(&self) -> Result<Vec<u8>> {
        Ok(self.held().message(&self.name)?.data.clone())
    }
}

/// The value `values` give an attribute stored as `stored`, written as a
/// libhdf5 caller writes C strings of the stored character set, which an
/// ASCII value fits either way: a variable-length string keeps its type,
/// and a fixed-length one takes each through `H5T__conv_s_s`, cut or padded
/// as it declares (H5Tconv_string.c:165-245 at eeba6ab8). A value that is
/// not ASCII for ASCII strings, and any for a type of another class, are
/// refused.
fn string_value<'v>(stored: &AttributeMessage, values: &'v [&'v str]) -> Result<AttrValue<'v>> {
    let refuse = |why: String| {
        Err(Hdf5Error::TypeMismatch(format!(
            "attribute '{}' stores '{}', {why}",
            stored.name, stored.datatype
        )))
    };
    let charset = match stored.datatype {
        DatatypeMessage::VarLenString { charset, .. }
        | DatatypeMessage::FixedString { charset, .. } => charset,
        _ => return refuse("which strings do not convert to".into()),
    };
    match charset {
        0 => {
            if let Some(value) = values.iter().find(|v| !v.is_ascii()) {
                return refuse(format!("ASCII, which {value:?} is not"));
            }
        }
        1 => {}
        _ => return refuse(format!("of character set {charset}, which strings are not")),
    }
    if let DatatypeMessage::VarLenString { .. } = stored.datatype {
        return Ok(AttrValue::VlenStrings(values));
    }
    let width = values.iter().map(|v| v.len()).max().unwrap_or(0) + 1;
    let mut host = vec![0; values.len() * width];
    for (slot, value) in host.chunks_exact_mut(width).zip(values) {
        slot[..value.len()].copy_from_slice(value.as_bytes());
    }
    let mem = DatatypeMessage::FixedString {
        size: u32::try_from(width).map_err(|_| {
            Hdf5Error::InvalidState(format!("a string of {} bytes is too long", width - 1))
        })?,
        padding: 0,
        charset,
    };
    let image =
        crate::dataset::converted_image(&mem, &host, values.len(), &stored.datatype, || {
            Ok(stored.data.clone())
        })?;
    Ok(AttrValue::Image(image.into_owned()))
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
    /// for an array attribute (e.g. `[3]` for a 1-D array of length 3). Every
    /// write through the handle writes this shape, and takes one value per
    /// element of it: [`write_scalar`](H5Attribute::write_scalar) and
    /// [`write_numeric`](H5Attribute::write_numeric) one, which a `[3]`
    /// shape refuses.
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
        crate::path::require_name(name)?;
        Ok(H5Attribute {
            file_inner: clone_inner(self.file_inner),
            owner: self.owner,
            name: name.to_string(),
            dataspace: DataspaceMessage::extent(&self.dims, None)?,
            held: Mutex::new(Held::Uncreated),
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
