//! Committed (named) datatypes.
//!
//! `H5Tcommit` writes a datatype into the file as an object of its own, with
//! a name and an object header, so that many datasets and attributes can be
//! declared to share one type. It is the third kind of object the HDF5 model
//! has, beside groups and datasets — h5py hands it back as a `Datatype`, and
//! a file that has one lists a name that is neither a group nor a dataset.
//!
//! This crate reads them: see [`H5File::named_datatype`] and
//! [`H5Group::named_datatype`].
//!
//! [`H5File::named_datatype`]: crate::file::H5File::named_datatype
//! [`H5Group::named_datatype`]: crate::group::H5Group::named_datatype

use crate::attribute::H5Attribute;
use crate::error::{Hdf5Error, Result};
use crate::file::{borrow_inner, clone_inner, H5FileInner, SharedInner};
use crate::format::messages::datatype::DatatypeMessage;

/// A handle to a committed (named) datatype in a file open for reading.
///
/// Obtained from [`H5File::named_datatype`](crate::file::H5File::named_datatype)
/// or [`H5Group::named_datatype`](crate::group::H5Group::named_datatype).
pub struct H5NamedDatatype {
    file_inner: SharedInner,
    /// The tree path that path leads to in the file it landed in, which every
    /// operation through this handle goes by.
    path: String,
    /// The path this handle was opened by, from the root, as `H5Iget_name`
    /// gives it.
    name: String,
}

impl H5NamedDatatype {
    /// Opens what `rel`, from the handle named `parent`, leads to; `path` is
    /// where that is in `file_inner`.
    pub(crate) fn open(
        file_inner: SharedInner,
        path: String,
        parent: &str,
        rel: &str,
    ) -> Result<Self> {
        let landing = crate::file::land(&file_inner, &path)?;
        let name = landing.name_from(parent, rel);
        let (file_inner, path) = (landing.cell, landing.path);
        let path = match &*borrow_inner(&file_inner)? {
            H5FileInner::Reader(reader) => reader.canonical_path(&path),
            H5FileInner::Writer(writer) => {
                let path = writer.resolve_path(&path)?;
                if writer.is_kept(&path) {
                    writer.open_kept(&path)?;
                } else {
                    writer.record_groups_on(&path);
                }
                path
            }
            H5FileInner::Closed => path,
        };
        let handle = Self {
            file_inner,
            path,
            name,
        };
        handle.with_reader(|reader, name| Ok(reader.named_datatype_info(name).map(drop)?))?;
        Ok(handle)
    }

    /// The path this datatype was opened by, from the root, as `H5Iget_name`
    /// gives it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The committed type itself.
    ///
    /// # Errors
    ///
    /// [`Hdf5Error::Unsupported`] when the object is a committed datatype
    /// whose type this crate cannot decode — the object is still listed and
    /// still opens, because the name is in the file either way.
    pub fn datatype(&self) -> Result<DatatypeMessage> {
        self.with_reader(|reader, name| Ok(reader.named_datatype(name)?.clone()))
    }

    /// The names of the attributes attached to this committed datatype.
    pub fn attr_names(&self) -> Result<Vec<String>> {
        self.with_reader(|reader, name| Ok(reader.named_datatype_attr_names(name)?))
    }

    /// Open one attribute of this committed datatype by name.
    pub fn attr(&self, attr_name: &str) -> Result<H5Attribute> {
        let msg = self.with_reader(|reader, name| {
            Ok(reader
                .named_datatype_attr(name, attr_name)?
                .message()
                .clone())
        })?;
        Ok(H5Attribute::new_reader(
            clone_inner(&self.file_inner),
            self.path.clone(),
            msg,
        ))
    }

    /// This committed datatype's own object-header attribute count — the
    /// equivalent of `h5py.h5o.get_info(o.id).num_attrs`.
    pub fn header_attr_count(&self) -> Result<u64> {
        self.with_reader(|reader, name| Ok(reader.named_datatype_header_attr_count(name)?))
    }

    /// Run `f` against the reader behind this handle.
    fn with_reader<T>(
        &self,
        mut f: impl FnMut(&crate::io::reader::Hdf5Reader, &str) -> Result<T>,
    ) -> Result<T> {
        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Reader(reader) => f(reader, &self.path),
            H5FileInner::Writer(writer) if writer.is_kept(&self.path) => {
                writer.read_kept(&self.path, f)
            }
            H5FileInner::Writer(writer) => writer.read_live_object(
                crate::io::writer::LiveObject::NamedDatatype(&self.path),
                |reader| f(reader, &self.path),
            ),
            H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }
}
