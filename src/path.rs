//! Object paths as libhdf5 walks them.

use crate::io::{IoError, IoResult};

/// The links `path` steps through, in order, as `H5G__traverse_real` takes
/// them (H5Gtraverse.c:540-555 at eeba6ab8): `H5G__component` skips every
/// `/`, so a doubled, leading or trailing one steps nowhere, and a `.` is no
/// step at all. Any other component, `..` included, is a link name.
pub(crate) fn components(path: &str) -> impl Iterator<Item = &str> {
    path.split('/').filter(|c| !c.is_empty() && *c != ".")
}

/// The tree path an object lookup of `path` walks to: its
/// [`components`] joined by `/`, no leading `/`.
pub(crate) fn canonical(path: &str) -> String {
    components(path).collect::<Vec<_>>().join("/")
}

/// The link a link operation on `path` acts on: the canonical path of the
/// group holding it, and its name. `None` when the path's last component is
/// `.` or it has none; libhdf5 then hands the operation the object the walk
/// reached and no link (H5Gtraverse.c:757-763 at eeba6ab8).
pub(crate) fn link(path: &str) -> Option<(String, &str)> {
    let path = path.trim_end_matches('/');
    let (dir, leaf) = path.rsplit_once('/').unwrap_or(("", path));
    match leaf {
        "" | "." => None,
        leaf => Some((canonical(dir), leaf)),
    }
}

/// `name` taken from the group at `base`, as `H5G__traverse_real` starts a
/// walk: an absolute name at the root of the file, any other at the group
/// (H5Gtraverse.c:494-508 at eeba6ab8). An empty `name` is refused
/// ([`require_name`]).
pub(crate) fn join(base: &str, name: &str) -> IoResult<String> {
    require_name(name)?;
    Ok(if name.starts_with('/') {
        name.to_string()
    } else {
        format!("{}/{name}", base.trim_end_matches('/'))
    })
}

/// Refuse an empty name, as every libhdf5 call that takes an object, link
/// or attribute name does before it looks anything up
/// (`H5VL_setup_name_args`, H5VLint.c:2753-2754 at eeba6ab8): the root
/// group is `/` or `.`, and `""` names nothing.
pub(crate) fn require_name(name: &str) -> IoResult<()> {
    if name.is_empty() {
        return Err(IoError::InvalidState(
            "name parameter cannot be an empty string".into(),
        ));
    }
    Ok(())
}
