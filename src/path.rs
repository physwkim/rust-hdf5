//! Object paths as libhdf5 walks them.

/// The links `path` steps through, in order, as `H5G__traverse_real` takes
/// them (H5Gtraverse.c:540-555 at eeba6ab8): `H5G__component` skips every
/// `/`, so a doubled, leading or trailing one steps nowhere, and a `.` is no
/// step at all. Any other component, `..` included, is a link name.
pub(crate) fn components(path: &str) -> impl Iterator<Item = &str> {
    path.split('/').filter(|c| !c.is_empty() && *c != ".")
}
