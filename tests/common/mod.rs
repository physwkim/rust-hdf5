use std::path::{Path, PathBuf};

/// A libhdf5 command-line tool of the install under test: from
/// `RUST_HDF5_TEST_BINDIR` when set, else beside the interpreter `py`. A pip
/// h5py ships no tools, so its run needs the directory named.
pub fn h5_tool(py: &str, name: &str) -> Option<PathBuf> {
    let dir = match std::env::var_os("RUST_HDF5_TEST_BINDIR") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(py).parent()?.to_path_buf(),
    };
    let tool = dir.join(name);
    tool.exists().then_some(tool)
}
