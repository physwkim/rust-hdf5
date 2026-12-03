use std::path::{Path, PathBuf};

/// Interpreters whose install is the one under test when
/// `RUST_HDF5_TEST_PYTHON` is unset, as the h5py checks pick theirs.
const TEST_PYTHONS: [&str; 2] = [
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
];

/// A libhdf5 command-line tool of the install under test: the first found in
/// `RUST_HDF5_TEST_BINDIR`, beside the test interpreter, then on `PATH`. A
/// pip h5py ships no tools, so its run needs the directory named. Without
/// one, stderr says the check is skipped.
pub fn h5_tool(name: &str) -> Option<PathBuf> {
    let python = match std::env::var_os("RUST_HDF5_TEST_PYTHON") {
        Some(py) => Some(PathBuf::from(py)),
        None => TEST_PYTHONS.iter().map(PathBuf::from).find(|p| p.exists()),
    };
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let tool = std::env::var_os("RUST_HDF5_TEST_BINDIR")
        .map(PathBuf::from)
        .into_iter()
        .chain(
            python
                .as_deref()
                .and_then(Path::parent)
                .map(Path::to_path_buf),
        )
        .chain(
            std::env::var_os("PATH")
                .iter()
                .flat_map(std::env::split_paths),
        )
        .map(|dir| dir.join(&file))
        .find(|tool| tool.is_file());
    if tool.is_none() {
        eprintln!(
            "skipping the {name} check: not in RUST_HDF5_TEST_BINDIR, beside {python:?} or on PATH"
        );
    }
    tool
}
