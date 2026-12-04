//! The in-crate tests' copy of the rule `tests/common/mod.rs` gives the
//! integration tests for finding and running libhdf5's interpreters.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// `RUST_HDF5_TEST_PYTHON` read as a path list, else the pinned
/// interpreters, keeping those present. With none, stderr says `check` is
/// skipped.
pub(crate) fn pythons(check: &str) -> Vec<PathBuf> {
    let named: Vec<PathBuf> = match std::env::var_os("RUST_HDF5_TEST_PYTHON") {
        Some(list) => std::env::split_paths(&list).collect(),
        None => [
            "/home/stevek/micromamba/envs/tomo/bin/python",
            "/home/stevek/micromamba/envs/h5py316/bin/python",
            "/Users/stevek/mamba/envs/bs2026.1/bin/python",
        ]
        .map(PathBuf::from)
        .into(),
    };
    let found: Vec<PathBuf> = named.iter().filter(|py| py.is_file()).cloned().collect();
    if found.is_empty() {
        eprintln!("skipping {check}: none of the interpreters {named:?} is present");
    }
    found
}

/// The stdout of `py -I args`, killed after 15 s; panics with stderr when
/// the run fails. Nothing drains the pipes until the run ends, so its output
/// must fit in them.
pub(crate) fn run_python(py: &Path, args: &[&OsStr]) -> String {
    let mut child = Command::new(py)
        .arg("-I")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            child.kill().ok();
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}: {}: {}",
        py.display(),
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}
