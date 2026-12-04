use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// The interpreters under test when `RUST_HDF5_TEST_PYTHON` is unset: h5py
/// on libhdf5 1.14.6 and on 2.0 here, and the macOS install.
const PINNED_PYTHONS: [&str; 3] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
];

const RUN_LIMIT: Duration = Duration::from_secs(15);

fn named_pythons() -> Vec<PathBuf> {
    match std::env::var_os("RUST_HDF5_TEST_PYTHON") {
        Some(list) => std::env::split_paths(&list).collect(),
        None => PINNED_PYTHONS.iter().map(PathBuf::from).collect(),
    }
}

/// The interpreters `check` runs under: `RUST_HDF5_TEST_PYTHON` read as a
/// path list, else the pinned ones, keeping those present. With none,
/// stderr says `check` is skipped.
pub fn pythons(check: &str) -> Vec<PathBuf> {
    let named = named_pythons();
    let found: Vec<PathBuf> = named.iter().filter(|py| py.is_file()).cloned().collect();
    if found.is_empty() {
        eprintln!("skipping {check}: none of the interpreters {named:?} is present");
    }
    found
}

/// The version of the libhdf5 `py`'s h5py runs on, such as `1.14.6`.
pub fn libhdf5_version(py: &Path) -> String {
    run_python(py, |c| {
        c.args(["-c", "import h5py; print(h5py.version.hdf5_version)"])
    })
    .trim()
    .to_owned()
}

/// `pythons(check)`, each with the plugin folder `HDF5PLUGIN_PLUGINS` hands
/// it: that of the first with hdf5plugin installed. With no folder, none,
/// and stderr says `check` is skipped.
pub fn hdf5plugin_pythons(check: &str) -> Vec<(PathBuf, PathBuf)> {
    let found = pythons(check);
    let Some(dir) = found.iter().find_map(|py| {
        let out = run_with_limit(Command::new(py).args([
            "-I",
            "-c",
            "import hdf5plugin; print(hdf5plugin.PLUGIN_PATH)",
        ]));
        out.status
            .success()
            .then(|| PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()))
    }) else {
        if !found.is_empty() {
            eprintln!("skipping {check}: none of the interpreters {found:?} has hdf5plugin");
        }
        return Vec::new();
    };
    found.into_iter().map(|py| (py, dir.clone())).collect()
}

/// Runs `py -I` with the script, arguments and settings `cmd` gives it, and
/// returns its stdout. It panics with stderr when the run fails.
pub fn run_python(py: &Path, cmd: impl FnOnce(&mut Command) -> &mut Command) -> String {
    let mut command = Command::new(py);
    command.arg("-I");
    let out = run_with_limit(cmd(&mut command));
    assert!(
        out.status.success(),
        "{}: {}: {}",
        py.display(),
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// Runs `cmd` to its end and returns its output, whatever its exit. A run
/// still going after 15 s is killed, and this panics with its stderr.
pub fn run_with_limit(cmd: &mut Command) -> Output {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("{:?}: {e}", cmd.get_program()));
    let stdout = drain(child.stdout.take().unwrap());
    let stderr = drain(child.stderr.take().unwrap());
    let deadline = Instant::now() + RUN_LIMIT;
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status);
        }
        if Instant::now() >= deadline {
            child.kill().ok();
            child.wait().ok();
            break None;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let stdout = stdout.join().unwrap();
    let stderr = stderr.join().unwrap();
    let Some(status) = status else {
        panic!(
            "{:?}: killed after {RUN_LIMIT:?}: {}",
            cmd.get_program(),
            String::from_utf8_lossy(&stderr)
        );
    };
    Output {
        status,
        stdout,
        stderr,
    }
}

fn drain(mut pipe: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        pipe.read_to_end(&mut bytes).ok();
        bytes
    })
}

/// A libhdf5 command-line tool of the install under test: the first found in
/// `RUST_HDF5_TEST_BINDIR`, beside the first test interpreter, then on
/// `PATH`. A pip h5py ships no tools, so its run needs the directory named.
/// Without one, stderr says the check is skipped.
pub fn h5_tool(name: &str) -> Option<PathBuf> {
    let python = named_pythons().into_iter().find(|py| py.is_file());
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
