//! `H5Dataset::filters` names each filter as `H5Pget_filter2` names it:
//! by the name its pipeline message stores, else by the one it registers
//! under (H5Pocpl.c:1150-1167 at eeba6ab8); a stored name that no NUL ends
//! is refused as `H5O__pline_decode` refuses it (H5Opline.c:194-197).
//! libhdf5 1.14.6 and 2.0 report the names of the plugin_filter_names
//! fixtures (`fixtures/gen_plugin_filter_names.py`) and of
//! `fixtures/gen_filter_name_report.py`'s patched copies.

pub mod common;

use rust_hdf5::H5File;

const DATASETS: [&str; 7] = ["gzip", "bzip2", "lzf", "blosc", "lz4", "bshuf", "zstd"];

fn python(py: &std::path::Path, plugins: &std::path::Path, script: &str, args: &[&str]) -> String {
    common::run_python(py, |c| {
        c.args(["-c", script])
            .args(args)
            .env("HDF5PLUGIN_PLUGINS", plugins)
    })
}

/// Each dataset's filter names as `H5Pget_filter2` gives them, or why
/// the dataset does not open.
const REPORTED: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
import plugin_filters
plugin_filters.register()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        try:
            dcpl = f[name].id.get_create_plist()
        except Exception as e:
            print(name, "refused:", e)
            continue
        names = [dcpl.get_filter(i)[3].decode() for i in range(dcpl.get_nfilters())]
        print(name, repr(names))
"#;

fn crate_reports(path: &str) -> String {
    let file = H5File::open(path).unwrap();
    let mut out = String::new();
    for name in DATASETS {
        match file.dataset(name).and_then(|d| d.filters()) {
            Ok(filters) => {
                let names: Vec<String> = filters
                    .iter()
                    .map(|f| format!("'{}'", f.name.as_deref().unwrap_or("")))
                    .collect();
                out += &format!("{name} [{}]\n", names.join(", "));
            }
            Err(e) => out += &format!("{name} refused: {e}\n"),
        }
    }
    out
}

#[test]
fn filters_are_named_as_libhdf5_names_them() {
    for path in [
        "tests/fixtures/plugin_filter_names_earliest.h5",
        "tests/fixtures/plugin_filter_names_v110.h5",
        "tests/fixtures/plugin_filter_names_renamed.h5",
        "tests/fixtures/filter_name_report_empty.h5",
    ] {
        let ours = crate_reports(path);
        assert!(!ours.contains("refused"), "{path}: {ours}");
        let mut args = vec![path];
        args.extend(DATASETS);
        for (py, plugins) in common::hdf5plugin_pythons("the libhdf5 check") {
            assert_eq!(
                ours,
                python(&py, &plugins, REPORTED, &args),
                "{} {path}",
                py.display()
            );
        }
    }
    let renamed = crate_reports("tests/fixtures/plugin_filter_names_renamed.h5");
    assert!(
        renamed.contains("bshuf ['Bitshuffle; see https://github.com/kiyo-masui/bitshuffle']"),
        "{renamed}"
    );
    let v110 = crate_reports("tests/fixtures/plugin_filter_names_v110.h5");
    assert!(v110.contains("gzip ['deflate']"), "{v110}");
}

#[test]
fn a_filter_name_no_nul_ends_is_refused() {
    const PATH: &str = "tests/fixtures/filter_name_report_unterminated.h5";
    const SAYS: &str = "filter name not null terminated";
    let ours = crate_reports(PATH);
    for line in ours.lines() {
        assert_eq!(line.starts_with("bshuf"), line.contains(SAYS), "{line}");
    }
    let mut args = vec![PATH];
    args.extend(DATASETS);
    for (py, plugins) in common::hdf5plugin_pythons("the libhdf5 check") {
        let theirs = python(&py, &plugins, REPORTED, &args);
        for (a, b) in ours.lines().zip(theirs.lines()) {
            if a.starts_with("bshuf") {
                assert!(
                    b.starts_with("bshuf refused") && b.contains(SAYS),
                    "{}: {b}",
                    py.display()
                );
            } else {
                assert_eq!(a, b, "{}", py.display());
            }
        }
        assert_eq!(
            ours.lines().count(),
            theirs.lines().count(),
            "{}",
            py.display()
        );
    }
}
