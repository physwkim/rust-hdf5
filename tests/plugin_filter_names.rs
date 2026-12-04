//! A filter pipeline message names each filter as the library that wrote
//! it registered the filter: `H5O__pline_encode` writes the registered name
//! when the message carries none of its own (H5Opline.c:310-315 at
//! eeba6ab8), in a version-2 message only for a filter at or above
//! `H5Z_FILTER_RESERVED`. The crate writes the names hdf5plugin 6.0.0 and
//! h5py register, byte for byte what libhdf5 1.14.6 and 2.0 write with
//! those plugins loaded (`fixtures/gen_plugin_filter_names.py`).

pub mod common;

use rust_hdf5::{Filter, FilterPipeline, H5File};

fn python(py: &std::path::Path, plugins: &std::path::Path, script: &str, args: &[&str]) -> String {
    common::run_python(py, |c| {
        c.args(["-c", script])
            .args(args)
            .env("HDF5PLUGIN_PLUGINS", plugins)
    })
}

/// The id and registered name of each plugin library an hdf5plugin install
/// holds, from its `H5PLget_plugin_info` (`H5Z_class2_t`: version, id,
/// encoder and decoder flags, then the name).
const REGISTERED: &str = r#"
import ctypes, os, sys
root = sys.argv[1]
for so in sorted(os.listdir(root)):
    lib = ctypes.CDLL(os.path.join(root, so))
    lib.H5PLget_plugin_info.restype = ctypes.c_void_p
    p = lib.H5PLget_plugin_info()
    print(ctypes.c_int.from_address(p + 4).value, ctypes.c_char_p.from_address(p + 16).value.decode())
"#;

#[test]
fn every_hdf5plugin_filter_is_named_as_it_registers() {
    let Some((py, plugins)) = common::hdf5plugin_pythons("the registered-name check")
        .into_iter()
        .next()
    else {
        return;
    };
    let seen = python(&py, &plugins, REGISTERED, &[plugins.to_str().unwrap()]);
    assert_eq!(seen.lines().count(), 11, "{seen}");
    for line in seen.lines() {
        let (id, name) = line.split_once(' ').unwrap();
        let id: u16 = id.parse().unwrap();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id,
                flags: 1,
                cd_values: vec![],
                name: None,
            }],
        };
        let mut v2 = vec![2, 1];
        v2.extend(id.to_le_bytes());
        v2.extend(u16::try_from(name.len() + 1).unwrap().to_le_bytes());
        v2.extend([1, 0, 0, 0]);
        v2.extend(name.as_bytes());
        v2.push(0);
        assert_eq!(pipeline.encode(), v2, "{name}");
        let (decoded, _) = FilterPipeline::decode(&pipeline.encode_v1()).unwrap();
        assert_eq!(decoded.filters[0].name.as_deref(), Some(name), "{name}");
        let named = &pipeline.encode_v1()[16..];
        assert_eq!(&named[..name.len()], name.as_bytes(), "{name}");
        assert!(named[name.len()..].iter().all(|&b| b == 0), "{name}");
    }
}

/// Each dataset's filter pipeline message and the values libhdf5 reads
/// through it, with the plugins registered.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
import plugin_filters
plugin_filters.register()
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        m = dict(messages(buf, f.id.links.get_info(name.encode()).u))
        print(name, m[0x0B].hex(), f[name][()].tolist())
"#;

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(all(
    feature = "deflate",
    feature = "bzip2",
    feature = "blosc",
    feature = "lz4",
    feature = "zstd"
))]
#[test]
fn plugin_filters_are_named_as_libhdf5_names_them() {
    use rust_hdf5::LibverBound;

    const FILTERS: [(&str, u16, &[u32]); 7] = [
        ("gzip", 1, &[6]),
        ("bzip2", 307, &[9]),
        ("lzf", 32000, &[]),
        ("blosc", 32001, &[0, 0, 0, 0, 5, 1, 1]),
        ("lz4", 32004, &[0]),
        ("bshuf", 32008, &[0, 2]),
        ("zstd", 32015, &[3]),
    ];
    let names: Vec<&str> = FILTERS.iter().map(|f| f.0).collect();
    let data: Vec<f32> = (0..64u8).map(f32::from).collect();
    for (bound, libver) in [
        ("earliest", LibverBound::Earliest),
        ("v110", LibverBound::V110),
    ] {
        let ours = Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_plugin_filter_names_{bound}_{}.h5",
            std::process::id()
        )));
        let file = H5File::options().libver(libver).create(&ours.0).unwrap();
        for (name, id, cd_values) in FILTERS {
            file.new_dataset::<f32>()
                .shape([64])
                .chunk(&[16])
                .filter_pipeline(FilterPipeline {
                    filters: vec![Filter {
                        id,
                        flags: 1,
                        cd_values: cd_values.to_vec(),
                        name: None,
                    }],
                })
                .create(name)
                .unwrap()
                .write_raw(&data)
                .unwrap();
        }
        file.close().unwrap();

        let fixture = format!("tests/fixtures/plugin_filter_names_{bound}.h5");
        for (py, plugins) in common::hdf5plugin_pythons("the libhdf5 pipeline read-back") {
            let mut ours_args = vec![ours.0.to_str().unwrap()];
            ours_args.extend(&names);
            let mut theirs_args = vec![fixture.as_str()];
            theirs_args.extend(&names);
            assert_eq!(
                python(&py, &plugins, DESCRIBE, &ours_args),
                python(&py, &plugins, DESCRIBE, &theirs_args),
                "{} {bound}",
                py.display()
            );
        }
    }
}

/// Add an attribute to "bshuf", as libhdf5 adds one.
const ADD_ATTRIBUTE: &str = r#"
import sys, h5py
with h5py.File(sys.argv[1], "r+") as f:
    f["bshuf"].attrs["a"] = [1]
"#;

/// A dataset reopened and given an attribute keeps the filter names its
/// pipeline message stores, as libhdf5, which never encodes that message
/// again, keeps them.
#[test]
fn a_reopened_pipeline_keeps_the_names_it_stores() {
    const RENAMED: &str = "tests/fixtures/plugin_filter_names_renamed.h5";
    let scratch = |who: &str| {
        let path = Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_plugin_filter_names_renamed_{who}_{}.h5",
            std::process::id()
        )));
        std::fs::copy(RENAMED, &path.0).unwrap();
        path
    };
    let ours = scratch("ours");
    let file = H5File::open_rw(&ours.0).unwrap();
    file.dataset("bshuf")
        .unwrap()
        .new_attr::<i32>()
        .shape([1u64])
        .create("a")
        .unwrap()
        .write_array(&[1])
        .unwrap();
    file.close().unwrap();

    for (py, plugins) in common::hdf5plugin_pythons("the libhdf5 pipeline read-back") {
        let theirs = scratch("theirs");
        python(&py, &plugins, ADD_ATTRIBUTE, &[theirs.0.to_str().unwrap()]);
        let seen = python(
            &py,
            &plugins,
            DESCRIBE,
            &[ours.0.to_str().unwrap(), "bshuf"],
        );
        let pipeline = seen.split(' ').nth(1).unwrap();
        assert!(
            pipeline.contains(
                &"Bitshuffle"
                    .bytes()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            ),
            "{}: {seen}",
            py.display()
        );
        assert_eq!(
            seen,
            python(
                &py,
                &plugins,
                DESCRIBE,
                &[theirs.0.to_str().unwrap(), "bshuf"]
            ),
            "{}",
            py.display()
        );
    }
}
