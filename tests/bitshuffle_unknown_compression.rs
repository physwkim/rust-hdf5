//! Bitshuffle with a compression option other than LZ4 (2) or Zstd (3) is
//! the plain bit shuffle, as hdf5plugin's filter runs it: `bshuf_h5_set_local`
//! lets the value through and `bshuf_h5_filter` compresses only for those two
//! (lib/bitshuffle/src/bshuf_h5filter.c:76-89, :134, :178, hdf5plugin
//! v6.0.0). The crate reads `fixtures/gen_bitshuffle_unknown_compression.py`'s
//! datasets and writes the chunks and options libhdf5 1.14.6 and 2.0 write.

use rust_hdf5::{Filter, FilterPipeline, H5File};

const FIXTURE: &str = "tests/fixtures/bitshuffle_unknown_compression.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const PLUGINS: &str =
    "/home/stevek/micromamba/envs/tomo/lib/python3.12/site-packages/hdf5plugin/plugins";
const CODES: [u32; 6] = [0, 1, 4, 5, 255, 1 << 31];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn expected() -> Vec<i32> {
    (0..40).collect()
}

#[test]
fn an_unknown_bitshuffle_compression_reads_as_the_plain_shuffle() {
    let file = H5File::open(FIXTURE).unwrap();
    for c in CODES {
        let d = file.dataset(&format!("c{c}")).unwrap();
        assert_eq!(d.read_raw::<i32>().unwrap(), expected(), "c{c}");
    }
}

/// Each dataset's filter options, its chunk as stored, and the values
/// libhdf5 reads, with the plugins registered.
const DESCRIBE: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
import plugin_filters
plugin_filters.register()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        d = f[name]
        flags, chunk = d.id.read_direct_chunk((0,))
        print(name, d.id.get_create_plist().get_filter(0)[:3], flags, chunk.hex(), d[()].tolist())
"#;

#[test]
fn an_unknown_bitshuffle_compression_writes_the_plain_shuffle() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_bitshuffle_unknown_compression_{}.h5",
        std::process::id()
    )));
    let file = H5File::create(&ours.0).unwrap();
    for c in CODES {
        file.new_dataset::<i32>()
            .shape([40])
            .chunk(&[40])
            .filter_pipeline(FilterPipeline {
                filters: vec![Filter {
                    id: 32008,
                    flags: 1,
                    cd_values: vec![0, c],
                    name: None,
                }],
            })
            .create(&format!("c{c}"))
            .unwrap()
            .write_raw(&expected())
            .unwrap_or_else(|e| panic!("c{c}: {e}"));
    }
    file.close().unwrap();

    let names: Vec<String> = CODES.iter().map(|c| format!("c{c}")).collect();
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let describe = |path: &str| {
            let out = std::process::Command::new(py)
                .args(["-I", "-c", DESCRIBE, path])
                .args(&names)
                .env("HDF5PLUGIN_PLUGINS", PLUGINS)
                .output()
                .expect("failed to spawn python");
            assert!(
                out.status.success(),
                "{py} {path}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap()
        };
        assert_eq!(
            describe(ours.0.to_str().unwrap()),
            describe(FIXTURE),
            "{py}"
        );
    }
}
