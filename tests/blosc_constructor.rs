//! `FilterPipeline::blosc` takes what hdf5plugin's `Blosc(cname, clevel,
//! shuffle)` takes, and the dataset it creates stores the filter options
//! libhdf5 1.14.6 and 2.0 store through `Blosc` and blosc's set_local
//! (`fixtures/gen_blosc_constructor.py`); each reads the other's values.

use rust_hdf5::{BloscCompressor, BloscShuffle, FilterPipeline};

#[test]
fn blosc_takes_the_options_blosc_takes() {
    let p = FilterPipeline::blosc(BloscCompressor::Zstd, 9, BloscShuffle::Bit).unwrap();
    assert_eq!(p.filters.len(), 1);
    assert_eq!(
        (
            p.filters[0].id,
            p.filters[0].flags,
            &p.filters[0].cd_values[..]
        ),
        (32001, 1, &[0, 0, 0, 0, 9, 2, 5][..])
    );
    assert_eq!(
        FilterPipeline::blosc(BloscCompressor::Lz4, 10, BloscShuffle::Byte),
        None
    );
}

#[cfg(all(feature = "blosc", feature = "deflate", feature = "zstd"))]
mod twins {
    use super::*;
    use rust_hdf5::{H5File, LibverBound};

    const COMPRESSORS: [(&str, BloscCompressor); 6] = [
        ("blosclz", BloscCompressor::BloscLz),
        ("lz4", BloscCompressor::Lz4),
        ("lz4hc", BloscCompressor::Lz4Hc),
        ("snappy", BloscCompressor::Snappy),
        ("zlib", BloscCompressor::Zlib),
        ("zstd", BloscCompressor::Zstd),
    ];
    const LEVELS: [u32; 3] = [0, 5, 9];
    const SHUFFLES: [BloscShuffle; 3] = [BloscShuffle::None, BloscShuffle::Byte, BloscShuffle::Bit];

    const FIXTURE: &str = "tests/fixtures/blosc_constructor.h5";
    const PYTHONS: [&str; 2] = [
        "/home/stevek/micromamba/envs/tomo/bin/python",
        "/home/stevek/micromamba/envs/h5py316/bin/python",
    ];
    const PLUGINS: &str =
        "/home/stevek/micromamba/envs/tomo/lib/python3.12/site-packages/hdf5plugin/plugins";

    struct Scratch(std::path::PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn names() -> Vec<String> {
        let mut names = Vec::new();
        for (cname, _) in COMPRESSORS {
            for level in LEVELS {
                for shuffle in SHUFFLES {
                    names.push(format!("{cname}_{level}_{}", shuffle as u32));
                }
            }
        }
        names.extend(["u1", "i2", "f8"].map(String::from));
        names
    }

    /// Each dataset's filter pipeline message and the values libhdf5 reads.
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

    #[test]
    fn blosc_stores_what_hdf5plugin_stores() {
        let ours = Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_blosc_constructor_{}.h5",
            std::process::id()
        )));
        // h5py's default bounds, under which libhdf5 writes a version-1 pipeline.
        let file = H5File::options()
            .libver(LibverBound::Earliest)
            .create(&ours.0)
            .unwrap();
        let ramp: Vec<i32> = (0..100).map(|i| i % 17).collect();
        for (cname, compressor) in COMPRESSORS {
            for level in LEVELS {
                for shuffle in SHUFFLES {
                    let name = format!("{cname}_{level}_{}", shuffle as u32);
                    file.new_dataset::<i32>()
                        .shape([100])
                        .chunk(&[40])
                        .filter_pipeline(FilterPipeline::blosc(compressor, level, shuffle).unwrap())
                        .create(&name)
                        .unwrap()
                        .write_raw(&ramp)
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                }
            }
        }
        let default =
            || FilterPipeline::blosc(BloscCompressor::Lz4, 5, BloscShuffle::Byte).unwrap();
        let ramp84 = (0..84u8).map(|i| i % 17);
        file.new_dataset::<u8>()
            .shape([12, 7])
            .chunk(&[5, 7])
            .filter_pipeline(default())
            .create("u1")
            .unwrap()
            .write_raw(&ramp84.clone().collect::<Vec<u8>>())
            .unwrap();
        file.new_dataset::<i16>()
            .shape([12, 7])
            .chunk(&[5, 7])
            .filter_pipeline(default())
            .create("i2")
            .unwrap()
            .write_raw(&ramp84.clone().map(i16::from).collect::<Vec<i16>>())
            .unwrap();
        file.new_dataset::<f64>()
            .shape([12, 7])
            .chunk(&[5, 7])
            .filter_pipeline(default())
            .create("f8")
            .unwrap()
            .write_raw(&ramp84.map(f64::from).collect::<Vec<f64>>())
            .unwrap();
        file.close().unwrap();

        let fixture = H5File::open(FIXTURE).unwrap();
        for name in names() {
            let d = fixture.dataset(&name).unwrap();
            match name.as_str() {
                "u1" => assert_eq!(d.read_raw::<u8>().unwrap().len(), 84),
                "i2" => assert_eq!(d.read_raw::<i16>().unwrap().len(), 84),
                "f8" => assert_eq!(d.read_raw::<f64>().unwrap()[83], f64::from(83 % 17)),
                _ => assert_eq!(d.read_raw::<i32>().unwrap(), ramp, "{name}"),
            }
        }
        drop(fixture);

        let names = names();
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
            let (ours, theirs) = (describe(ours.0.to_str().unwrap()), describe(FIXTURE));
            for (a, b) in ours.lines().zip(theirs.lines()) {
                assert_eq!(a, b, "{py}");
            }
            assert_eq!(ours.lines().count(), names.len(), "{py}");
            assert_eq!(theirs.lines().count(), names.len(), "{py}");
        }
    }
}
