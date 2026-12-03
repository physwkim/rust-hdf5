//! Bitshuffle's Zstd mode, compression 3: `FilterPipeline::bshuf_zstd` takes
//! what hdf5plugin's `Bitshuffle(cname="zstd", clevel)` takes, each
//! bit-shuffled block is stored as a zstd frame at that level behind its
//! length (lib/bitshuffle/src/bitshuffle.c:123-204, hdf5plugin v6.0.0), and
//! libhdf5 1.14.6 and 2.0 read the crate's chunks as the crate reads theirs
//! (`fixtures/gen_bitshuffle_zstd.py`).

use rust_hdf5::{Filter, FilterPipeline};

/// What `bshuf_zstd` and the twins' datasets store, as `Bitshuffle`
/// appends it: `(nelems, 3, clevel)`.
fn bitshuffle_zstd(nelems: u32, clevel: u32) -> FilterPipeline {
    FilterPipeline {
        filters: vec![Filter {
            id: 32008,
            flags: 1,
            cd_values: vec![nelems, 3, clevel],
            name: None,
        }],
    }
}

#[test]
fn bshuf_zstd_takes_the_options_bitshuffle_takes() {
    for level in [0, 3, 22] {
        let (ours, theirs) = (
            FilterPipeline::bshuf_zstd(level).unwrap(),
            bitshuffle_zstd(0, level),
        );
        let options = |p: &FilterPipeline| {
            p.filters
                .iter()
                .map(|f| (f.id, f.flags, f.cd_values.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(options(&ours), options(&theirs));
    }
    assert_eq!(FilterPipeline::bshuf_zstd(23), None);
}

#[cfg(feature = "zstd")]
mod twins {
    use super::bitshuffle_zstd;
    use rust_hdf5::{H5File, H5Type, LibverBound};

    const FIXTURE: &str = "tests/fixtures/bitshuffle_zstd.h5";
    const PYTHONS: [&str; 2] = [
        "/home/stevek/micromamba/envs/tomo/bin/python",
        "/home/stevek/micromamba/envs/h5py316/bin/python",
    ];
    const PLUGINS: &str =
        "/home/stevek/micromamba/envs/tomo/lib/python3.12/site-packages/hdf5plugin/plugins";
    const NAMES: [&str; 8] = ["l1", "l3", "l22", "blocks16", "u1", "i2", "f8", "big"];

    struct Scratch(std::path::PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// `i * i % 1000` for each element, as the generator's `values`.
    fn squares(n: u64) -> impl Iterator<Item = u64> {
        (0..n).map(|i| i * i % 1000)
    }

    fn create<T: H5Type>(f: &H5File, name: &str, shape: &[u64], chunk: &[u64], data: &[T]) {
        let (nelems, clevel) = match name {
            "l1" => (0, 1),
            "l22" => (0, 22),
            "blocks16" => (16, 3),
            _ => (0, 3),
        };
        f.new_dataset::<T>()
            .shape(shape)
            .chunk(chunk)
            .filter_pipeline(bitshuffle_zstd(nelems, clevel))
            .create(name)
            .unwrap()
            .write_raw(data)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }

    /// Each dataset's filter pipeline message; its first chunk's filter
    /// mask, bitshuffle header and the magic number of the zstd frame its
    /// first block starts with; and the values libhdf5 reads.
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
        d = f[name]
        mask, chunk = d.id.read_direct_chunk((0,) * d.ndim)
        print(name, m[0x0B].hex(), mask, chunk[:12].hex(), chunk[16:20].hex(),
              d[()].tolist())
"#;

    #[test]
    fn hdf5plugin_reads_our_bitshuffle_zstd_and_we_read_its() {
        let ours = Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_bitshuffle_zstd_{}.h5",
            std::process::id()
        )));
        // h5py's default bounds, under which libhdf5 writes a version-1 pipeline.
        let f = H5File::options()
            .libver(LibverBound::Earliest)
            .create(&ours.0)
            .unwrap();
        let i4: Vec<i32> = squares(100).map(|v| v as i32).collect();
        for name in ["l1", "l3", "l22"] {
            create(&f, name, &[100], &[40], &i4);
        }
        create(&f, "blocks16", &[100], &[37], &i4);
        let u1: Vec<u8> = squares(84).map(|v| v as u8).collect();
        let i2: Vec<i16> = squares(84).map(|v| v as i16).collect();
        let f8: Vec<f64> = squares(84).map(|v| v as f64).collect();
        let big: Vec<u16> = squares(5000).map(|v| v as u16).collect();
        create(&f, "u1", &[12, 7], &[5, 7], &u1);
        create(&f, "i2", &[12, 7], &[5, 7], &i2);
        create(&f, "f8", &[12, 7], &[5, 7], &f8);
        create(&f, "big", &[5000], &[3000], &big);
        f.close().unwrap();

        for path in [FIXTURE, ours.0.to_str().unwrap()] {
            let f = H5File::open(path).unwrap();
            let read = |name: &str| f.dataset(name).unwrap();
            for name in ["l1", "l3", "l22", "blocks16"] {
                assert_eq!(read(name).read_raw::<i32>().unwrap(), i4, "{path} {name}");
            }
            assert_eq!(read("u1").read_raw::<u8>().unwrap(), u1, "{path}");
            assert_eq!(read("i2").read_raw::<i16>().unwrap(), i2, "{path}");
            assert_eq!(read("f8").read_raw::<f64>().unwrap(), f8, "{path}");
            assert_eq!(read("big").read_raw::<u16>().unwrap(), big, "{path}");
        }

        for py in PYTHONS {
            if !std::path::Path::new(py).exists() {
                eprintln!("skipping {py}: not present");
                continue;
            }
            let describe = |path: &str| {
                let out = std::process::Command::new(py)
                    .args(["-I", "-c", DESCRIBE, path])
                    .args(NAMES)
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
                // The filter applied (mask 0), its first block a zstd frame.
                let fields: Vec<&str> = a.split(' ').collect();
                assert_eq!((fields[2], fields[4]), ("0", "28b52ffd"), "{py} {a}");
            }
            assert_eq!(ours.lines().count(), NAMES.len(), "{py}");
            assert_eq!(theirs.lines().count(), NAMES.len(), "{py}");
        }
    }
}
