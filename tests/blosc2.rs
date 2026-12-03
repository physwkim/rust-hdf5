//! hdf5plugin's Blosc2 filter wrote each dataset of `fixtures/blosc2.h5`
//! (`fixtures/gen_blosc2.py`) next to `ref/<name>`, the same values stored
//! with gzip; both libhdf5 1.14.6 and 2.0 read each pair as equal.
#![cfg(all(feature = "blosc", feature = "deflate", feature = "zstd"))]

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/blosc2.h5";

#[test]
fn blosc2_reads_what_hdf5plugin_wrote() {
    let file = H5File::open(FIXTURE).unwrap();
    let names = file.root_group().dataset_names().unwrap();
    assert_eq!(names.len(), 42);
    for name in names {
        let ours = file
            .dataset(&name)
            .unwrap()
            .read_raw_bytes()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let reference = file
            .dataset(&format!("ref/{name}"))
            .unwrap()
            .read_raw_bytes()
            .unwrap();
        assert!(ours == reference, "{name}");
    }
}

/// Frames that c-blosc2 2.21.2 writes and hdf5plugin's filter reads
/// (`fixtures/gen_blosc2_frames.py`): B2ND arrays of edge and padded chunks
/// and blocks under delta and shuffle, 900 chunks behind compressed offsets,
/// one chunk of 3-byte rows compressed and stored, one decoded straight into
/// the array, and a plain frame, of which the filter reads chunk 0.
#[test]
fn blosc2_reads_multi_chunk_frames() {
    let file = H5File::open("tests/fixtures/blosc2_frames.h5").unwrap();
    for name in [
        "multi_b2nd_delta",
        "multi_b2nd_shuffle",
        "multi_b2nd_many",
        "multi_plain",
        "rows_b2nd",
        "rows_b2nd_stored",
        "whole_b2nd_delta",
    ] {
        let ours = file
            .dataset(name)
            .unwrap()
            .read_raw_bytes()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let reference = file
            .dataset(&format!("ref/{name}"))
            .unwrap()
            .read_raw_bytes()
            .unwrap();
        assert!(ours == reference, "{name}");
    }
}

/// The crate writes each fixture dataset's values with the options
/// hdf5plugin was given, and every codec with every filter on a 2-D chunk,
/// each next to `ref/<name>`, the values unfiltered; libhdf5 1.14.6 and 2.0
/// read each pair as equal through hdf5plugin's filter, with every chunk
/// filtered as the fixture's are.
mod written {
    use super::FIXTURE;
    use rust_hdf5::format::messages::datatype::DatatypeMessage;
    use rust_hdf5::format::messages::filter::{
        Filter, FILTER_BLOSC2, FILTER_FLETCHER32, FLAG_MANDATORY,
    };
    use rust_hdf5::{Blosc2Compressor, Blosc2Filter, FilterPipeline, H5File, LibverBound};

    const PYTHONS: [&str; 2] = [
        "/home/stevek/micromamba/envs/tomo/bin/python",
        "/home/stevek/micromamba/envs/h5py316/bin/python",
    ];
    const PLUGINS: &str =
        "/home/stevek/micromamba/envs/tomo/lib/python3.12/site-packages/hdf5plugin/plugins";
    const COMPRESSORS: [(&str, Blosc2Compressor); 5] = [
        ("blosclz", Blosc2Compressor::BloscLz),
        ("lz4", Blosc2Compressor::Lz4),
        ("lz4hc", Blosc2Compressor::Lz4Hc),
        ("zlib", Blosc2Compressor::Zlib),
        ("zstd", Blosc2Compressor::Zstd),
    ];
    const FILTERS: [(&str, Blosc2Filter); 4] = [
        ("none", Blosc2Filter::None),
        ("shuf", Blosc2Filter::Shuffle),
        ("bit", Blosc2Filter::BitShuffle),
        ("delta", Blosc2Filter::Delta),
    ];
    /// Chunks whose bytes c-blosc2's codecs do not choose: copied whole,
    /// all zeros, or not filtered.
    const SAME_BYTES: [&str; 6] = [
        "d1_clevel0",
        "d1_tiny",
        "d1_random",
        "d1_zero_runs",
        "d2_zero_chunk",
        "d1_f4_trunc",
    ];

    /// Each dataset's values against `ref/<name>`'s, and its chunks' masks.
    const CHECK: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
import plugin_filters
plugin_filters.register()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        d = f[name]
        same = d[()].tobytes() == f["ref/" + name][()].tobytes()
        masks = sorted({d.id.get_chunk_info(i).filter_mask for i in range(d.id.get_num_chunks())})
        print(name, same, masks)
"#;

    struct Scratch(std::path::PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn compressor(code: u32) -> Blosc2Compressor {
        COMPRESSORS.iter().find(|c| c.1 as u32 == code).unwrap().1
    }

    fn filter(code: u32) -> Blosc2Filter {
        [
            Blosc2Filter::None,
            Blosc2Filter::Shuffle,
            Blosc2Filter::BitShuffle,
            Blosc2Filter::Delta,
            Blosc2Filter::TruncPrec,
        ][code as usize]
    }

    /// A walk that mostly stays put, as the fixture's `smooth`.
    fn smooth(n: usize, mut seed: u64) -> Vec<i32> {
        let mut x = 1000;
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                x += [-1, 1].get((seed % 32) as usize).copied().unwrap_or(0);
                x
            })
            .collect()
    }

    fn chunk_coords(shape: &[u64], chunk: &[u64]) -> Vec<Vec<u64>> {
        let mut all = vec![vec![]];
        for (&n, &c) in shape.iter().zip(chunk) {
            all = all
                .into_iter()
                .flat_map(|o: Vec<u64>| (0..n.div_ceil(c)).map(move |i| [&o[..], &[i]].concat()))
                .collect();
        }
        all
    }

    /// [`CHECK`]'s lines for `names` in `path`, under each Python present.
    fn plugin_check(path: &std::path::Path, names: &[String]) -> Vec<(&'static str, Vec<String>)> {
        let mut all = Vec::new();
        for py in PYTHONS {
            if !std::path::Path::new(py).exists() {
                eprintln!("skipping {py}: not present");
                continue;
            }
            let out = std::process::Command::new(py)
                .args(["-I", "-c", CHECK, path.to_str().unwrap()])
                .args(names)
                .env("HDF5PLUGIN_PLUGINS", PLUGINS)
                .output()
                .expect("failed to spawn python");
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let out = String::from_utf8(out.stdout).unwrap();
            all.push((py, out.lines().map(String::from).collect()));
        }
        all
    }

    #[test]
    fn blosc2_writes_what_hdf5plugin_reads() {
        assert_eq!(
            FilterPipeline::blosc2(Blosc2Compressor::Lz4, 10, Blosc2Filter::Shuffle),
            None
        );
        let ours = Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_blosc2_written_{}.h5",
            std::process::id()
        )));
        let fixture = H5File::open(FIXTURE).unwrap();
        let file = H5File::options()
            .libver(LibverBound::V114)
            .create(&ours.0)
            .unwrap();
        file.create_group("ref").unwrap();
        let write =
            |name: &str, dt: DatatypeMessage, shape: &[u64], chunk: &[u64], p, bytes: &[u8]| {
                file.new_dataset::<u8>()
                    .datatype(dt.clone())
                    .shape(shape)
                    .chunk(chunk)
                    .filter_pipeline(p)
                    .create(name)
                    .unwrap()
                    .write_raw_bytes(bytes)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                file.new_dataset::<u8>()
                    .datatype(dt)
                    .shape(shape)
                    .create(&format!("ref/{name}"))
                    .unwrap()
                    .write_raw_bytes(bytes)
                    .unwrap();
            };

        let mut names = fixture.root_group().dataset_names().unwrap();
        for name in &names {
            let theirs = fixture.dataset(name).unwrap();
            let blosc2 = theirs.filters().unwrap();
            let cd = &blosc2.last().unwrap().cd_values;
            let mut p = FilterPipeline::blosc2(compressor(cd[6]), cd[4], filter(cd[5])).unwrap();
            if blosc2[0].id == FILTER_FLETCHER32 {
                p.filters.insert(
                    0,
                    Filter {
                        id: FILTER_FLETCHER32,
                        flags: FLAG_MANDATORY,
                        cd_values: vec![],
                        name: None,
                    },
                );
            }
            let values = fixture.dataset(&format!("ref/{name}")).unwrap();
            write(
                name,
                values.datatype().unwrap(),
                &values.shape().unwrap(),
                &theirs.chunk_dims().unwrap(),
                p,
                &values.read_raw_bytes().unwrap(),
            );
        }
        let values: Vec<u8> = smooth(70 * 45, 1)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        for (cname, c) in COMPRESSORS {
            for (level, (fname, f)) in (1..).zip(FILTERS) {
                let name = format!("d2_i4_{cname}_{fname}");
                let p = FilterPipeline::blosc2(c, level, f).unwrap();
                write(
                    &name,
                    DatatypeMessage::i32_type(),
                    &[70, 45],
                    &[30, 20],
                    p,
                    &values,
                );
                names.push(name);
            }
        }
        file.close().unwrap();

        let ours_file = H5File::open(&ours.0).unwrap();
        for name in &names {
            let d = ours_file.dataset(name).unwrap();
            let r = ours_file.dataset(&format!("ref/{name}")).unwrap();
            assert!(
                d.read_raw_bytes().unwrap() == r.read_raw_bytes().unwrap(),
                "{name}"
            );
            let Ok(theirs) = fixture.dataset(name) else {
                continue;
            };
            let (a, b) = (d.filters().unwrap(), theirs.filters().unwrap());
            assert_eq!(
                a.iter()
                    .map(|f| (f.id, f.flags, &f.cd_values))
                    .collect::<Vec<_>>(),
                b.iter()
                    .map(|f| (f.id, f.flags, &f.cd_values))
                    .collect::<Vec<_>>(),
                "{name}"
            );
            assert_eq!(a.last().unwrap().id, FILTER_BLOSC2);
            let chunk = d.chunk_dims().unwrap();
            for at in chunk_coords(&d.shape().unwrap(), &chunk) {
                let (x, mx) = d.read_chunk_raw_at(&at).unwrap();
                let (y, my) = theirs.read_chunk_raw_at(&at).unwrap();
                assert_eq!(mx, my, "{name} {at:?}");
                if SAME_BYTES.contains(&name.as_str()) {
                    assert!(x == y, "{name} {at:?}");
                }
            }
        }
        drop(ours_file);

        for (py, lines) in plugin_check(&ours.0, &names) {
            assert_eq!(lines.len(), names.len(), "{py}");
            for (line, name) in lines.iter().zip(&names) {
                let mask = if name == "d1_f4_trunc" { 1 } else { 0 };
                assert_eq!(*line, format!("{name} True [{mask}]"), "{py}");
            }
        }
    }

    /// hdf5plugin writes an N-D chunk of items past 255 bytes as one that it
    /// cannot read back (c-blosc2 records the items as 1 byte); the crate
    /// leaves that chunk unfiltered. A 255-byte N-D chunk and a 256-byte 1-D
    /// chunk are still compressed.
    #[test]
    fn blosc2_leaves_nd_chunks_of_wide_items_unfiltered() {
        let ours = Scratch(
            std::env::temp_dir().join(format!("rust_hdf5_blosc2_wide_{}.h5", std::process::id())),
        );
        let items = |size: usize| -> Vec<u8> {
            (0..24)
                .flat_map(|i| {
                    let mut s = format!("item {i} ").repeat(size / 8).into_bytes();
                    s.resize(size, 0);
                    s
                })
                .collect()
        };
        // Name, item size, shape, chunk, the mask every chunk is stored with.
        type Case = (&'static str, usize, &'static [u64], &'static [u64], u32);
        let cases: [Case; 3] = [
            ("d2_s255", 255, &[6, 4], &[3, 2], 0),
            ("d2_s256", 256, &[6, 4], &[3, 2], 1),
            ("d1_s256", 256, &[24], &[6], 0),
        ];
        let file = H5File::options()
            .libver(LibverBound::V114)
            .create(&ours.0)
            .unwrap();
        file.create_group("ref").unwrap();
        for (name, size, shape, chunk, _) in cases {
            let p = FilterPipeline::blosc2(Blosc2Compressor::Zstd, 5, Blosc2Filter::Shuffle);
            for (path, p) in [(name.to_string(), p), (format!("ref/{name}"), None)] {
                let b = file
                    .new_dataset::<u8>()
                    .datatype(DatatypeMessage::fixed_string(size as u32))
                    .shape(shape);
                let b = match p {
                    Some(p) => b.chunk(chunk).filter_pipeline(p),
                    None => b,
                };
                b.create(&path)
                    .unwrap()
                    .write_raw_bytes(&items(size))
                    .unwrap_or_else(|e| panic!("{path}: {e}"));
            }
        }
        file.close().unwrap();

        let f = H5File::open(&ours.0).unwrap();
        for (name, size, shape, chunk, mask) in cases {
            let d = f.dataset(name).unwrap();
            assert!(d.read_raw_bytes().unwrap() == items(size), "{name}");
            for at in chunk_coords(shape, chunk) {
                assert_eq!(d.read_chunk_raw_at(&at).unwrap().1, mask, "{name} {at:?}");
            }
        }
        drop(f);

        let names = cases.map(|c| c.0.to_string());
        for (py, lines) in plugin_check(&ours.0, &names) {
            let expected: Vec<String> = cases
                .iter()
                .map(|(name, .., mask)| format!("{name} True [{mask}]"))
                .collect();
            assert_eq!(lines, expected, "{py}");
        }
    }
}
