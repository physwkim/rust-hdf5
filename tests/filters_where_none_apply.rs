//! A scalar or NULL dataspace takes no filter, nor, in libhdf5 1.14.6 and
//! 2.0, a variable-length type (`H5Z_ignore_filters`): an optional filter is
//! set aside, stored only by a chunked layout and exempt from "filters can
//! only be used with chunked layout", and a mandatory one is refused as "not
//! suitable for filters" (H5Dint.c:1269, :1309 at eeba6ab8). That check
//! counts the pipeline's filters, so an empty pipeline is no filter. Each
//! dataset of `fixtures/gen_filters_where_none_apply.py` is made again by the
//! builder and compared with libhdf5's as libhdf5 1.14.6 and 2.0 open it and
//! as its object header stores it.

#![cfg(feature = "deflate")]

use rust_hdf5::format::messages::datatype::DatatypeMessage;
use rust_hdf5::format::messages::filter::{
    Filter, FilterPipeline, FILTER_FLETCHER32, FLAG_MANDATORY,
};
use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::{H5Dataset, H5File, Selection};

const FIXTURE: &str = "tests/fixtures/filters_where_none_apply.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

#[derive(Clone, Copy)]
enum Filt {
    Deflate,
    Shuffle,
    Fletcher32,
    Empty,
}

/// The fixture's datasets and the filter each was made with.
const DATASETS: [(&str, Filt); 11] = [
    ("scalar", Filt::Deflate),
    ("scalar_shuffle", Filt::Shuffle),
    ("scalar_compact", Filt::Deflate),
    ("scalar_external", Filt::Deflate),
    ("scalar_virtual", Filt::Deflate),
    ("null", Filt::Deflate),
    ("vstr_compact", Filt::Deflate),
    ("vstr_external", Filt::Deflate),
    ("vstr_chunked", Filt::Deflate),
    ("empty", Filt::Empty),
    ("empty_compact", Filt::Empty),
];

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "rust_hdf5_filters_where_none_apply_{label}_{}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn fletcher32() -> FilterPipeline {
    FilterPipeline {
        filters: vec![Filter {
            id: FILTER_FLETCHER32,
            flags: FLAG_MANDATORY,
            cd_values: vec![],
            name: None,
        }],
    }
}

/// Make `name` as the fixture made it, but with `filter`.
fn create(file: &H5File, name: &str, filter: Filt) -> rust_hdf5::Result<H5Dataset> {
    let b = file.new_dataset::<i32>();
    let vstr = |b: rust_hdf5::dataset::DatasetBuilder<i32>| {
        b.datatype(DatatypeMessage::vlen_string_utf8()).shape([4])
    };
    let b = match name {
        "scalar" | "scalar_shuffle" => b.scalar(),
        "scalar_compact" => b.scalar().compact(),
        "scalar_external" => b.scalar().external(&[("scalar_external.raw", 0, 4)]),
        "scalar_virtual" => {
            b.scalar()
                .virtual_mapping(Selection::All, ".", "src_s", [], Selection::All)
        }
        "null" => b.null(),
        "vstr_compact" => vstr(b).compact(),
        "vstr_external" => vstr(b).external(&[("vstr_external.raw", 0, 64)]),
        "vstr_chunked" => vstr(b).chunk(&[2]),
        "empty" => b.shape([4]),
        "empty_compact" => b.shape([4]).compact(),
        _ => unreachable!("{name}"),
    };
    match filter {
        Filt::Deflate => b.deflate(6),
        Filt::Shuffle => b.shuffle(),
        Filt::Fletcher32 => b.filter_pipeline(fletcher32()),
        Filt::Empty => b.filter_pipeline(FilterPipeline { filters: vec![] }),
    }
    .create(name)
}

/// Per dataset: the stored layout class and filter count (`None`: no
/// pipeline message), then the layout and filter count libhdf5 opens it with.
const DESCRIBE: &str = r#"
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
out = {}
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        kinds = dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))
        dcpl = f[name].id.get_create_plist()
        pline = kinds[0x0B][1] if 0x0B in kinds else None
        out[name] = [kinds[0x08][1], pline, dcpl.get_layout(), dcpl.get_nfilters()]
print(json.dumps(out, sort_keys=True))
"#;

fn describe(py: &str, path: &str) -> String {
    let mut args = vec!["-I", "-c", DESCRIBE, path];
    args.extend(DATASETS.map(|d| d.0));
    let out = std::process::Command::new(py)
        .args(&args)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py} on {path}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn an_optional_filter_is_set_aside_as_libhdf5_sets_it_aside() {
    let fixture = H5File::open(FIXTURE).unwrap();
    for (name, _) in DATASETS {
        fixture.dataset(name).unwrap();
    }

    let ours = Scratch::new("optional");
    let file = H5File::create(&ours.0).unwrap();
    let src = file.new_dataset::<i32>().scalar().create("src_s").unwrap();
    src.write_raw(&[7i32]).unwrap();
    for (name, filter) in DATASETS {
        create(&file, name, filter).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    file.close().unwrap();

    let found: Vec<_> = PYTHONS
        .iter()
        .filter(|p| std::path::Path::new(p).exists())
        .collect();
    if found.is_empty() {
        eprintln!("skipping the libhdf5 comparison: no pinned python present");
    }
    for py in found {
        assert_eq!(
            describe(py, ours.0.to_str().unwrap()),
            describe(py, FIXTURE),
            "{py}"
        );
    }
}

#[test]
fn a_mandatory_filter_is_refused_where_none_apply() {
    let ours = Scratch::new("mandatory");
    let file = H5File::create(&ours.0).unwrap();
    let mut refused: Vec<(String, Option<rust_hdf5::Hdf5Error>)> = DATASETS
        .iter()
        .filter(|(_, filter)| !matches!(filter, Filt::Empty))
        .map(|&(name, _)| (name.into(), create(&file, name, Filt::Fletcher32).err()))
        .collect();
    refused.push((
        "write_vlen_strings_compressed".into(),
        file.write_vlen_strings_compressed("c", &["a", "b"], 1, fletcher32())
            .err(),
    ));
    refused.push((
        "create_appendable_vlen_dataset".into(),
        file.create_appendable_vlen_dataset("a", 2, Some(fletcher32()))
            .err(),
    ));
    assert!(file.dataset_names().unwrap().is_empty());
    file.close().unwrap();

    let swmr = Scratch::new("mandatory_swmr");
    let mut writer = SwmrFileWriter::create(&swmr.0).unwrap();
    let vstr = DatatypeMessage::vlen_string_utf8;
    refused.push((
        "fixed array grid".into(),
        writer
            .create_grid_dataset_compressed_with_datatype("fa", vstr(), &[4], &[2], fletcher32())
            .err(),
    ));
    for (label, max) in [
        ("extensible array", vec![None]),
        ("v2 B-tree", vec![None; 2]),
    ] {
        let dims = vec![4; max.len()];
        let chunk = vec![2; max.len()];
        refused.push((
            label.into(),
            writer
                .create_grid_dataset_with_max(
                    label,
                    vstr(),
                    &dims,
                    &max,
                    &chunk,
                    Some(fletcher32()),
                )
                .err(),
        ));
    }

    for (label, err) in refused {
        let err = err.unwrap_or_else(|| panic!("{label}: a mandatory filter was accepted"));
        assert!(
            err.to_string().contains("not suitable for filters"),
            "{label}: {err}"
        );
    }
}
