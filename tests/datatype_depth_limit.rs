//! Every recursive operation on a datatype nested as deep as the crate
//! allows (512 levels), each on a thread with a 1 MiB stack, half what Rust
//! gives a spawned thread; one level more is refused where a type is
//! decoded, and so where one is written.

use rust_hdf5::format::messages::datatype::{CompoundMember, DatatypeMessage};
use rust_hdf5::format::{FormatContext, FormatError};
use rust_hdf5::{ByteOrder, H5File, LibverBound};

const LIMIT: usize = 512;

fn ctx() -> FormatContext {
    FormatContext {
        sizeof_addr: 8,
        sizeof_size: 8,
    }
}

fn on_1mib<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn_scoped(s, f)
            .unwrap()
            .join()
            .unwrap()
    })
}

fn nested(kind: &str, depth: usize) -> DatatypeMessage {
    let mut dt = DatatypeMessage::i32_type();
    for _ in 0..depth {
        dt = match kind {
            "compound" => DatatypeMessage::compound(
                4,
                vec![CompoundMember {
                    name: "a".into(),
                    offset: 0,
                    datatype: dt,
                }],
            ),
            "array" => DatatypeMessage::array(vec![1], dt),
            "vlen" => DatatypeMessage::VarLenSequence { base: Box::new(dt) },
            _ => unreachable!(),
        };
    }
    dt
}

fn too_deep<T>(r: Result<T, FormatError>) -> bool {
    matches!(r, Err(FormatError::InvalidData(m)) if m.contains("depth"))
}

fn named<T>(r: Result<T, FormatError>) -> bool {
    matches!(r, Err(FormatError::UnsupportedFeature(_)))
}

#[test]
fn every_operation_runs_at_the_depth_limit_on_a_1_mib_thread() {
    for kind in ["compound", "array", "vlen"] {
        let dt = nested(kind, LIMIT);
        let bytes = on_1mib(|| dt.encode(&ctx()));
        on_1mib(|| dt.encode_at(&ctx(), LibverBound::V18));
        let (back, used) = on_1mib(|| DatatypeMessage::decode(&bytes, &ctx()).unwrap());
        assert_eq!(used, bytes.len(), "{kind}");
        let versions = on_1mib(|| DatatypeMessage::decode_versions(&bytes).unwrap());
        assert_eq!(versions.len(), LIMIT + 1, "{kind}");
        assert!(on_1mib(|| back == dt), "{kind}");
        on_1mib(|| format!("{dt}"));
        on_1mib(|| format!("{dt:?}"));
        let copy = on_1mib(|| dt.clone());
        on_1mib(move || drop(copy));
        assert!(!on_1mib(|| dt.contains_byte_order(ByteOrder::BigEndian)));
        on_1mib(|| dt.is_relocatable());
        on_1mib(|| dt.element_size());
        on_1mib(|| dt.message_version(LibverBound::Earliest));

        let path = std::env::temp_dir().join(format!(
            "datatype_depth_limit_{kind}_{}.h5",
            std::process::id()
        ));
        on_1mib(|| {
            let f = H5File::create(&path).unwrap();
            f.commit_datatype("t", dt.clone()).unwrap();
            if kind != "vlen" {
                f.new_dataset::<i32>()
                    .shape([1])
                    .datatype(dt.clone())
                    .create("d")
                    .unwrap();
            }
            f.close().unwrap();
            let f = H5File::open(&path).unwrap();
            assert!(f.named_datatype("t").unwrap().datatype().unwrap() == dt);
            if kind != "vlen" {
                let d = f.dataset("d").unwrap();
                assert!(d.datatype().unwrap() == dt);
                assert_eq!(d.read_raw::<i32>().unwrap(), [0]);
            }
        });
        std::fs::remove_file(&path).unwrap();

        let deeper = nested(kind, LIMIT + 1);
        let bytes = deeper.encode(&ctx());
        assert!(too_deep(DatatypeMessage::decode(&bytes, &ctx())), "{kind}");
        assert!(too_deep(DatatypeMessage::decode_versions(&bytes)), "{kind}");
        let f = H5File::create(&path).unwrap();
        assert!(f.commit_datatype("t", deeper).is_err(), "{kind}");
        drop(f);
        std::fs::remove_file(&path).unwrap();
    }
}

/// A complex type is only read, and named rather than modelled, so a chain
/// of them decodes to the name at the limit and to the depth error past it.
#[test]
fn nested_complex_types_decode_to_the_depth_limit_on_a_1_mib_thread() {
    let complex = |depth: usize| {
        let mut out = [0x5B, 0x01, 0, 0, 16, 0, 0, 0].repeat(depth);
        out.extend_from_slice(&[
            0x11, 0x20, 0x3F, 0x00, 8, 0, 0, 0, 0, 0, 64, 0, 52, 11, 0, 52, 0xFF, 0x03, 0, 0,
        ]);
        out
    };
    let at = complex(LIMIT);
    assert!(on_1mib(|| named(DatatypeMessage::decode(&at, &ctx()))));
    assert!(on_1mib(|| named(DatatypeMessage::decode_versions(&at))));
    let past = complex(LIMIT + 1);
    assert!(too_deep(DatatypeMessage::decode(&past, &ctx())));
    assert!(too_deep(DatatypeMessage::decode_versions(&past)));
}
