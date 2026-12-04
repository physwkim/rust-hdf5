//! A fill run goes to the file a piece of whole elements at a time, at most
//! libhdf5's 1 MiB `H5D_TEMP_BUF_SIZE`. A 3-byte element does not divide
//! 1 MiB, so a piece that cut one would shift every element after it.

use rust_hdf5::{DatatypeMessage, H5File, H5Type};

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct Rgb([u8; 3]);

unsafe impl H5Type for Rgb {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::array(vec![3], u8::hdf5_type())
    }
    fn element_size() -> usize {
        3
    }
}

const FILL: Rgb = Rgb([1, 2, 3]);
/// Three whole pieces and a partial fourth.
const N: u64 = 3 * ((1 << 20) / 3) + 1000;

fn temp(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_fill_in_pieces_{tag}_{}.h5",
        std::process::id()
    ))
}

fn read_back(path: &std::path::Path) -> Vec<Rgb> {
    let f = H5File::open(path).unwrap();
    f.dataset("d").unwrap().read_raw::<Rgb>().unwrap()
}

#[test]
fn a_contiguous_fill_of_several_pieces_reaches_every_element() {
    let path = temp("contiguous");
    let f = H5File::create(&path).unwrap();
    f.new_dataset::<Rgb>()
        .shape([N])
        .fill_value(FILL)
        .early_allocation()
        .create("d")
        .unwrap();
    f.close().unwrap();
    let got = read_back(&path);
    assert_eq!(got.len() as u64, N);
    assert!(got.iter().all(|&e| e == FILL));
    std::fs::remove_file(&path).ok();
}

#[test]
fn an_implicit_grid_of_several_pieces_holds_its_fill_or_zeros() {
    for fill in [Some(FILL), None] {
        let path = temp(if fill.is_some() {
            "implicit_fill"
        } else {
            "implicit_zero"
        });
        let f = H5File::create(&path).unwrap();
        let mut builder = f
            .new_dataset::<Rgb>()
            .shape([N])
            .chunk(&[1 << 16])
            .early_allocation();
        if let Some(v) = fill {
            builder = builder.fill_value(v);
        }
        builder.create("d").unwrap();
        f.close().unwrap();
        let got = read_back(&path);
        assert_eq!(got.len() as u64, N);
        let want = fill.unwrap_or(Rgb([0; 3]));
        assert!(got.iter().all(|&e| e == want));
        std::fs::remove_file(&path).ok();
    }
}

/// The run past a 32-bit `size_t`: refused before the fill went in pieces,
/// and truncated before that. It writes about 12 GiB, so run it by name:
/// `cargo nextest run --target i686-unknown-linux-gnu --all-features
/// --test fill_in_pieces --run-ignored only`.
#[cfg(target_pointer_width = "32")]
#[test]
#[ignore = "writes about 12 GiB"]
fn a_fill_run_past_four_gib_reaches_its_last_element() {
    const BIG: u64 = (1 << 32) + (1 << 20) + 5;
    let probe = [1 << 32, BIG - 1];
    for implicit in [false, true] {
        let path = temp(if implicit {
            "big_implicit"
        } else {
            "big_contiguous"
        });
        let f = H5File::create(&path).unwrap();
        let mut builder = f.new_dataset::<u8>().shape([BIG]).fill_value(7);
        if implicit {
            builder = builder.chunk(&[1 << 20]);
        }
        builder.early_allocation().create("d").unwrap();
        f.close().unwrap();
        let f = H5File::open(&path).unwrap();
        let ds = f.dataset("d").unwrap();
        for at in probe {
            assert_eq!(ds.read_slice::<u8>(&[at], &[1]).unwrap(), [7], "{at}");
        }
        drop(f);
        std::fs::remove_file(&path).ok();
    }
}
