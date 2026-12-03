//! A reverse filter that decodes to no bytes fails the read, whatever the
//! filter, as `H5Z_pipeline` fails one whose callback returns 0.

use rust_hdf5::format::messages::filter::{
    apply_filters, reverse_filters, Filter, FilterPipeline, FILTER_FLETCHER32, FILTER_SHUFFLE,
    FILTER_SZIP, FLAG_MANDATORY,
};

fn pipeline(id: u16, cd_values: &[u32]) -> FilterPipeline {
    FilterPipeline {
        filters: vec![Filter {
            id,
            flags: FLAG_MANDATORY,
            cd_values: cd_values.to_vec(),
            name: None,
        }],
    }
}

fn assert_no_bytes_refused(p: &FilterPipeline, stored: &[u8]) {
    let err = reverse_filters(p, stored).unwrap_err().to_string();
    assert!(err.contains("decodes to no bytes"), "{err}");
}

#[test]
fn a_fletcher32_chunk_of_only_its_checksum_is_refused() {
    let p = pipeline(FILTER_FLETCHER32, &[]);
    let stored = apply_filters(&p, &[]).unwrap();
    assert_eq!(stored.len(), 4);
    assert_no_bytes_refused(&p, &stored);
    let one = apply_filters(&p, &[7]).unwrap();
    assert_eq!(reverse_filters(&p, &one).unwrap(), [7]);
}

#[test]
fn an_szip_chunk_of_only_its_length_header_is_refused() {
    let p = pipeline(FILTER_SZIP, &[141, 32, 8, 32]);
    assert_no_bytes_refused(&p, &0u32.to_le_bytes());
}

#[test]
fn a_shuffle_of_an_empty_chunk_is_refused() {
    assert_no_bytes_refused(&pipeline(FILTER_SHUFFLE, &[4]), &[]);
}
