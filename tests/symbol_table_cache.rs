//! A group's links are read from its own `Symbol Table` message. The pair a
//! symbol table entry caches for the group it names — the superblock's root
//! entry or a parent's entry — is never read for that: `H5G_mkroot` and
//! `H5G__stab_lookup_cb` take the header's. Here each cache points at another
//! group's table, and the listing does not change.

use rust_hdf5::format::btree_v1::{BTreeV1Config, BTreeV1Node};
use rust_hdf5::format::local_heap::{local_heap_get_string, LocalHeapHeader};
use rust_hdf5::format::superblock::SuperblockV0V1;
use rust_hdf5::format::symbol_table::SymbolTableNode;
use rust_hdf5::{H5File, LibverBound};

const TEST_PYTHONS: [&str; 2] = [
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
];

fn python() -> Option<String> {
    let candidates: Vec<String> = match std::env::var("RUST_HDF5_TEST_PYTHON") {
        Ok(p) => vec![p],
        Err(_) => TEST_PYTHONS.iter().map(|p| p.to_string()).collect(),
    };
    let found = candidates
        .iter()
        .find(|c| std::path::Path::new(c).exists())
        .cloned();
    if found.is_none() {
        eprintln!("skipping h5py cross-check: none of {candidates:?} present");
    }
    found
}

fn pair_bytes((btree, heap): (u64, u64)) -> [u8; 16] {
    let mut out = [0; 16];
    out[..8].copy_from_slice(&btree.to_le_bytes());
    out[8..].copy_from_slice(&heap.to_le_bytes());
    out
}

/// The offset of the one occurrence of `pair` in `bytes[range]`.
fn locate(bytes: &[u8], range: std::ops::Range<usize>, pair: (u64, u64)) -> usize {
    let pat = pair_bytes(pair);
    let hits: Vec<usize> = (range.start..range.end - 16)
        .filter(|&i| bytes[i..i + 16] == pat)
        .collect();
    assert_eq!(hits.len(), 1, "{pair:?} in {range:?}");
    hits[0]
}

#[test]
fn a_stale_cached_symbol_table_does_not_change_a_listing() {
    let path = std::env::temp_dir().join(format!("rust_hdf5_stab_cache_{}.h5", std::process::id()));
    {
        let f = H5File::options()
            .libver(LibverBound::Earliest)
            .create(&path)
            .unwrap();
        f.new_dataset::<i32>().shape([1]).create("a").unwrap();
        let g = f.create_group("g").unwrap();
        g.new_dataset::<i32>().shape([1]).create("c").unwrap();
        let h = f.create_group("h").unwrap();
        for n in ["d", "e"] {
            h.new_dataset::<i32>().shape([1]).create(n).unwrap();
        }
        f.close().unwrap();
    }

    let mut bytes = std::fs::read(&path).unwrap();
    let sb = SuperblockV0V1::decode(&bytes).unwrap();
    assert_eq!(sb.base_address, 0);
    let (sa, ss) = (sb.sizeof_offsets as usize, sb.sizeof_lengths as usize);
    let cfg = BTreeV1Config {
        sym_leaf_k: sb.sym_leaf_k,
        snode_internal_k: sb.btree_internal_k,
        ..Default::default()
    };
    let root = sb.root_symbol_table_entry.cached_symbol_table().unwrap();
    let heap = LocalHeapHeader::decode(&bytes[root.1 as usize..], sa, ss).unwrap();
    let heap_data =
        bytes[heap.data_addr as usize..(heap.data_addr + heap.data_size) as usize].to_vec();
    let node =
        BTreeV1Node::decode(&bytes[root.0 as usize..], sa, ss, cfg.snode_max_entries()).unwrap();
    assert_eq!(node.children.len(), 1);
    let snod = node.children[0] as usize;
    let entries = SymbolTableNode::decode(&bytes[snod..], sa, ss, cfg.sym_leaf_max_entries())
        .unwrap()
        .entries;
    let cached = |name: &str| {
        entries
            .iter()
            .find(|e| local_heap_get_string(&heap_data, e.name_offset).unwrap() == name)
            .unwrap()
            .cached_symbol_table()
            .unwrap()
    };
    let (g, h) = (cached("g"), cached("h"));

    let root_pad = locate(
        &bytes,
        0..sb.root_symbol_table_entry.obj_header_addr as usize,
        root,
    );
    let g_pad = locate(&bytes, snod..snod + cfg.symbol_table_node_size(sa, ss), g);
    bytes[root_pad..root_pad + 16].copy_from_slice(&pair_bytes(g));
    bytes[g_pad..g_pad + 16].copy_from_slice(&pair_bytes(h));
    std::fs::write(&path, &bytes).unwrap();

    let f = H5File::open(&path).unwrap();
    let names = |group: &str| {
        let g = f.root_group();
        let g = if group.is_empty() {
            g
        } else {
            g.group(group).unwrap()
        };
        g.link_names().unwrap()
    };
    assert_eq!(names(""), ["a", "g", "h"]);
    assert_eq!(names("g"), ["c"]);
    assert_eq!(names("h"), ["d", "e"]);
    let mut datasets = f.dataset_names().unwrap();
    datasets.sort();
    assert_eq!(datasets, ["a", "g/c", "h/d", "h/e"]);
    drop(f);

    if let Some(py) = python() {
        let out = std::process::Command::new(py)
            .arg("-I")
            .arg("-c")
            .arg(format!(
                "import h5py\nwith h5py.File(r'{}','r') as f:\n  \
                 print(sorted(f), sorted(f['g']), sorted(f['h']))",
                path.display()
            ))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8(out.stdout).unwrap().trim(),
            "['a', 'g', 'h'] ['c'] ['d', 'e']"
        );
    }
    std::fs::remove_file(&path).ok();
}
