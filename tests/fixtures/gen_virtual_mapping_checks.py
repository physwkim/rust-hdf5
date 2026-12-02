#!/usr/bin/env python3
"""Generate the fixtures of `tests/virtual_mapping_checks.rs`: whether
libhdf5 takes each virtual dataset mapping in CASES, through
`H5Pset_virtual` (H5D_virtual_check_mapping_pre/_post) and then
`H5Dcreate` (H5D_virtual_check_min_dims).

  virtual_mapping_checks-<libhdf5 version>.txt : one line per case, its
      fields as in CASES, then "ok", or "ERR" and the innermost reason
      h5py reports.

A field is "-" for none: a scalar extent, or maxdims equal to dims. An
extent is dims joined by "x". A selection is "all", "none", "points" (the
element 0) or "h:start;stride;count;block", each joined by "," per
dimension, "U" for H5S_UNLIMITED. The virtual space is the dataset's
extent, or the selection's bounds where their ranks differ (the crate
binds a virtual selection to the dataset).

Regenerate with:  python3 gen_virtual_mapping_checks.py  (from this dir),
once under each libhdf5.
Requires h5py (libhdf5).
"""
import os
import re
import tempfile

import h5py
from h5py import h5d, h5p, h5s, h5t

U = h5s.UNLIMITED

# name, virtual selection, source file, source dataset, source extent,
# source selection, dataset dims, dataset maxdims
CASES = [
    ("all_all_equal", "all", ".", "s", "10", "all", "10", "-"),
    ("all_all_counts_differ", "all", ".", "s", "12", "all", "10", "-"),
    ("all_all_other_shape", "all", ".", "s", "10", "all", "2x5", "-"),
    ("hyper_hyper_counts_differ", "h:0;1;1;10", ".", "s", "20", "h:0;1;1;8", "10", "-"),
    ("all_hyper_counts_differ", "all", ".", "s", "20", "h:0;1;1;8", "10", "-"),
    ("source_past_its_extent", "h:0;1;1;10", ".", "s", "10", "h:5;1;1;10", "10", "-"),
    ("strided_blocks", "h:0;4;2;3", ".", "s", "6", "all", "10", "-"),
    ("none_none", "none", ".", "s", "5", "none", "10", "-"),
    ("none_all", "none", ".", "s", "5", "all", "10", "-"),
    ("all_none", "all", ".", "s", "5", "none", "10", "-"),
    ("empty_hyper_none", "h:0;1;0;1", ".", "s", "5", "none", "10", "-"),
    ("empty_hyper_all", "h:0;1;0;1", ".", "s", "5", "all", "10", "-"),
    ("scalar_scalar", "all", ".", "s", "-", "all", "-", "-"),
    ("scalar_all_two", "all", ".", "s", "2", "all", "-", "-"),
    ("scalar_one_element", "all", ".", "s", "5", "h:2;1;1;1", "-", "-"),
    ("scalar_none", "all", ".", "s", "5", "none", "-", "-"),
    ("zero_all_all", "all", ".", "s", "0", "all", "0", "-"),
    ("zero_all_three", "all", ".", "s", "3", "all", "0", "-"),
    ("bounded_over_unlimited", "h:0;1;1;10", ".", "s", "10", "h:0;1;U;1", "10", "-"),
    ("unlimited_both", "h:0;1;U;1", ".", "s", "10", "h:0;1;U;1", "10", "U"),
    ("unlimited_fixed_max", "h:0;1;U;1", ".", "s", "10", "h:0;1;U;1", "10", "10"),
    ("unlimited_non_unlim_differ", "h:0,0;1,1;2,U;1,1", ".", "s", "3x10",
     "h:0,0;1,1;3,U;1,1", "4x10", "4xU"),
    ("unlimited_bounded_past_extent", "h:0,0;1,1;2,U;1,1", ".", "s", "2x10",
     "h:0,0;1,1;2,U;1,1", "1x10", "1xU"),
    ("unlimited_bounded_within", "h:0,0;1,1;2,U;1,1", ".", "s", "2x10",
     "h:0,0;1,1;2,U;1,1", "2x10", "2xU"),
    ("unlimited_start_past_extent", "h:20;1;U;1", ".", "s", "10", "h:0;1;U;1", "10", "U"),
    ("printf_block_matches", "h:0;5;U;5", "f%b.h5", "s", "5", "all", "10", "U"),
    ("printf_block_differs", "h:0;5;U;5", "f%b.h5", "s", "6", "all", "10", "U"),
    ("printf_dataset_name", "h:0;5;U;5", ".", "s%b", "5", "h:0;1;1;5", "10", "U"),
    ("printf_without_specifier", "h:0;5;U;5", ".", "s", "5", "all", "10", "U"),
    ("printf_specifier_bounded", "all", "f%b.h5", "s", "10", "all", "10", "-"),
    ("printf_specifier_unlimited_source", "h:0;1;U;1", "f%b.h5", "s", "10",
     "h:0;1;U;1", "10", "U"),
    ("virtual_past_extent", "h:4;1;1;8", ".", "s", "8", "all", "8", "-"),
    ("virtual_within_extent", "h:4;1;1;8", ".", "s", "8", "all", "12", "-"),
    ("virtual_past_zero_extent", "h:0;1;1;5", ".", "s", "5", "all", "0", "U"),
    ("virtual_rank_past_extent", "h:0;1;1;10", ".", "s", "10", "all", "2x5", "-"),
    ("virtual_rank1_on_rank2", "h:0;1;1;2", ".", "s", "2", "all", "4x5", "-"),
    ("virtual_rank2_on_rank1", "h:0,0;1,1;1,1;2,5", ".", "s", "10", "all", "10", "-"),
    ("virtual_points", "points", ".", "s", "1", "all", "10", "-"),
    ("source_points", "h:0;1;1;1", ".", "s", "10", "points", "10", "-"),
]


def extent(field):
    if field == "-":
        return None
    return tuple(U if d == "U" else int(d) for d in field.split("x"))


def hyperslab(field):
    return [tuple(U if v == "U" else int(v) for v in part.split(","))
            for part in field[2:].split(";")]


def space(dims, sel, maxdims=None):
    s = h5s.create(h5s.SCALAR) if dims is None else h5s.create_simple(dims, maxdims)
    if sel == "none":
        s.select_none()
    elif sel == "points":
        s.select_elements([[0] * len(dims)])
    elif sel.startswith("h:"):
        start, stride, count, block = hyperslab(sel)
        s.select_hyperslab(start, count, stride, block)
    return s


def virtual_extent(sel, dims):
    """The dataset's extent, or the selection's bounds where its rank
    differs."""
    if not sel.startswith("h:"):
        return dims
    start, stride, count, block = hyperslab(sel)
    if dims is not None and len(start) == len(dims):
        return dims
    return tuple(s + (c - 1) * t + b for s, t, c, b in zip(start, stride, count, block))


def answer(case):
    _, vsel, sfile, sdset, sdims, ssel, dims, maxdims = case
    dims, maxdims = extent(dims), extent(maxdims)
    with tempfile.TemporaryDirectory() as tmp:
        with h5py.File(os.path.join(tmp, "v.h5"), "w") as f:
            dcpl = h5p.create(h5p.DATASET_CREATE)
            try:
                vdims = virtual_extent(vsel, dims)
                dcpl.set_virtual(space(vdims, vsel), sfile.encode(), sdset.encode(),
                                 space(extent(sdims), ssel))
                h5d.create(f.id, b"v", h5t.STD_I32LE, space(dims, "all", maxdims), dcpl=dcpl)
            except Exception as e:
                return "ERR " + re.search(r"\((.*)\)$", str(e).splitlines()[0]).group(1)
    return "ok"


if __name__ == "__main__":
    out = f"virtual_mapping_checks-{h5py.version.hdf5_version}.txt"
    with open(out, "w") as f:
        for case in CASES:
            f.write(" ".join(case) + " " + answer(case) + "\n")
    print(out)
