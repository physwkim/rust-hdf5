#!/usr/bin/env python3
"""Generate the fixture of `tests/nbit_compound_order.rs`: the nbit
parameters libhdf5 1.14.6 and 2.0 store for compounds whose members were
inserted out of offset order. H5T_set_loc sorts by offset every compound that
holds a variable-length or reference type (H5T.c:6948-6949 at eeba6ab8)
before H5Z_set_local walks it (H5Dint.c:584, 1281); any other compound keeps
its insertion order.

  nbit_compound_order.h5 : int [8] chunk [4], nbit, one dataset per CASES
  entry; ROWS written to each but "ref".

Regenerate with:  python3 gen_nbit_compound_order.py  (from this dir)
"""
import h5py
import numpy as np

NAME = "nbit_compound_order.h5"
T = h5py.h5t
VSEQ = T.vlen_create(T.STD_U8LE)


def bits(base, precision):
    t = base.copy()
    t.set_precision(precision)
    return t


def compound(size, members):
    t = T.create(T.COMPOUND, size)
    for name, offset, mtype in members:
        t.insert(name.encode(), offset, mtype)
    return t


def inner():
    return compound(28, [("v", 8, VSEQ), ("a", 0, T.STD_I32LE), ("b", 24, T.STD_I32LE)])


CASES = {
    "vl": compound(28, [
        ("v", 8, VSEQ), ("a", 0, bits(T.STD_I32LE, 20)),
        ("b", 24, T.STD_I32LE), ("c", 4, T.STD_I32LE),
    ]),
    "plain": compound(12, [
        ("b", 8, T.STD_I32LE), ("a", 0, bits(T.STD_I32LE, 20)), ("c", 4, T.STD_I16LE),
    ]),
    "ref": compound(16, [("r", 8, T.STD_REF_OBJ), ("a", 0, T.STD_I32LE), ("c", 4, T.STD_I16LE)]),
    "nested_vl": compound(32, [("n", 4, inner()), ("z", 0, T.STD_I32LE)]),
}


def vbytes(i):
    return np.arange(i % 3, dtype="u1") + i


def rows(name, dtype):
    """What each written dataset holds, by member name."""
    r = np.zeros(8, dtype=dtype)
    for i in range(8):
        values = {
            "vl": {"v": vbytes(i), "a": i - 3, "b": -i, "c": i * 1000},
            "plain": {"b": i * 7, "a": i - 3, "c": -i},
            "nested_vl": {"z": i * 11},
        }[name]
        for field, value in values.items():
            r[field][i] = value
        if name == "nested_vl":
            n = r["n"]
            n["v"][i], n["a"][i], n["b"][i] = vbytes(i), i, -i
            r["n"] = n
    return r


with h5py.File(NAME, "w") as f:
    for name, t in CASES.items():
        p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        p.set_chunk((4,))
        # What H5Pset_nbit appends (H5Pdcpl.c:3001); h5py has no set_nbit.
        p.set_filter(h5py.h5z.FILTER_NBIT, h5py.h5z.FLAG_OPTIONAL, ())
        h5py.h5d.create(f.id, name.encode(), t, h5py.h5s.create_simple((8,)), dcpl=p)
        if name != "ref":
            f[name][...] = rows(name, f[name].dtype)

with h5py.File(NAME, "r") as f:
    for name in CASES:
        if name != "ref":
            assert repr(f[name][()].tolist()) == repr(rows(name, f[name].dtype).tolist()), name
