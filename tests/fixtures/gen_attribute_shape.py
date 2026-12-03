#!/usr/bin/env python3
"""Generate the fixture of `tests/attribute_shape.rs`: attributes of every
dataspace class on the root group and on a dataset "d", and print what
`H5Aget_space` gives for each — its class and `H5Sget_simple_extent_dims`.

  attribute_shape.h5 (libver earliest):
    scalar int64 scalar        vec   int32 [3]
    grid   float64 [2, 3]      cube  uint8 [2, 1, 4]
    zero   int32 [0]           null  int32, NULL dataspace (h5py.Empty)
    s      fixed string scalar sv    variable-length strings [2]

Regenerate with:  python3 gen_attribute_shape.py  (from this dir); with a
file argument it only prints that file's answers.
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np

NAME = "attribute_shape.h5"


def fill(obj):
    obj.attrs["scalar"] = np.int64(7)
    obj.attrs["vec"] = np.arange(3, dtype="<i4")
    obj.attrs["grid"] = np.arange(6, dtype="<f8").reshape(2, 3)
    obj.attrs["cube"] = np.arange(8, dtype="u1").reshape(2, 1, 4)
    obj.attrs["zero"] = np.zeros(0, dtype="<i4")
    obj.attrs["null"] = h5py.Empty("<i4")
    obj.attrs["s"] = np.bytes_(b"abc")
    obj.attrs.create("sv", ["x", "yz"], dtype=h5py.string_dtype())


def report(path):
    classes = {h5py.h5s.SCALAR: "scalar", h5py.h5s.SIMPLE: "simple", h5py.h5s.NULL: "null"}
    with h5py.File(path, "r") as f:
        print(h5py.version.hdf5_version, path)
        for obj in (f, f["d"]):
            for name in obj.attrs:
                space = h5py.h5a.open(obj.id, name.encode()).get_space()
                kind = classes[space.get_simple_extent_type()]
                dims = space.get_simple_extent_dims() if kind != "null" else ()
                print(f"  {obj.name} {name}: {kind} {dims}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        with h5py.File(NAME, "w", libver="earliest") as f:
            fill(f)
            fill(f.create_dataset("d", data=np.arange(4, dtype="<i4")))
        report(NAME)
