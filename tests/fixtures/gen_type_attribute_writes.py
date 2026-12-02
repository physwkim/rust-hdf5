#!/usr/bin/env python3
"""Generate the fixtures of `tests/type_attribute_writes.rs`: committed
datatypes with attributes of their own.

  type_attribute_writes.h5 (libver latest),
  type_attribute_writes_v1.h5 (libver earliest):
    "t"   int32, attributes "a" (3) and "f" (float64[3]); the type of the
          dataset "d" (int32[2]) and of "tt"'s attribute "x", so 3 links
    "td"  float32, attributes "k0".."k9" (0..9), dense in the latest file
    "tt"  int16, attributes "x" (5, of type "t") and "y" (1)

Prints what libhdf5 does with each through `H5Awrite`.

Regenerate with:  python3 gen_type_attribute_writes.py  (from this dir)
Requires h5py (libhdf5).
"""
import shutil

import h5py
import numpy as np


def make(path, libver):
    with h5py.File(path, "w", libver=libver) as f:
        f["t"] = np.dtype("<i4")
        f["t"].attrs["a"] = np.int32(3)
        f["t"].attrs["f"] = np.array([1.5, 2.5, 3.5])
        f.create_dataset("d", data=np.array([1, 2], dtype="<i4"), dtype=f["t"])
        f["td"] = np.dtype("<f4")
        for i in range(10):
            f["td"].attrs[f"k{i}"] = np.int32(i)
        f["tt"] = np.dtype("<i2")
        f["tt"].attrs.create("x", 5, dtype=f["t"])
        f["tt"].attrs["y"] = np.int32(1)


def state(path):
    with h5py.File(path, "r") as f:
        out = []
        for n in ["t", "td", "tt"]:
            if n not in f:
                continue
            o = f[n]
            values = ",".join(f"{k}={np.asarray(o.attrs[k]).tolist()}" for k in o.attrs)
            out.append(f"{n} rc={h5py.h5o.get_info(o.id).rc} {values}")
        return "; ".join(out)


def session(src, label, work):
    dst = src.replace(".h5", f"_{label}.tmp.h5")
    shutil.copy(src, dst)
    with h5py.File(dst, "r+") as f:
        work(f)
    print(f"  {label}: {state(dst)}")


def write(f, obj, name, value):
    a = h5py.h5a.open(f[obj].id, name.encode())
    a.write(np.asarray(value, dtype=a.dtype))


def writes(f):
    write(f, "t", "a", 9)
    write(f, "td", "k5", 55)
    write(f, "tt", "y", 2)


for path, libver in [("type_attribute_writes.h5", "latest"),
                     ("type_attribute_writes_v1.h5", "earliest")]:
    make(path, libver)
    print(f"{path} (libhdf5 {h5py.version.hdf5_version}): {state(path)}")
    session(path, "writes", writes)
