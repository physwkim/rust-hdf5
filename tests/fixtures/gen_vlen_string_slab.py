"""Variable-length string datasets of rank 2 and 3, and what libhdf5 reads
and writes through a hyperslab of each.

vlen_string_slab.h5 (libver latest), UTF-8 variable-length strings:
  "contig"  shape (3, 4), contiguous
  "chunked" shape (4, 6), chunks (2, 4), maxshape (None, 6)
  "cube"    shape (2, 3, 4), chunks (1, 2, 3)
Element (i, j[, k]) holds "<name>-i.j[.k]" with a run of "é" or "한" whose
length varies, so objects of several sizes share the global heap.

vlen_string_slab.txt, tab-separated, values joined by "|":
  read   <ds> <starts> <counts> <values h5py reads from the slab>
  write  <ds> <starts> <counts> <values> <whole dataset after h5py writes
         the values into the slab of a fresh copy>
  grow   <ds> <new shape> <starts> <counts> <values> <whole dataset after
         h5py resizes a fresh copy and writes the slab>
Run under libhdf5 1.14.6 and 2.0; both write the same text.
"""

import os
import shutil
import sys
import tempfile

import h5py
import numpy as np

NAME = "vlen_string_slab.h5"
PLAN = "vlen_string_slab.txt"

READS = [
    ("contig", (1, 1), (2, 3)),
    ("contig", (0, 0), (3, 4)),
    ("contig", (2, 3), (1, 1)),
    ("chunked", (1, 2), (2, 3)),
    ("chunked", (0, 4), (4, 2)),
    ("cube", (0, 1, 1), (2, 2, 3)),
]
WRITES = [
    ("contig", (1, 1), (2, 2)),
    ("chunked", (1, 3), (2, 2)),
    ("chunked", (0, 0), (4, 6)),
    ("cube", (1, 0, 2), (1, 3, 2)),
]
GROWS = [
    ("chunked", (6, 6), (4, 0), (2, 6)),
    ("chunked", (6, 6), (5, 2), (1, 2)),
]


def value(name, index):
    tail = ("é", "한")[sum(index) % 2] * (sum(index) % 5)
    return f"{name}-{'.'.join(map(str, index))}{tail}"


def make(path):
    dt = h5py.string_dtype("utf-8")
    with h5py.File(path, "w", libver="latest") as f:
        for name, shape, chunks, maxshape in (
            ("contig", (3, 4), None, None),
            ("chunked", (4, 6), (2, 4), (None, 6)),
            ("cube", (2, 3, 4), (1, 2, 3), None),
        ):
            ds = f.create_dataset(name, shape, dtype=dt, chunks=chunks, maxshape=maxshape)
            data = np.empty(shape, dtype=object)
            for index in np.ndindex(*shape):
                data[index] = value(name, index)
            ds[...] = data


def slab(starts, counts):
    return tuple(slice(s, s + c) for s, c in zip(starts, counts))


def flat(array):
    return "|".join(np.asarray(array, dtype=object).ravel().tolist())


def new_values(name, counts):
    return [f"new-{name}-{i}" + "ü" * (i % 3) for i in range(int(np.prod(counts)))]


def csv(t):
    return ",".join(map(str, t))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    base = os.path.join(here, NAME)
    make(base)
    lines = []
    with h5py.File(base, "r") as f:
        for name, starts, counts in READS:
            got = f[name].asstr()[slab(starts, counts)]
            lines.append(f"read\t{name}\t{csv(starts)}\t{csv(counts)}\t{flat(got)}")
    with tempfile.TemporaryDirectory() as tmp:
        copy = os.path.join(tmp, NAME)
        for name, starts, counts in WRITES:
            shutil.copy(base, copy)
            values = new_values(name, counts)
            with h5py.File(copy, "r+") as f:
                ds = f[name]
                ds[slab(starts, counts)] = np.array(values, dtype=object).reshape(counts)
            with h5py.File(copy, "r") as f:
                whole = f[name].asstr()[...]
            lines.append(
                f"write\t{name}\t{csv(starts)}\t{csv(counts)}\t{'|'.join(values)}\t{flat(whole)}"
            )
        for name, shape, starts, counts in GROWS:
            shutil.copy(base, copy)
            values = new_values(name, counts)
            with h5py.File(copy, "r+") as f:
                ds = f[name]
                ds.resize(shape)
                ds[slab(starts, counts)] = np.array(values, dtype=object).reshape(counts)
            with h5py.File(copy, "r") as f:
                whole = f[name].asstr()[...]
            lines.append(
                f"grow\t{name}\t{csv(shape)}\t{csv(starts)}\t{csv(counts)}\t"
                f"{'|'.join(values)}\t{flat(whole)}"
            )
    with open(os.path.join(here, PLAN), "w") as out:
        out.write("\n".join(lines) + "\n")
    print(h5py.version.hdf5_version, file=sys.stderr)


if __name__ == "__main__":
    main()
