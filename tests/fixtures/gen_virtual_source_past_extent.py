#!/usr/bin/env python3
"""Generate the fixtures of `tests/virtual_source_past_extent.rs`: virtual
datasets whose bounded mapping reads more of its source than the source's
extent holds, because the source shrank, is empty, or is smaller than the
mapping says. libhdf5 keeps the source selection where the mapping puts it,
under the source's extent (`H5S_extent_copy`, H5Dvirtual.c:1453-1457 at
eeba6ab8), and reads it through the source's own storage
(`H5D__virtual_read_one_src`, :3286-3302): every chunk the selection meets
is looked up in the index and read whole, past the extent too.

  virtual_source_past_extent.h5 : made by libhdf5 1.14.6, libver latest.
  Each virtual dataset is int32 with fill -1 and maps [0, n) of its source
  (n its own shape); every chunked source has fill 7.
      "s1"    int32 [1, 2, 3, 4], chunks (2,), max unlimited, shrunk to 2
      "s3"    as "s1", shrunk to 3: the shrink fills the cut edge chunk
      "s0"    int32 (0,), chunks (2,), max unlimited, nothing stored
      "zc"    int32 (0,), contiguous, default fill, nothing stored
      "s16"   int16 [1, 2, 3, 4] as "s1"
      "simp"  int32 [1, 2, 3, 4], chunks (2,), allocated early with a fixed
              maximum (an implicit index), shrunk to 2
      "s2d"   int32 (3, 4) = 0..11, chunks (2, 2), shrunk to (2, 3)
      "sb"    int32 [5, 6]; "inner" a virtual (2,) of fill 9 over it
      "sc"    int32 [1, 2], contiguous; "scp" the same, compact
      "sd"    int32 (3,), chunks (4,): chunk 0 written directly as
              [20, 21, 22, 99], its last element past the extent
      "snever" int32 [1..8], chunks (4,), fill time never, shrunk to 5
      "sdflt" int32 [1..8], chunks (4,), default fill 0, shrunk to 5
      "sfa"   int32 [1, 2, 3], chunks (2,), max 8 (a fixed array of 4)
      "simp8" int32 [1, 2, 3], chunks (2,), max 8, allocated early (an
              implicit index of 4 chunks)
      "ssingle" int32 [50..53], one chunk (a single-chunk index)
      "sfixed" int32 [60..63], chunks (2,) (a fixed array of 2)
      "sea2"  int32 (4, 4) = 100 * row + col, chunks (2, 2), max (U, 4)
      "scols" int32 (4, 6) = 100 * row + col, chunks (2, 2), max (U, U),
              shrunk to (4, 3)
      "sxu"   int32 (3,) in one external file slot of unlimited size,
              "past_unlim.bin" = int32 [200..209]
      "sxe"   int32 (3,) in one slot of 12 bytes, "past_exact.bin" =
              int32 [100..109]
      "sx2"   int32 (2, 3) in one unlimited slot, "past_rows.bin" = int32
              [300..319]
      "sx2p"  int32 (2, 3) in one slot of 32 bytes, "past_part.bin" =
              int32 [700..711]
  Both versions read:
      v1 [1, 2, 7, 7], v3 [1, 2, 3, 7], v0 [7, 7, 7, 7], vzc [0, 0, 0, 0],
      v16 [1, 2, 7, 7], vimp [1, 2, 7, 7], outer [5, 6, 9, 9], vstride
      (elements 0 and 2 of "s1") [1, 7], v2d rows [0, 1, 2, 7] [4, 5, 6, 7]
      [7, 7, 7, 7] (past the extent in both dimensions, but past the chunk
      grid only in rows): what the shrink left stored, and the fill where
      it removed a chunk.
      vd (8,) [20, 21, 22, 99, 7, 7, 7, 7], the stored element past the
      extent included; vnever (8,) [1..5, 7, 7, 7] and vdflt (8,)
      [1..5, 0, 0, 0], the shrink's fill as stored in the edge chunk.
      vfa (8,) [1, 2, 3, 7, 7, 7, 7, 7]; vimp8 (8,) [1, 2, 3, 7, 0, 0, 0, 0],
      the implicit index's allocated slots past the extent.
      vxu (10,) [200..209] and vx2rows (3, 3) [300..308]: the external
      file's bytes past the extent along the slowest dimension.
      vx2part (1, 2) = sx2p[2:3, 0:2] [[706, 707]]: a row the slot holds
      only part of, read up to the slot's end.
  Both versions read bytes no element at that place holds, or fail:
      vc (4,) the file after the block ([1, 2, 20, 21] here), vcp (4,)
      the memory after the compact data (zeros on 1.14.6, garbage on
      2.0); vimp10 (10,) the file past the implicit index's allocation;
      vsingle (8,) chunk 0 again; vfixed (8,) past the fixed array's two
      entries, garbage on one version and "addr overflow" on the other,
      by layout; vea2 (1, 8) the chunk at (1, 0) for the one at (0, 2);
      vx2cols (2, 4) element (1, 0) for (0, 3); vxe (10,) and vx2full
      (3, 3) fail ("read past logical end of file").
  Both versions fail with "can't insert duplicate key" on vcols (4, 6) and
  vcols_stride (4, 3) (every other column of "scols"): past the chunk grid
  in a faster dimension libhdf5 keys chunks by the extent's grid.

  virtual_source_past_extent_v1.h5 : made by libhdf5 1.14.6, libver
  earliest (version 1 B-tree indexes), sources of fill 7.
      "s"     int32 [1..8], chunks (2,), max unlimited, its stored extent
              patched from 8 to 3: chunks past it stay in the index
      "sfix"  int32 [1, 2, 3], chunks (2,), fixed shape
      "smax"  int32 [1, 2, 3], chunks (2,), max 6
  Both versions read v (8,) [1..8], vfix and vmax (10,) [1, 2, 3, 7 x 7].

Regenerate with:  python3 gen_virtual_source_past_extent.py  (from this
dir), under libhdf5 1.14.6.
Requires h5py (libhdf5), numpy.
"""
import os
import shutil
import tempfile

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

NAME = "virtual_source_past_extent.h5"
NAME_V1 = "virtual_source_past_extent_v1.h5"
U = h5s.UNLIMITED
HERE = os.path.dirname(os.path.abspath(__file__))


def shrunk(f, name, data, to, dtype="<i4", chunks=2):
    d = f.create_dataset(name, data=np.array(data, dtype=dtype), maxshape=(None,) * np.ndim(data),
                         chunks=(chunks,) * np.ndim(data), fillvalue=7)
    d.resize(to)


def vds(f, name, src, shape, fill=-1, src_shape=None, srcsel=None):
    lay = h5py.VirtualLayout(shape=shape, dtype="<i4")
    sl = tuple(slice(0, n) for n in shape)
    source = h5py.VirtualSource(".", src, shape=src_shape or shape)
    lay[sl] = source[srcsel if srcsel is not None else sl]
    f.create_virtual_dataset(name, lay, fillvalue=fill)


def early_dcpl(chunk):
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk(chunk)
    dcpl.set_alloc_time(h5d.ALLOC_TIME_EARLY)
    dcpl.set_fill_value(np.array(7, dtype="<i4"))
    return dcpl


def show(path, names):
    with h5py.File(path, "r") as f:
        for name in names:
            try:
                print(h5py.version.hdf5_version, name, f[name][()].tolist())
            except Exception as e:  # noqa: BLE001 - the failure is the answer
                print(h5py.version.hdf5_version, name, "ERR", str(e)[:90])


def make_latest():
    np.arange(200, 210, dtype="<i4").tofile("past_unlim.bin")
    np.arange(100, 110, dtype="<i4").tofile("past_exact.bin")
    np.arange(300, 320, dtype="<i4").tofile("past_rows.bin")
    np.arange(700, 712, dtype="<i4").tofile("past_part.bin")
    with h5py.File(NAME, "w", libver="latest") as f:
        shrunk(f, "s1", [1, 2, 3, 4], (2,))
        shrunk(f, "s3", [1, 2, 3, 4], (3,))
        f.create_dataset("s0", shape=(0,), maxshape=(None,), chunks=(2,), dtype="<i4", fillvalue=7)
        f.create_dataset("zc", shape=(0,), dtype="<i4")
        shrunk(f, "s16", [1, 2, 3, 4], (2,), dtype="<i2")
        simp = h5d.create(f.id, b"simp", h5t.STD_I32LE, h5s.create_simple((4,), (4,)),
                          dcpl=early_dcpl((2,)))
        simp.write(h5s.ALL, h5s.ALL, np.array([1, 2, 3, 4], dtype="<i4"))
        simp.set_extent((2,))
        shrunk(f, "s2d", np.arange(12).reshape(3, 4), (2, 3))
        f.create_dataset("sb", data=np.array([5, 6], dtype="<i4"))
        f.create_dataset("sc", data=np.array([1, 2], dtype="<i4"))
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_layout(h5d.COMPACT)
        scp = h5d.create(f.id, b"scp", h5t.STD_I32LE, h5s.create_simple((2,)), dcpl=dcpl)
        scp.write(h5s.ALL, h5s.ALL, np.array([1, 2], dtype="<i4"))
        d = f.create_dataset("sd", shape=(3,), chunks=(4,), maxshape=(None,), dtype="<i4", fillvalue=7)
        d.id.write_direct_chunk((0,), np.array([20, 21, 22, 99], dtype="<i4").tobytes())
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_chunk((4,))
        dcpl.set_fill_time(h5d.FILL_TIME_NEVER)
        dcpl.set_fill_value(np.array(7, dtype="<i4"))
        never = h5d.create(f.id, b"snever", h5t.STD_I32LE, h5s.create_simple((8,), (U,)), dcpl=dcpl)
        never.write(h5s.ALL, h5s.ALL, np.arange(1, 9, dtype="<i4"))
        never.set_extent((5,))
        d = f.create_dataset("sdflt", data=np.arange(1, 9, dtype="<i4"), chunks=(4,), maxshape=(None,))
        d.resize((5,))
        f.create_dataset("sfa", data=np.array([1, 2, 3], dtype="<i4"), chunks=(2,), maxshape=(8,),
                         fillvalue=7)
        simp8 = h5d.create(f.id, b"simp8", h5t.STD_I32LE, h5s.create_simple((3,), (8,)),
                           dcpl=early_dcpl((2,)))
        simp8.write(h5s.ALL, h5s.ALL, np.array([1, 2, 3], dtype="<i4"))
        f.create_dataset("ssingle", data=np.arange(50, 54, dtype="<i4"), chunks=(4,), fillvalue=7)
        f.create_dataset("sfixed", data=np.arange(60, 64, dtype="<i4"), chunks=(2,), fillvalue=7)
        grid = 100 * np.arange(4)[:, None] + np.arange(6)
        f.create_dataset("sea2", data=grid[:, :4].astype("<i4"), chunks=(2, 2), maxshape=(None, 4),
                         fillvalue=7)
        shrunk(f, "scols", grid, (4, 3))
        f.create_dataset("sxu", shape=(3,), dtype="<i4", external=[("past_unlim.bin", 0, h5py.h5f.UNLIMITED)])
        f.create_dataset("sxe", shape=(3,), dtype="<i4", external=[("past_exact.bin", 0, 12)])
        f.create_dataset("sx2", shape=(2, 3), dtype="<i4", external=[("past_rows.bin", 0, h5py.h5f.UNLIMITED)])
        f.create_dataset("sx2p", shape=(2, 3), dtype="<i4", external=[("past_part.bin", 0, 32)])
        for v, s in [("v1", "s1"), ("v3", "s3"), ("v0", "s0"), ("vzc", "zc"), ("v16", "s16"),
                     ("vimp", "simp"), ("vc", "sc"), ("vcp", "scp")]:
            vds(f, v, s, (4,))
        vds(f, "v2d", "s2d", (3, 4))
        vds(f, "inner", "sb", (2,), fill=9)
        vds(f, "outer", "inner", (4,))
        v = h5s.create_simple((2,))
        v.select_hyperslab((0,), (2,), (1,), (1,))
        s = h5s.create_simple((4,), (U,))
        s.select_hyperslab((0,), (2,), (2,), (1,))
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_fill_value(np.array(-1, dtype="<i4"))
        dcpl.set_virtual(v, b".", b"s1", s)
        h5d.create(f.id, b"vstride", h5t.STD_I32LE, h5s.create_simple((2,)), dcpl=dcpl)
        for v, s in [("vd", "sd"), ("vnever", "snever"), ("vdflt", "sdflt"), ("vfa", "sfa"),
                     ("vimp8", "simp8"), ("vsingle", "ssingle"), ("vfixed", "sfixed")]:
            vds(f, v, s, (8,))
        vds(f, "vimp10", "simp8", (10,))
        vds(f, "vea2", "sea2", (1, 8), src_shape=(4, 8), srcsel=np.s_[0:1, 0:8])
        vds(f, "vcols", "scols", (4, 6))
        vds(f, "vcols_stride", "scols", (4, 3), src_shape=(4, 6), srcsel=np.s_[:, ::2])
        vds(f, "vxu", "sxu", (10,))
        vds(f, "vxe", "sxe", (10,))
        vds(f, "vx2rows", "sx2", (3, 3))
        vds(f, "vx2cols", "sx2", (2, 4))
        vds(f, "vx2part", "sx2p", (1, 2), src_shape=(3, 3), srcsel=np.s_[2:3, 0:2])
        vds(f, "vx2full", "sx2p", (3, 3))
    with h5py.File(NAME, "r") as f:
        assert f["simp"].id.get_create_plist().get_alloc_time() == h5d.ALLOC_TIME_EARLY
    show(NAME, ["v1", "v3", "v0", "vzc", "v16", "vimp", "v2d", "outer", "vstride", "vc", "vcp",
                "vd", "vnever", "vdflt", "vfa", "vimp8", "vimp10", "vsingle", "vfixed", "vea2",
                "vcols", "vcols_stride", "vxu", "vxe", "vx2rows", "vx2cols",
                "vx2part", "vx2full"])


def make_v1():
    q = lambda *v: b"".join(int(x).to_bytes(8, "little") for x in v)  # noqa: E731
    with h5py.File(NAME_V1, "w", libver="earliest") as f:
        f.create_dataset("s", data=np.arange(1, 9, dtype="<i4"), chunks=(2,), maxshape=(None,), fillvalue=7)
        f.create_dataset("sfix", data=np.array([1, 2, 3], dtype="<i4"), chunks=(2,), fillvalue=7)
        f.create_dataset("smax", data=np.array([1, 2, 3], dtype="<i4"), chunks=(2,), maxshape=(6,),
                         fillvalue=7)
        vds(f, "v", "s", (8,))
        vds(f, "vfix", "sfix", (10,))
        vds(f, "vmax", "smax", (10,))
    b = bytearray(open(NAME_V1, "rb").read())
    at = [i for i in range(len(b) - 15) if b[i:i + 16] == q(8, U)]
    assert len(at) == 1, at
    b[at[0]:at[0] + 16] = q(3, U)
    open(NAME_V1, "wb").write(b)
    with h5py.File(NAME_V1, "r") as f:
        assert f["s"].shape == (3,)
    show(NAME_V1, ["v", "vfix", "vmax"])


# libhdf5 finds a relative external file name in the working directory.
work = tempfile.mkdtemp()
try:
    os.chdir(work)
    make_latest()
    make_v1()
    for name in (NAME, NAME_V1):
        shutil.copy(name, os.path.join(HERE, name))
finally:
    os.chdir(HERE)
    shutil.rmtree(work)
