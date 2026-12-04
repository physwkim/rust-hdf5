#!/usr/bin/env python3
"""Generate the fixture of `tests/mandatory_filter_write.rs`: datasets whose
pipeline holds a mandatory filter no cargo feature builds (ZFP, 32013,
through hdf5plugin 6.0.0), or deflate, which a build without the `deflate`
feature cannot encode.

  mandatory_filter_write.h5: f4[16] of maxshape (None,), chunks of 8,
  values i + 0.5:
    zfp           ZFP mandatory, fill value and time left at their defaults
    zfp_alloc     ZFP mandatory, fill time H5D_FILL_TIME_ALLOC
    zfp_fill      ZFP mandatory, a fill value of 7 (fill time IFSET)
    zfp_optional  ZFP optional
    deflate       deflate mandatory, fill time H5D_FILL_TIME_ALLOC

With the argument "check", and no plugin to be found, the script checks
what libhdf5 does to each of them once opened: H5Dwrite refuses a mandatory
filter it cannot find before writing (H5Dio.c:570-579 at eeba6ab8), and
H5Dset_extent does when the fill time writes fill at allocation
(H5D__check_filters, H5Dint.c:3026-3039); H5Dwrite_chunk and other extends
go ahead, and an optional filter is skipped.

Regenerate with:  python3 gen_mandatory_filter_write.py  (from this dir).
"""
import os
import shutil
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t, h5z

sys.dont_write_bytecode = True

NAME = "mandatory_filter_write.h5"
DATA = np.arange(16, dtype="<f4") + 0.5
ZFP = 32013
ZFP_REVERSIBLE = (5, 0, 0, 0, 0, 0)  # hdf5plugin.Zfp(reversible=True)


def dataset(f, name, fid, flags, cd, fill_time=None, fill=None):
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk((8,))
    dcpl.set_filter(fid, flags, cd)
    if fill_time is not None:
        dcpl.set_fill_time(fill_time)
    if fill is not None:
        dcpl.set_fill_value(np.array(fill, dtype="<f4"))
    space = h5s.create_simple((16,), (h5s.UNLIMITED,))
    ds = h5d.create(f.id, name.encode(), h5t.IEEE_F32LE, space, dcpl=dcpl)
    ds.write(h5s.ALL, h5s.ALL, DATA)


def build():
    import hdf5plugin  # noqa: F401  registers ZFP

    with h5py.File(NAME, "w", libver="latest") as f:
        dataset(f, "zfp", ZFP, h5z.FLAG_MANDATORY, ZFP_REVERSIBLE)
        dataset(f, "zfp_alloc", ZFP, h5z.FLAG_MANDATORY, ZFP_REVERSIBLE,
                fill_time=h5d.FILL_TIME_ALLOC)
        dataset(f, "zfp_fill", ZFP, h5z.FLAG_MANDATORY, ZFP_REVERSIBLE, fill=7.0)
        dataset(f, "zfp_optional", ZFP, h5z.FLAG_OPTIONAL, ZFP_REVERSIBLE)
        dataset(f, "deflate", h5z.FILTER_DEFLATE, h5z.FLAG_MANDATORY, (6,),
                fill_time=h5d.FILL_TIME_ALLOC)
    with h5py.File(NAME, "r") as f:
        assert (f["deflate"][...] == DATA).all()


def refused(op, what):
    try:
        op()
    except Exception as e:  # h5py raises OSError or ValueError
        assert f"required filter {ZFP} is not registered" in str(e), (what, e)
        return
    raise AssertionError(f"{what} went ahead")


def check():
    assert not h5z.filter_avail(ZFP), "a ZFP plugin was found"
    work = "mandatory_filter_write_check.h5"
    shutil.copy(NAME, work)
    with h5py.File(work, "r+") as f:
        zfp = f["zfp"]
        chunk0 = zfp.id.read_direct_chunk((0,))
        refused(lambda: zfp.write_direct(np.zeros(8, "<f4"), np.s_[0:8], np.s_[0:8]),
                "H5Dwrite to zfp")
        assert zfp.id.read_direct_chunk((0,)) == chunk0
        zfp.id.write_direct_chunk((0,), chunk0[1], chunk0[0])
        zfp.resize((24,))
        for name in ("zfp_alloc", "zfp_fill"):
            refused(lambda: f[name].resize((24,)), f"H5Dset_extent of {name}")
            assert f[name].shape == (16,), name
        f["zfp_optional"][0:8] = np.zeros(8, "<f4")
        f.flush()
        info = f["zfp_optional"].id.get_chunk_info(0)
        assert (info.filter_mask, info.size) == (1, 32), info
    with h5py.File(work, "r") as f:
        assert f["zfp"].shape == (24,)
        assert f["zfp_alloc"].shape == (16,)
    os.remove(work)
    print(h5py.version.hdf5_version, "check: passed")


match sys.argv[1:2]:
    case ["check"]:
        check()
    case _:
        build()
