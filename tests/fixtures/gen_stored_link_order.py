#!/usr/bin/env python3
"""Generate the fixture of `tests/stored_link_order.rs`: groups whose link
messages are stored in an order other than by name, which libhdf5's native
iteration (and so `H5Rget_name`'s depth-first visit) walks as stored.

  stored_link_order.h5 : libver v108. root holding group "zz" (holding
                         dataset "d"), then group "aa" (holding a hard link
                         "d" to /zz/d), then group "g" holding groups "zz",
                         "aa", "mm", then group "t" tracking creation order
                         holding groups "z", "y", "x", then group "k" holding
                         group "zz", dataset "aa", soft link "mm", hard link
                         "hh" to /zz/d, group "bb", dataset "cc".

libhdf5 1.14.6 and 2.0 agree on each change below, which this script
replays and checks: native order after the session, and for "t" creation
order too.

  attribute on "g"         : g: zz, aa, mm
  "g/bb" created           : g: zz, aa, mm, bb
  "g/zz" deleted, "g/bb"   : g: aa, mm, bb
  "t/w" created            : t: z, y, x, w (creation order the same)
  "t/y" deleted, "t/w"     : t: z, x, w (creation order the same)
  attribute on the root    : root: zz, aa, g, t, k; /zz/d's reference names
                             it "/zz/d"
  attribute on "k"         : k: zz, aa, mm, hh, bb, cc
  "k/dd" created           : k: zz, aa, mm, hh, bb, cc, dd

Not every order is kept: an attribute on "t" outgrows its header, and the
new chunk libhdf5 opens takes "z" with it (H5O__alloc_new_chunk), leaving
y, x, z. That case depends on the header's byte layout and is not checked.

Regenerate with:  python3 gen_stored_link_order.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

NAME = "stored_link_order.h5"


def native(g, idx=h5py.h5.INDEX_NAME):
    out = []
    g.id.links.iterate(lambda n: out.append(n.decode()), idx_type=idx,
                       order=h5py.h5.ITER_NATIVE)
    return out


def replay(change, check):
    shutil.copy(NAME, "tmp.h5")
    with h5py.File("tmp.h5", "r+") as f:
        change(f)
    with h5py.File("tmp.h5", "r") as f:
        check(f)
    os.remove("tmp.h5")


with h5py.File(NAME, "w", libver=("v108", "v108")) as f:
    f.create_group("zz").create_dataset("d", data=np.arange(3))
    f.create_group("aa")["d"] = f["zz/d"]
    g = f.create_group("g")
    for n in ["zz", "aa", "mm"]:
        g.create_group(n)
    t = f.create_group("t", track_order=True)
    for n in ["z", "y", "x"]:
        t.create_group(n)
    k = f.create_group("k")
    k.create_group("zz")
    k.create_dataset("aa", data=np.arange(2))
    k["mm"] = h5py.SoftLink("/zz/d")
    k["hh"] = f["zz/d"]
    k.create_group("bb")
    k.create_dataset("cc", data=np.arange(2))


def g_is(names):
    def check(f):
        assert native(f["g"]) == names, native(f["g"])
    return check


replay(lambda f: f["g"].attrs.__setitem__("q", 1), g_is(["zz", "aa", "mm"]))
replay(lambda f: f["g"].create_group("bb"), g_is(["zz", "aa", "mm", "bb"]))


def del_add(f):
    del f["g/zz"]
    f["g"].create_group("bb")


replay(del_add, g_is(["aa", "mm", "bb"]))


def t_is(names):
    def check(f):
        assert native(f["t"]) == names, native(f["t"])
        assert native(f["t"], h5py.h5.INDEX_CRT_ORDER) == names
    return check


def t_del_add(f):
    del f["t/y"]
    f["t"].create_group("w")


replay(lambda f: f["t"].create_group("w"), t_is(["z", "y", "x", "w"]))
replay(t_del_add, t_is(["z", "x", "w"]))


def root_check(f):
    assert native(f) == ["zz", "aa", "g", "t", "k"], native(f)
    ref = f["zz/d"].ref
    assert h5py.h5r.get_name(ref, f.id) == b"/zz/d"


replay(lambda f: f.attrs.__setitem__("q", 1), root_check)


def k_is(names):
    def check(f):
        assert native(f["k"]) == names, native(f["k"])
    return check


K = ["zz", "aa", "mm", "hh", "bb", "cc"]
replay(lambda f: f["k"].attrs.__setitem__("q", 1), k_is(K))
replay(lambda f: f["k"].create_dataset("dd", data=np.arange(2)), k_is(K + ["dd"]))

print(f"{h5py.version.hdf5_version}: generated {NAME}")
