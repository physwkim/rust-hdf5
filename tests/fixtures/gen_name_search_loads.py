#!/usr/bin/env python3
"""Generate the fixtures of `tests/name_search_loads.rs`: object headers that
loading with the file open for writing changes (a null split in two, merged
back by the load), and which of them libhdf5 loads, and so writes back at
close, when a read-write session names the references of one dataset
(H5Rget_name): the search loads each object it reaches before the target,
not the target (H5Gname.c:1115 at eeba6ab8).

  name_search_loads_v1.h5 : version-1 headers (libver earliest).
  name_search_loads_v2.h5 : version-2 headers (libver latest), each patched
                            chunk resealed.
    "a", "c", "z"     int32[4], chunk 0's last null split.
    "g/b"             likewise, in group "g".
    "k/kd"            likewise, in group "k", which has an attribute "zq_bad"
                      of version 9, so a write session's reopen keeps it by
                      its bytes.
    "r_a", "r_b", "r_z", "r_gone"
                      object references to "a", "g/b", "z", and to a dataset
                      unlinked once referenced, which no path reaches.
  name_search_loads_v{1,2}_libhdf5.h5 : each file after h5py named the
                                        references of "r_gone", which loads
                                        every patched header.

Asserts, per references dataset, which patched headers libhdf5 rewrote, and
prints them with the blocks of every patched header, for the test's tables.

Regenerate with:  python3 gen_name_search_loads.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil
import struct

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])


def break_attribute(b, addr, name):
    """Give the attribute message named `name`, in any chunk of the header
    at `addr`, version 9."""
    cs, v2 = chunks(b, addr)
    env = 4 if v2 else 8
    for c in cs:
        for at, t, size in messages(b, c, v2):
            if t == 0x0C and name in bytes(b[at + env:at + env + size]):
                b[at + env] = 9
                if v2:
                    end = c[0] + c[1] - 4
                    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[c[0]:end])))
                return
    raise AssertionError((addr, name))


PATCHED = ["a", "g/b", "k/kd", "c", "z"]
REFS = {"r_a": ["a"], "r_b": ["g/b"], "r_z": ["z"], "r_gone": ["gone"]}


def small(g, name):
    g.create_dataset(name, data=np.arange(4, dtype="<i4"))


for libver, stem in [("earliest", "name_search_loads_v1"),
                     ("latest", "name_search_loads_v2")]:
    out = f"{stem}.h5"
    with h5py.File(out, "w", libver=libver) as f:
        small(f, "a")
        small(f.create_group("g"), "b")
        small(f.create_group("k"), "kd")
        f["k"].attrs["zq_bad"] = np.int32(1)
        small(f, "c")
        small(f, "z")
        small(f, "gone")
        for name, targets in REFS.items():
            f.create_dataset(name, data=[f[t].ref for t in targets], dtype=h5py.ref_dtype)
        del f["gone"]
    with h5py.File(out, "r") as f:
        addrs = {n: h5py.h5o.get_info(f[n].id).addr for n in PATCHED + ["k"]}
    b = bytearray(open(out, "rb").read())
    break_attribute(b, addrs["k"], b"zq_bad\0")
    for n in PATCHED:
        patch(b, addrs[n], "chunk0")
    open(out, "wb").write(b)

    print(stem)
    for name in REFS:
        after = f"{stem}_{name}.h5"
        shutil.copy(out, after)
        with h5py.File(after, "r+") as f:
            names = []
            for r in f[name][()]:
                found = h5py.h5r.get_name(r, f.id)
                names.append(found.decode() if found else "")
        a = open(after, "rb").read()
        if name == "r_gone":
            os.replace(after, f"{stem}_libhdf5.h5")
        else:
            os.remove(after)
        rewritten = [n for n in PATCHED
                     if any(b[s:s + l] != a[s:s + l] for s, l, *_ in chunks(b, addrs[n])[0])]
        print(f"    {name} {names}: {rewritten}")
        if name == "r_gone":
            assert rewritten == PATCHED, (stem, rewritten)
    for n in PATCHED:
        print(f"    (\"{n}\", &{[(c[0], c[1]) for c in chunks(b, addrs[n])[0]]}),")
