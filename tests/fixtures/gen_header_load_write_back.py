#!/usr/bin/env python3
"""Generate the fixtures of `tests/header_load_write_back.rs`: object headers
that loading with the file open for writing changes (a null split in two,
merged back by the load), and which of them each kind of read-write session
makes libhdf5 load, and so write back at close.

  header_load_write_back_v1.h5 : version-1 headers (libver earliest).
  header_load_write_back_v2.h5 : version-2 headers (libver latest), each
                                 patched chunk resealed.
    "a", "src", "plain"  int32[4], chunk 0's last null split.
    "g/b"                as "a", in group "g".
    "t"                  committed int64, its attribute message made a null,
                         split.
    "d_t"                int64[4] of type "t".
    "d_a"                int32[4] with attributes "w", int32, and "x" of
                         type "t", in that order: creating an attribute
                         decodes both, writing "w" in place only "w".
    "v"                  virtual int32[4] mapping all of "src".
    "/", "g"             attributes "r" and "y" of type "t".
  header_load_write_back_v{1,2}_libhdf5.h5 : each after h5py visited every
                                             object read-write, which loads
                                             and so rewrites every patched
                                             header.

Asserts, per session below, which patched headers libhdf5 rewrote.

Regenerate with:  python3 gen_header_load_write_back.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])

PATCHED = ["a", "src", "plain", "g/b", "t"]
OBJECTS = PATCHED + ["d_t", "d_a", "v"]
SESSIONS = {
    "keys": (lambda f: (list(f), list(f["g"])), []),
    "visit": (lambda f: f.visititems(lambda n, o: None), PATCHED),
    "classify_g": (lambda f: [isinstance(f["g"][k], h5py.Dataset) for k in f["g"]],
                   ["g/b"]),
    "classify_root": (lambda f: [f.get(k, getclass=True) for k in f],
                      ["a", "src", "plain", "t"]),
    "open_d_t": (lambda f: f["d_t"], ["t"]),
    "open_d_a": (lambda f: f["d_a"], []),
    "attr_d_a": (lambda f: f["d_a"].attrs["x"], ["t"]),
    "attr_w_d_a": (lambda f: f["d_a"].attrs["w"], []),
    "attrs_d_a": (lambda f: list(f["d_a"].attrs), ["t"]),
    "attr_root": (lambda f: f.attrs["r"], ["t"]),
    "attrs_root": (lambda f: list(f.attrs), ["t"]),
    "attr_g": (lambda f: f["g"].attrs["y"], ["t"]),
    "create_z_d_a": (lambda f: f["d_a"].attrs.create("z", 3, dtype="<i4"), ["t"]),
    "create_z_root": (lambda f: f.attrs.create("z", 3, dtype="<i4"), ["t"]),
    "create_z_g": (lambda f: f["g"].attrs.create("z", 3, dtype="<i4"), ["t"]),
    "write_w_d_a": (lambda f: h5py.h5a.open(f["d_a"].id, b"w").write(np.array(9, dtype="<i4")),
                    []),
    "open_v": (lambda f: f["v"], []),
    "read_v": (lambda f: f["v"][()], ["src"]),
}

for libver, stem in [("earliest", "header_load_write_back_v1"),
                     ("latest", "header_load_write_back_v2")]:
    out = f"{stem}.h5"
    with h5py.File(out, "w", libver=libver) as f:
        for n in ["a", "src", "plain"]:
            f.create_dataset(n, data=np.arange(4, dtype="<i4"))
        f.create_group("g").create_dataset("b", data=np.arange(4, dtype="<i4"))
        f["t"] = np.dtype("<i8")
        f.create_dataset("d_t", data=np.arange(4, dtype="<i8"), dtype=f["t"])
        f.create_dataset("d_a", data=np.arange(4, dtype="<i4"))
        f["d_a"].attrs["w"] = np.int32(1)
        f["d_a"].attrs.create("x", 5, dtype=f["t"])
        layout = h5py.VirtualLayout(shape=(4,), dtype="<i4")
        layout[:] = h5py.VirtualSource(".", "src", shape=(4,))
        f.create_virtual_dataset("v", layout)
        f["t"].attrs["x"] = np.arange(4, dtype="<f8")
        f.attrs.create("r", 6, dtype=f["t"])
        f["g"].attrs.create("y", 7, dtype=f["t"])
    with h5py.File(out, "r") as f:
        addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in OBJECTS}
    b = bytearray(open(out, "rb").read())
    for n in PATCHED:
        if n == "t":
            patch(b, addrs[n], "any", of_type=0x0C)
        else:
            patch(b, addrs[n], "chunk0")
    open(out, "wb").write(b)

    for name, (session, expected) in SESSIONS.items():
        after = f"{stem}_{name}.h5"
        shutil.copy(out, after)
        with h5py.File(after, "r+") as f:
            session(f)
        a = open(after, "rb").read()
        if name == "visit":
            os.replace(after, f"{stem}_libhdf5.h5")
        else:
            os.remove(after)
        rewritten = [n for n in PATCHED
                     if any(b[s:s + l] != a[s:s + l] for s, l, *_ in chunks(b, addrs[n])[0])]
        assert rewritten == expected, (stem, name, rewritten)
    print(stem)
    for n in OBJECTS:
        print(f"    (\"{n}\", &{[(c[0], c[1]) for c in chunks(b, addrs[n])[0]]}),")
