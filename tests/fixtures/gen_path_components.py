#!/usr/bin/env python3
"""Generate the fixture of `tests/path_components.rs`: object paths with
`.`, doubled, leading and trailing `/` components, looked up from the root
group and from a group, and libhdf5's answer to each.

  path_components.h5 : libver latest. Root attribute "r" ("root"), group
      "/g" (attribute "a"), dataset
      "/g/s" (int32 0..2), committed datatype "/g/t", soft link "/g/in" ->
      "s", group "/x", hard link "/alias" -> "/g", soft links "/soft" ->
      "/g/s" and "/dots" -> "/./g//s/" (stored "/./g/s").
  path_components.txt : one line per lookup: the group it starts from, the
      path, then what H5Dopen2, H5Gopen2 and H5Topen2 answer (the
      H5Iget_name of what opened, or ERR) and the link type H5Lget_info2
      answers (or ERR), on the libhdf5 that ran this, in "r" and "r+" alike.
  path_components_ops.txt : on a copy opened "r+", each create or delete
      in OPS, in order, and whether it succeeds (a "hard", "soft" or
      "external" op names a link, walked from "/x", to "/g/s", or to "/d" in
      "other.h5"); then the link type H5Lget_info2 answers for each of
      AFTER, and the names "/x" lists.

Regenerate with:  python3 gen_path_components.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py
import numpy as np

NAME = "path_components.h5"
PLAN = "path_components.txt"
OPS_PLAN = "path_components_ops.txt"

PATHS = [
    "g", "g/s", "g//s", "./g/./s", "/g/s", "//g//s", "g/s/", "g/./s/",
    "./g", "g/", "./g/t", "g/./t", "alias/s", "/alias/", "alias/", "g/.",
    "g/s/.", ".", "/", "./", "soft", "soft/", "soft/.", "./soft", "dots",
    "dots/", "g/./", "g/..", "/x", "x/.", "s", "../g", "g/in", "alias/in",
    "alias/in/", "g/in/.",
]
OPS = [
    ("group", "g//new1"), ("group", "./g/./new2/"), ("group", "g/."),
    ("group", "/"), ("group", "x/../y"), ("dataset", "./x//d"),
    ("dataset", "x/d/."), ("delete", "g/./new1/"), ("delete", "g/s/."),
    ("delete", "alias/."), ("delete", "./"), ("delete", "alias//in/"),
    ("hard", "."), ("soft", "."), ("external", "."), ("soft", "./s2"),
    ("hard", "nope/h"), ("soft", "/top"), ("external", "x/../e"),
]
AFTER = ["g/new1", "g/new2", "x/d", "g/in", "g/s", "g", "x", "y", "top"]


def make():
    with h5py.File(NAME, "w", libver="latest") as f:
        f.attrs["r"] = "root"
        g = f.create_group("g")
        g.attrs["a"] = np.int32(7)
        g.create_dataset("s", data=np.arange(3, dtype="<i4"))
        g["t"] = np.dtype("<i2")
        g["in"] = h5py.SoftLink("s")
        f.create_group("x")
        f["alias"] = g
        f["soft"] = h5py.SoftLink("/g/s")
        f["dots"] = h5py.SoftLink("/./g//s/")


def answer(fn):
    try:
        return fn()
    except (AttributeError, NameError, TypeError):
        raise
    except Exception:
        return "ERR"


def lookups(mode):
    out = []
    with h5py.File(NAME, mode) as f:
        for start in ("/", "/x"):
            loc = h5py.h5g.open(f.id, start.encode())
            for p in PATHS:
                b = p.encode()
                name = lambda obj: h5py.h5i.get_name(obj).decode()
                d = answer(lambda: name(h5py.h5d.open(loc, b)))
                g = answer(lambda: name(h5py.h5g.open(loc, b)))
                t = answer(lambda: name(h5py.h5t.open(loc, b)))
                kinds = {h5py.h5l.TYPE_HARD: "hard", h5py.h5l.TYPE_SOFT: "soft"}
                link = answer(lambda: kinds[loc.links.get_info(b).type])
                out.append(f"{start} {p} {d} {g} {t} {link}")
    return out


def ops():
    import shutil
    import tempfile
    out = []
    kinds = {h5py.h5l.TYPE_HARD: "hard", h5py.h5l.TYPE_SOFT: "soft"}
    with tempfile.TemporaryDirectory() as tmp:
        copy = shutil.copy(NAME, tmp)
        with h5py.File(copy, "r+") as f:
            x = h5py.h5g.open(f.id, b"x")
            for op, p in OPS:
                b = p.encode()
                run = {
                    "group": lambda: h5py.h5g.create(f.id, b),
                    "dataset": lambda: h5py.h5d.create(
                        f.id, b, h5py.h5t.STD_I32LE, h5py.h5s.create_simple((1,))),
                    "delete": lambda: f.id.unlink(b),
                    "hard": lambda: x.links.create_hard(b, f.id, b"/g/s"),
                    "soft": lambda: x.links.create_soft(b, b"/g/s"),
                    "external": lambda: x.links.create_external(b, b"other.h5", b"/d"),
                }[op]
                out.append(f"{op} {p} {'ERR' if answer(run) == 'ERR' else 'ok'}")
            for p in AFTER:
                link = answer(lambda: kinds[f.id.links.get_info(p.encode()).type])
                out.append(f"link {p} {link}")
            out.append(f"names x {','.join(f['x'].keys())}")
    return out


def main():
    make()
    plan = lookups("r")
    assert lookups("r+") == plan
    open(PLAN, "w").write("\n".join(plan) + "\n")
    open(OPS_PLAN, "w").write("\n".join(ops()) + "\n")


if __name__ == "__main__":
    main()
