#!/usr/bin/env python3
"""Generate the fixtures of `tests/path_spellings.rs`: how libhdf5 walks a
path spelled with ".", "//" or a trailing "/", a name absolute from a
subgroup, and a soft link whose value is empty.

  path_spellings_{earliest,latest}.h5 : dataset "x" [7, 8] at the root,
      group "g" holding dataset "d" [0, 1, 2] and group "sub" holding
      dataset "e" [0, 1]. The earliest file (symbol-table groups) also has
      "g/empty", a soft link whose value is "": libhdf5 refuses to make one
      (H5L__create_soft), so it is made with a placeholder value whose
      first byte is then zeroed in the local heap, which has no checksum.
  path_spellings.txt : one line per case, "<libver> <op> <path> [<arg>]
      -> <answer>". An open answers the name libhdf5 gives the object
      (H5Iget_name) and its values or member links; a create or delete
      runs on a fresh copy and answers "ok" with every link of the file
      after it, or "ERR". A "gref" line answers what an object reference
      made from group "g" by that path (H5Rcreate) leads to, or "ERR".

Every create goes through the plain libhdf5 call with default property
lists, so no intermediate group is made. Regenerate with:
python3 gen_path_spellings.py  (from this dir). Requires h5py.
"""
import shutil
import tempfile

import h5py
import numpy as np

PLAN = "path_spellings.txt"
OPENS = [
    "./g/./d", "g//d", "g/d/", "/g/./sub/", "g/sub//e", "./g", "g/.", ".",
    "/", "//", "/.", "./", "g/sub/./e/",
]
SUB_OPENS = ["/g/sub", "/g/d", "./sub", "sub/", "sub//e", "/", "/x", ".", "./d"]
REFS = ["d", "./sub", "/x", ".", "sub//e/", "/", "../x", "nope"]
EMPTY_OPENS = ["g/empty", "g/empty/d", "g/empty/sub/e", "g/empty/.", "g/empty/empty/sub"]
OPS = [
    ("cg", "./a"), ("cg", "b/"), ("cg", "g//c"), ("cg", "g/./c/"), ("cg", "g/."),
    ("cg", "."), ("gcg", "/g/abs"), ("gcg", "./rel"), ("gcg", "rel/"), ("gcg", "/top"),
    ("ds", "./y/"), ("ds", "g//y"), ("gds", "/g/y"), ("gds", "/y"), ("gds", "./y"),
    ("soft", "./s", "/g"), ("soft", "g//s/", "/x"), ("gsoft", "/g/s", "/g/d"),
    ("gsoft", "/s", "d"),
    ("hard", "./h/", "/g/d"), ("hard", "g//h", "./x"), ("ghard", "/g/h", "/x"),
    ("ghard", "/h", "/g/d"), ("ghard", "/h", "d"), ("ghard", "h", "./sub/e"),
    ("deld", "/x"), ("deld", "x/"), ("deld", "./x"), ("deld", "//x"),
    ("deld", "g//d"), ("deld", "./g/d/"),
    ("delg", "/g"), ("delg", "/g/"), ("delg", "./g"), ("delg", "g/./sub"),
    ("delg", "/"), ("delg", "."),
    ("dell", "/x"), ("dell", "//g//sub//"), ("dell", "g/."), ("dell", "/"),
]


def make(path, libver):
    with h5py.File(path, "w", libver=libver) as f:
        f["x"] = np.array([7, 8])
        g = f.create_group("g")
        g["d"] = np.arange(3)
        g.create_group("sub")["e"] = np.arange(2)
        if libver == "earliest":
            g["empty"] = h5py.SoftLink("EMPTYLINKVALUE")
    if libver == "earliest":
        b = bytearray(open(path, "rb").read())
        at = b.index(b"EMPTYLINKVALUE")
        assert b.count(b"EMPTYLINKVALUE") == 1
        b[at] = 0
        open(path, "wb").write(b)


def show(obj):
    if isinstance(obj, h5py.Dataset):
        return f"{obj.name} {obj[...].tolist()}"
    return f"{obj.name} {sorted(obj)}"


def links(f):
    """Every link of the file, "<path>:<h|s>", walked from the root without
    following soft links."""
    out, seen = [], set()

    def visit(gid, prefix):
        addr = h5py.h5o.get_info(gid).addr
        if addr in seen:
            return
        seen.add(addr)
        names = []
        gid.links.iterate(lambda n: names.append(n.decode()))
        for name in sorted(names):
            path = f"{prefix}/{name}"
            info = gid.links.get_info(name.encode())
            if info.type == h5py.h5l.TYPE_SOFT:
                out.append(f"{path}:s")
                continue
            out.append(f"{path}:h")
            child = h5py.h5o.open(gid, name.encode())
            if isinstance(child, h5py.h5g.GroupID):
                visit(child, path)

    visit(f.id, "")
    return ",".join(out)


def run(f, op, path, arg):
    root = f.id
    loc = f["g"].id if op.startswith("g") else root
    kind = {"gcg": "cg", "gds": "ds", "gsoft": "soft", "ghard": "hard"}.get(op, op)
    name = path.encode()
    if kind == "cg":
        h5py.h5g.create(loc, name)
    elif kind == "ds":
        space = h5py.h5s.create_simple((2,))
        h5py.h5d.create(loc, name, h5py.h5t.STD_I64LE, space)
    elif kind == "soft":
        loc.links.create_soft(name, arg.encode())
    elif kind == "hard":
        loc.links.create_hard(name, loc, arg.encode())
    else:
        root.unlink(name)


def answer(fn):
    try:
        fn()
        return "ok"
    except (AttributeError, NameError, TypeError):
        raise
    except Exception:
        return "ERR"


def main():
    lines = []
    with tempfile.TemporaryDirectory() as tmp:
        for libver in ("earliest", "latest"):
            base = f"path_spellings_{libver}.h5"
            make(base, libver)
            with h5py.File(base, "r") as f:
                opens = [("open", p) for p in OPENS] + [("gopen", p) for p in SUB_OPENS]
                if libver == "earliest":
                    opens += [("open", p) for p in EMPTY_OPENS]
                for op, p in opens:
                    loc = f["g"] if op == "gopen" else f
                    try:
                        got = show(loc[p])
                    except KeyError:
                        got = "ERR"
                    lines.append(f"{libver} {op} {p} -> {got}")
                for p in REFS:
                    try:
                        ref = h5py.h5r.create(f["g"].id, p.encode(), h5py.h5r.OBJECT)
                        got = show(f[ref])
                    except (KeyError, ValueError, RuntimeError):
                        got = "ERR"
                    lines.append(f"{libver} gref {p} -> {got}")
            for op, path, *arg in OPS:
                copy = shutil.copy(base, f"{tmp}/{base}")
                with h5py.File(copy, "r+") as f:
                    got = answer(lambda: run(f, op, path, arg[0] if arg else None))
                if got == "ok":
                    with h5py.File(copy, "r") as f:
                        got = f"ok {links(f)}"
                lines.append(" ".join([libver, op, path, *arg, "->", got]))
    open(PLAN, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
