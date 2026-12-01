#!/usr/bin/env python3
"""Hash of the machine code reachable from the timed region, addresses normalized away.

Equal hashes: same instructions on the same constants, so a timing difference is code layout.
Reachable from mj_step, mju_copy and mju_threadpool via calls, the PLT, taken addresses and
function pointers in referenced data. x86-64 ELF only.

  engine_hash.py [SHA...]
  engine_hash.py --explain A B
"""

import bisect
import concurrent.futures as cf
import hashlib
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LIBS  # noqa: E402
ROOTS = ("mj_step", "mju_copy", "mju_threadpool")

HEADER = re.compile(r"^([0-9a-f]+) <([^>]+)>:$")
INSN = re.compile(r"^\s*([0-9a-f]+):\t(.*)$")
BRANCH = re.compile(r"^(?:bnd |notrack )?(call|jmp|j[a-z]+|loop[a-z]*|xbegin)\s+([0-9a-f]+)\b")
RIPREF = re.compile(r"#\s*([0-9a-f]+)\b.*$")
ADDR = re.compile(r"\b(0x)?[0-9a-f]{4,}\b")
SYMREF = re.compile(r"<[^>]*>")
# Alignment padding (nops, zero bytes decoded as "add %al,(%rax)", int3) moves with layout.
PAD = re.compile(r"^(nop|xchg\s+%ax,%ax|data16|cs nop|int3|add\s+%al,\(%rax\)|\(bad\))")
SUFFIX = re.compile(r"\.\d+$")


def lib_of(sha: str) -> Path:
  d = LIBS / sha / "lib"
  return d / (d / "libmujoco.so").readlink()


def run(*cmd):
  return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def clean(name: str) -> str:
  """foo.lto_priv.0 -> foo.lto_priv, foo@@Base -> foo: numbering can follow layout."""
  name = name.split("@")[0]
  while SUFFIX.search(name):
    name = SUFFIX.sub("", name)
  return name


class Lib:
  def __init__(self, path: Path):
    self.blob = path.read_bytes()
    self.sections = []
    for line in run("readelf", "-SW", str(path)).splitlines():
      m = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)", line)
      if m and int(m.group(3), 16):
        self.sections.append((int(m.group(3), 16), int(m.group(5), 16), int(m.group(4), 16),
                              m.group(1), m.group(2)))
    self.funcs, self.data = {}, {}
    for line in run("nm", "-S", "--defined-only", str(path)).splitlines():
      p = line.split()
      if len(p) != 4:
        continue
      addr, size, typ, name = int(p[0], 16), int(p[1], 16), p[2], p[3]
      if typ in "tTwWi":
        if addr not in self.funcs or len(name) < len(self.funcs[addr][0]):
          self.funcs[addr] = (name, size)
      elif typ in "dDrRbBvV" and size:
        self.data[addr] = (name, size)
    self.fstarts = sorted(self.funcs)
    self.dstarts = sorted(self.data)
    self.by_name = {}
    for a, (n, _) in self.funcs.items():
      self.by_name.setdefault(clean(n), a)
    # Relocations: slot address -> ("addr", target address) or ("sym", name).
    self.reloc = {}
    for line in run("readelf", "-rW", str(path)).splitlines():
      p = line.split()
      if len(p) >= 4 and p[2].startswith("R_X86_64_"):
        try:
          off = int(p[0], 16)
        except ValueError:
          continue
        typ = p[2]
        if typ == "R_X86_64_RELATIVE":
          self.reloc[off] = ("addr", int(p[3], 16))
        elif typ in ("R_X86_64_JUMP_SLOT", "R_X86_64_GLOB_DAT", "R_X86_64_64") and len(p) >= 5:
          self.reloc[off] = ("sym", clean(p[4]))
    self.code = {}
    cur = None
    for line in run("objdump", "-d", "--no-show-raw-insn", str(path)).splitlines():
      m = HEADER.match(line)
      if m:
        cur = int(m.group(1), 16)
        self.code[cur] = []
        continue
      m = INSN.match(line)
      if m and cur is not None:
        self.code[cur].append((int(m.group(1), 16), m.group(2).strip()))
    self.plt_range = [(v, v + s) for v, s, _, n, _ in self.sections if n.startswith(".plt")]
    # PLT stub -> symbol, via the GOT slot each stub jumps through. Map every address of the
    # stub's 16-byte entry, since calls target the entry start.
    self.plt = {}
    for insns in self.code.values():
      for a, ins in insns:
        if self.in_plt(a) and "jmp" in ins and "*" in ins and "(%rip)" in ins:
          r = RIPREF.search(ins)
          if r and int(r.group(1), 16) in self.reloc:
            kind, tgt = self.reloc[int(r.group(1), 16)]
            if kind == "sym":
              self.plt[a & ~0xF] = tgt

  def section_of(self, addr):
    for v, s, off, name, typ in self.sections:
      if v <= addr < v + s:
        return v, s, off, name, typ
    return None

  def read(self, addr, n):
    sec = self.section_of(addr)
    if not sec or sec[4] == "NOBITS":
      return b""
    v, s, off, _, _ = sec
    n = min(n, v + s - addr)
    return self.blob[off + addr - v: off + addr - v + n]

  def func_at(self, addr):
    i = bisect.bisect_right(self.fstarts, addr) - 1
    if i >= 0:
      a = self.fstarts[i]
      if addr < a + max(self.funcs[a][1], 1):
        return a
    return None

  def data_at(self, addr):
    i = bisect.bisect_right(self.dstarts, addr) - 1
    if i >= 0:
      a = self.dstarts[i]
      if addr < a + self.data[a][1]:
        return a
    return None

  def in_plt(self, addr):
    return any(lo <= addr < hi for lo, hi in self.plt_range)

  def name_of(self, addr):
    f = self.func_at(addr)
    if f is not None:
      return clean(self.funcs[f][0]) + ("" if addr == f else "+inner")
    d = self.data_at(addr)
    if d is not None:
      return f"{clean(self.data[d][0])}+{addr - d}"
    return "?"


def analyze(sha: str):
  L = Lib(lib_of(sha))
  todo = []
  for r in ROOTS:
    if r not in L.by_name:
      raise SystemExit(f"{sha}: root {r} not found")
    todo.append(L.by_name[r])
  seen_f, seen_d, externals = set(), set(), set()
  fun_text, data_text = {}, {}

  def reach_addr(a):
    f = L.func_at(a)
    if f is not None and f not in seen_f:
      todo.append(f)
    elif f is None and L.data_at(a) is not None:
      visit_data(L.data_at(a))

  def reach_symbol(name):
    if name in L.by_name:
      reach_addr(L.by_name[name])
    else:
      d = next((a for a, (n, _) in L.data.items() if clean(n) == name), None)
      if d is not None:
        visit_data(d)
      else:
        externals.add(name)

  def visit_data(d):
    if d in seen_d:
      return
    seen_d.add(d)
    name, size = L.data[d]
    raw = bytearray(L.read(d, size))
    parts = []
    for off in range(0, size, 8):
      slot = d + off
      if slot in L.reloc:
        kind, tgt = L.reloc[slot]
        if kind == "addr":
          parts.append(f"@{off}->{L.name_of(tgt)}")
          reach_addr(tgt)
        else:
          parts.append(f"@{off}->{tgt}")
          reach_symbol(tgt)
        raw[off:off + 8] = b"\0" * len(raw[off:off + 8])
    data_text[clean(name)] = raw.hex() + " " + " ".join(parts)

  while todo:
    f = todo.pop()
    if f in seen_f:
      continue
    seen_f.add(f)
    lines = []
    for a, ins in L.code.get(f, []):
      if PAD.match(ins):
        continue
      ref = ""
      m = BRANCH.match(ins)
      if m:
        tgt = int(m.group(2), 16)
        if L.in_plt(tgt):
          name = L.plt.get(tgt & ~0xF, "?plt")
          ref = name
          reach_symbol(name)
        else:
          g = L.func_at(tgt)
          if g == f:
            ref = "local"
          elif g is not None:
            ref = L.name_of(tgt)
            reach_addr(tgt)
          else:
            ref = "?"
      else:
        r = RIPREF.search(ins)
        if r:
          tgt = int(r.group(1), 16)
          sec = L.section_of(tgt)
          sname = sec[3] if sec else ""
          if tgt in L.reloc:  # a GOT slot
            kind, t = L.reloc[tgt]
            if kind == "sym":
              ref = "got:" + t
              reach_symbol(t)
            else:
              ref = "got:" + L.name_of(t)
              reach_addr(t)
          elif L.func_at(tgt) is not None:
            ref = L.name_of(tgt)
            reach_addr(tgt)
          elif L.data_at(tgt) is not None:
            d = L.data_at(tgt)
            ref = f"{clean(L.data[d][0])}+{tgt - d}"
            visit_data(d)
          elif sname.startswith(".rodata") and not ins.startswith("lea"):
            # Anonymous constant-pool entry: hash its value.
            n = 32 if "ymm" in ins else 16 if "xmm" in ins and re.search(r"p[sd]\b|dq[au]|ps |pd ", ins) else 8
            ref = "const:" + L.read(tgt, n).hex()
          else:
            ref = sname or "?"
        ins = RIPREF.sub("", ins)
      text = ADDR.sub("A", SYMREF.sub("", ins)).strip()
      lines.append(text + (" ;" + ref if ref else ""))
    fun_text[clean(L.funcs[f][0])] = "\n".join(lines)
  return fun_text, data_text, externals


def digest(fun_text, data_text, externals):
  h = hashlib.sha256()
  for k in sorted(fun_text):
    h.update(f"\n@F {k}\n{fun_text[k]}".encode())
  for k in sorted(data_text):
    h.update(f"\n@D {k}\n{data_text[k]}".encode())
  h.update(("\n@X " + " ".join(sorted(externals))).encode())
  return h.hexdigest()


def engine_hash(sha: str) -> str:
  cache = LIBS / sha / "engine.sha256"
  if cache.exists():
    return cache.read_text().strip()
  out = digest(*analyze(sha))
  cache.write_text(out + "\n")
  return out


def main():
  args = sys.argv[1:]
  if args and args[0] == "--explain":
    a, b = args[1], args[2]
    fa, da, xa = analyze(a)
    fb, db, xb = analyze(b)
    print(f"{a}: {len(fa)} functions, {len(da)} data objects, {len(xa)} externals  {digest(fa, da, xa)[:12]}")
    print(f"{b}: {len(fb)} functions, {len(db)} data objects, {len(xb)} externals  {digest(fb, db, xb)[:12]}")
    print("functions only in A:", sorted(set(fa) - set(fb))[:20])
    print("functions only in B:", sorted(set(fb) - set(fa))[:20])
    print("functions differing:", sorted(k for k in fa if k in fb and fa[k] != fb[k])[:30])
    print("data differing:", sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))[:30])
    print("externals differing:", sorted(xa ^ xb)[:20])
    return
  shas = args or sorted(p.name for p in LIBS.iterdir() if (p / "testspeed").exists())
  with cf.ProcessPoolExecutor(16) as ex:
    for sha, hsh in zip(shas, ex.map(engine_hash, shas)):
      if len(shas) <= 10:
        print(sha, hsh[:12])
  print(f"{len(shas)} builds hashed", file=sys.stderr)


if __name__ == "__main__":
  main()
