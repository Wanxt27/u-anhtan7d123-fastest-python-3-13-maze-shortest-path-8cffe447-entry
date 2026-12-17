import os
import sys

# Shortest S->E path in each grid maze, one answer line per maze.
#
# The search is a level-synchronous BFS that adapts its frontier
# representation to the shape of the maze.  It starts cell by cell:
# a padded "seen" bytearray (walls, newlines and visited cells all
# marked) makes each neighbour test a single byte lookup with no
# bounds checks.  Corridor mazes keep a tiny frontier and finish
# this way, visiting each reachable cell once in Python.
#
# When the frontier grows wide, per-cell work stops paying: the
# search converts to a bitset BFS where one Python big int holds
# one bit per input byte (the newline bytes are wall bits, so the
# row stride is width+1 and horizontal shifts cannot wrap a row).
# Each level is then a handful of C-speed shifts/ands over the
# whole grid at once, which wins by a wide margin on open grids.
# If the bitset frontier later collapses back to a few cells (the
# search entered a corridor), it converts back to the cell form
# instead of paying full-width int ops for thousands of levels.
# Hysteresis between the two thresholds prevents thrashing.

# byte -> 0 for open cells, 1 for walls/newlines/anything else
_SEEN = bytes(0 if c in b".SE" else 1 for c in range(256))
# '0'/'1' byte -> 0/1 seen value
_BIN2SEEN = bytes(1 if c == 49 else 0 for c in range(256))
# 0/1 seen value -> '0'/'1' byte
_SEEN2BIN = bytes(49 if c == 1 else 48 for c in range(256))


def _solve(m):
    """Shortest path length in one maze chunk (bytes, rows joined
    by single newlines, rectangular), or -1 when unreachable."""
    n = len(m)
    w = m.find(b"\n")
    if w > 0 and n >= 20000:
        # A wide maze transposed has a smaller row stride, which
        # makes every bitset shift allocate a smaller int; the
        # slice-based transpose is C-speed and pays for itself.
        rows = (n + 1) // (w + 1)
        if w > rows:
            m = b"\n".join(m[i::w + 1] for i in range(w))
            n = len(m)
            w = m.find(b"\n")
    s = m.find(b"S")
    e = m.find(b"E")
    if s < 0 or e < 0:
        return -1
    stride = w + 1 if w >= 0 else n + 1
    # Switch to the bitset when a level holds more cells than this;
    # switch back when a bitset level holds at most `down` cells.
    up = n // 3200
    if up < 24:
        up = 24
    down = n // 30000
    if down < 6:
        down = 6
    off = stride + 1
    seen = bytearray(b"\x01" * off)
    seen += m.translate(_SEEN)
    seen += b"\x01" * off
    seen[s + off] = 1
    frontier = [s + off]
    target = e + off
    d = 0
    switches = 0
    while True:
        # ---- cell phase ----
        while frontier:
            if len(frontier) > up and switches < 10:
                break
            d += 1
            nxt = []
            ap = nxt.append
            sn = seen
            for p in frontier:
                q = p - 1
                if not sn[q]:
                    if q == target:
                        return d
                    sn[q] = 1
                    ap(q)
                q = p + 1
                if not sn[q]:
                    if q == target:
                        return d
                    sn[q] = 1
                    ap(q)
                q = p - stride
                if not sn[q]:
                    if q == target:
                        return d
                    sn[q] = 1
                    ap(q)
                q = p + stride
                if not sn[q]:
                    if q == target:
                        return d
                    sn[q] = 1
                    ap(q)
            frontier = nxt
        if not frontier:
            return -1
        # ---- convert to bitset ----
        # seen marks walls, newlines and visited cells, so the
        # still-available open cells are its complement in n bits.
        switches += 1
        visited = int(seen[off:off + n].translate(_SEEN2BIN), 2)
        avail = ((1 << n) - 1) ^ visited
        ba = bytearray(b"0" * n)
        for p in frontier:
            ba[p - off] = 49
        f = int(ba, 2)
        tgt = 1 << (n - 1 - e)
        st = stride
        while f:
            # Run up to 128 levels before re-checking whether the
            # frontier has collapsed enough to convert back.
            for _ in range(128):
                d += 1
                f = ((f << 1) | (f >> 1) | (f << st) | (f >> st)) & avail
                if f & tgt:
                    return d
                avail ^= f
                if not f:
                    break
            if switches < 10 and f and f.bit_count() <= down:
                break
        if not f:
            return -1
        # ---- convert back to cells ----
        switches += 1
        core = format(((1 << n) - 1) ^ avail, "b").zfill(n)
        seen = bytearray(b"\x01" * off)
        seen += core.encode().translate(_BIN2SEEN)
        seen += b"\x01" * off
        frontier = []
        while f:
            lsb = f & -f
            frontier.append(n - lsb.bit_length() + off)
            f ^= lsb


def _rectangular(m):
    """Return the maze chunk with ragged rows padded by walls, so
    every row has the same width.  Well-formed input is returned
    unchanged after a cheap slice check."""
    w = m.find(b"\n")
    if w < 0:
        return m
    stride = w + 1
    rows = m.count(b"\n") + 1
    if len(m) == rows * stride - 1 and m[w::stride] == b"\n" * (rows - 1):
        return m
    parts = m.split(b"\n")
    width = max(len(r) for r in parts)
    return b"\n".join(r.ljust(width, b"#") for r in parts)


def run(data):
    if b"\r" in data:
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    data = data.strip(b"\n")
    if not data:
        return b""
    out = []
    for chunk in data.split(b"\n\n"):
        chunk = chunk.strip(b"\n")
        if not chunk:
            continue
        out.append(str(_solve(_rectangular(chunk))))
    if not out:
        return b""
    return ("\n".join(out) + "\n").encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    name = None
    try:
        for f in os.listdir(in_dir):
            if f.endswith(".in"):
                name = f
                break
    except OSError:
        name = None
    if name is None:
        sys.stdout.buffer.write(run(sys.stdin.buffer.read()))
        return
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    result = run(data)
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as fh:
            fh.write(result)
    except FileNotFoundError:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as fh:
            fh.write(result)


main()
