#!/usr/bin/env python3
"""Sums comma-separated numeric vectors per key. Associative -> also used as the COMBINER."""
import sys
import common  # noqa: UTF-8 stdio setup (Windows)
fmt = lambda x: str(int(x)) if float(x).is_integer() else "%.4f" % x
cur, acc = None, None
def flush():
    if cur is not None: print(cur + "\t" + ",".join(fmt(x) for x in acc))
for line in sys.stdin:
    k, _, v = line.rstrip("\n").partition("\t")
    vals = [float(x) for x in v.split(",")]
    if k != cur:
        flush(); cur, acc = k, vals
    else:
        acc = [a + b for a, b in zip(acc, vals)]
flush()
