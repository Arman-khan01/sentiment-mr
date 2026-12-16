#!/usr/bin/env python3
"""JOB 4 reducer: keep the N most frequent words per key with a bounded min-heap (O(N) memory)."""
import heapq, os, sys
import common  # noqa: UTF-8 stdio setup (Windows)
N = int(os.environ.get("TOPN", "100"))
cur, heap = None, []
def flush():
    for c, w in sorted(heap, reverse=True): print("%s\t%s\t%d" % (cur, w, c))
for line in sys.stdin:
    k, _, v = line.rstrip("\n").partition("\t")
    w, _, c = v.rpartition(",")
    if k != cur:
        if cur is not None: flush()
        cur, heap = k, []
    item = (int(float(c)), w)
    if len(heap) < N: heapq.heappush(heap, item)
    elif item > heap[0]: heapq.heapreplace(heap, item)
if cur is not None: flush()
