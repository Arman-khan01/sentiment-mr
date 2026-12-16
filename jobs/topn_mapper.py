#!/usr/bin/env python3
"""JOB 4 mapper (input = JOB 1 output): re-key by dataset|group|label so one reducer sees all its words."""
import sys
import common  # noqa: UTF-8 stdio setup (Windows)
for line in sys.stdin:
    k, _, c = line.rstrip("\n").partition("\t")
    ds, group, label, word = k.split("|", 3)
    print("%s|%s|%s\t%s,%s" % (ds, group, label, word, c))
