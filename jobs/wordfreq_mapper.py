#!/usr/bin/env python3
"""JOB 1 mapper: emit  dataset|group|label|word <TAB> 1"""
from common import records, tokens
for ds, date, hour, group, label, text in records():
    for w in tokens(text):
        print("%s|%s|%s|%s\t1" % (ds, group, label, w))
