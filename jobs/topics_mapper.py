#!/usr/bin/env python3
"""JOB 3 mapper: tag each tweet with topics and emit  dataset|topic|date <TAB> pos,neg,neu,total
Airline dataset: the airline itself is a topic. Extra/custom topics: env TOPICS="obama,iphone,customer service"."""
import os, re
from common import records, DEFAULT_TOPICS
custom = [t.strip().lower() for t in os.environ.get("TOPICS", "").split(",") if t.strip()]
rx = {}
def topics_for(ds):
    if ds not in rx:
        rx[ds] = [(t, re.compile(r"\b" + re.escape(t))) for t in (custom or DEFAULT_TOPICS.get(ds, []))]
    return rx[ds]
for ds, date, hour, group, label, text in records():
    low = text.lower()
    hits = [t for t, r in topics_for(ds) if r.search(low)]
    if ds == "airline": hits.append("airline:" + group)
    vec = "%d,%d,%d,1" % (label == "pos", label == "neg", label == "neu")
    for t in hits:
        print("%s|%s|%s\t%s" % (ds, t.replace(" ", "_"), date, vec))
