#!/usr/bin/env python3
"""JOB 2 mapper: AFINN lexicon (Distributed Cache file) scores every tweet and is compared with the dataset label.
key  dataset|group|date  -> n,lex_pos,lex_neg,lex_neu,lab_pos,lab_neg,lab_neu,decided,agree,score_sum
key  dataset|CONF|label|pred -> 1   (confusion matrix)"""
from common import records, tokens, load_lexicon, lexicon_score, label_of
lex = load_lexicon()
for ds, date, hour, group, label, text in records():
    s = lexicon_score(tokens(text, keep_stop=True), lex)
    pred = label_of(s)
    dec = int(label != "neu" and pred != "neu")
    v = [1, pred == "pos", pred == "neg", pred == "neu", label == "pos", label == "neg", label == "neu",
         dec, int(dec and pred == label), s]
    print("%s|%s|%s\t%s" % (ds, group, date, ",".join(str(int(x)) for x in v)))
    print("%s|CONF|%s|%s\t1" % (ds, label, pred))
