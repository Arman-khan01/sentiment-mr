"""Shared helpers for all Hadoop Streaming jobs (shipped to every task with -files)."""
import os, re, sys

# Windows-safe stdio: UTF-8 in/out and plain "\n" line endings (default there is cp1252 + "\r\n").
for _s, _kw in ((sys.stdin, dict(encoding="utf-8", errors="replace")),
                (sys.stdout, dict(encoding="utf-8", newline="\n")),
                (sys.stderr, dict(encoding="utf-8"))):
    try: _s.reconfigure(**_kw)
    except Exception: pass

STOP = set("""a about above after again all am an and any are as at be because been before being below between
both but by can did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its just me more most my no nor not now of off on once only or other our out
over own same she should so some such than that the their them then there these they this those through to
too under until up us very was we were what when where which while who whom why will with you your yours
rt amp via im dont cant ive u ur gt lt get got go going one like""".split())
NEGATORS = {"not", "no", "never", "don't", "dont", "can't", "cant", "won't", "isn't", "didn't", "wasn't", "cannot"}
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
TOKEN = re.compile(r"[a-z][a-z']+")

DEFAULT_TOPICS = {
    "s140": ["obama", "iphone", "google", "twitter", "facebook", "starbucks", "lakers", "amazon", "exam", "monday"],
    "airline": ["delay", "bag", "customer service", "refund", "cancelled", "seat"],
}

def counter(group, name, n=1):
    """Hadoop Streaming counter (shows up in the job's counters page)."""
    sys.stderr.write("reporter:counter:%s,%s,%d\n" % (group, name, n))

def tokens(text, keep_stop=False):
    t = MENTION.sub(" ", URL.sub(" ", text.lower())).replace("&amp;", " ")
    toks = [w.strip("'") for w in TOKEN.findall(t)]
    return toks if keep_stop else [w for w in toks if w not in STOP and len(w) > 2]

def records(stream=sys.stdin):
    """Yield (dataset, date, hour, group, label, text) from the unified TSV."""
    for line in stream:
        p = line.rstrip("\n").split("\t")
        if len(p) != 6:
            counter("quality", "malformed_records"); continue
        yield p

def load_lexicon(path="afinn.txt"):
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "afinn.txt")
    lex = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            w, _, s = l.rstrip("\n").rpartition("\t")
            lex[w] = int(s)
    return lex

def lexicon_score(toks, lex):
    score, flip = 0, False
    for w in toks:
        s = lex.get(w, 0)
        if s: score += -s if flip else s
        flip = w in NEGATORS
    return score

def label_of(score):
    return "pos" if score > 0 else "neg" if score < 0 else "neu"
