"""Step 1 (Python): unify both datasets into one 6-column TSV:
dataset, date, hour, group, label, text   -> data/tweets.tsv  (this file goes into HDFS)"""
import argparse, csv, os, sys
from datetime import datetime

ap = argparse.ArgumentParser()
ap.add_argument("--airline", help="Tweets.csv (US Airline Sentiment)")
ap.add_argument("--s140", help="training.1600000.processed.noemoticon.csv")
ap.add_argument("--out", default="data/tweets.tsv")
ap.add_argument("--limit", type=int, default=0, help="approx. rows per dataset (0 = all); Sentiment140 is sampled evenly because the file is sorted by label")
a = ap.parse_args()
clean = lambda t: " ".join(t.replace("\t", " ").split())
n = {"airline": 0, "s140": 0}

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8", newline="\n") as out:
    if a.airline:
        with open(a.airline, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ts = r["tweet_created"]                       # 2015-02-24 11:35:52 -0800
                lab = {"positive": "pos", "negative": "neg", "neutral": "neu"}[r["airline_sentiment"]]
                out.write("\t".join(["airline", ts[:10], ts[11:13], r["airline"].replace(" ", "_"), lab, clean(r["text"])]) + "\n")
                n["airline"] += 1
                if a.limit and n["airline"] >= a.limit: break
    if a.s140:
        with open(a.s140, encoding="latin-1", newline="") as f:
            for i, r in enumerate(csv.reader(f)):
                if a.limit and i % max(1, 1600000 // a.limit): continue
                p = r[2].split()                              # Mon Apr 06 22:19:45 PDT 2009
                d = datetime.strptime("%s %s %s" % (p[1], p[2], p[5]), "%b %d %Y").strftime("%Y-%m-%d")
                lab = "neg" if r[0] == "0" else "pos"
                out.write("\t".join(["s140", d, p[3][:2], "general", lab, clean(r[5])]) + "\n")
                n["s140"] += 1
                if a.limit and n["s140"] >= a.limit: break
print("wrote", a.out, n, file=sys.stderr)
