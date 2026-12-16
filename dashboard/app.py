"""Step 3: Streamlit analytics dashboard over the MapReduce outputs in ../results."""
import os, shutil, subprocess, sys
import pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from wordcloud import WordCloud

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
HADOOP_OK = bool(os.environ.get("HADOOP_HOME")) and bool(shutil.which("hadoop"))   # False on hosted deployments
st.set_page_config(page_title="Social Media Sentiment Analyzer", layout="wide")

@st.cache_data
def load(mtime):
    def read(name, cols):
        p = os.path.join(R, name)
        return pd.read_csv(p, sep="\t", header=None, names=cols) if os.path.exists(p) else None
    s = read("sentiment.tsv", ["key", "v"]); t = read("topics.tsv", ["key", "v"]); w = read("topwords.tsv", ["key", "word", "count"])
    conf = trend = topics = None
    if s is not None:
        is_conf = s.key.str.contains(r"\|CONF\|")
        c = s[is_conf].copy(); c[["ds", "_", "label", "pred"]] = c.key.str.split("|", expand=True); c["n"] = c.v.astype(float)
        conf = c[["ds", "label", "pred", "n"]]
        d = s[~is_conf].copy(); d[["ds", "group", "date"]] = d.key.str.split("|", expand=True)
        d[["n", "lex_pos", "lex_neg", "lex_neu", "pos", "neg", "neu", "decided", "agree", "score"]] = d.v.str.split(",", expand=True).astype(float)
        d["date"] = pd.to_datetime(d["date"]); trend = d.drop(columns=["key", "v"])
    if t is not None:
        t[["ds", "topic", "date"]] = t.key.str.split("|", expand=True)
        t[["pos", "neg", "neu", "total"]] = t.v.str.split(",", expand=True).astype(float)
        t["date"] = pd.to_datetime(t["date"]); topics = t.drop(columns=["key", "v"])
    if w is not None:
        w[["ds", "group", "label"]] = w.key.str.split("|", expand=True); w = w.drop(columns=["key"])
    return trend, conf, topics, w

mt = tuple(os.path.getmtime(os.path.join(R, f)) if os.path.exists(os.path.join(R, f)) else 0
           for f in ("sentiment.tsv", "topics.tsv", "topwords.tsv"))
trend, conf, topics, words = load(mt)
st.title("Social Media Word Frequency & Sentiment Trend Analyzer")
st.caption("Powered by Hadoop MapReduce (Streaming, Python) — HDFS → 4 jobs → this dashboard")
if trend is None:
    st.error("No results yet. Run ./run_local.sh or ./run_hadoop.sh first."); st.stop()

ds_names = {"airline": "US Airline tweets (2015)", "s140": "Sentiment140 (2009, 1.6M)"}
ds = {v: k for k, v in ds_names.items()}[st.sidebar.radio("Dataset", list(ds_names.values()))]
T = trend[trend.ds == ds]
groups = sorted(T.group.unique()); grp = st.sidebar.selectbox("Group / airline", ["ALL"] + groups)
dmin, dmax = T.date.min().date(), T.date.max().date()
rng = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
smooth = st.sidebar.slider("Smoothing (days)", 1, 14, 1 if ds == "airline" else 7)
if len(rng) == 2: T = T[(T.date >= pd.Timestamp(rng[0])) & (T.date <= pd.Timestamp(rng[1]))]
if grp != "ALL": T = T[T.group == grp]
daily = T.groupby("date")[["n", "pos", "neg", "neu", "lex_pos", "lex_neg", "decided", "agree", "score"]].sum()

k = st.columns(4)
k[0].metric("Tweets analysed", f"{int(daily.n.sum()):,}")
k[1].metric("Positive (labels)", f"{daily.pos.sum() / max(daily.n.sum(), 1):.1%}")
k[2].metric("Negative (labels)", f"{daily.neg.sum() / max(daily.n.sum(), 1):.1%}")
k[3].metric("Lexicon agreement", f"{daily.agree.sum() / max(daily.decided.sum(), 1):.1%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Sentiment trend", "Topics", "Words", "Lexicon vs labels", "Run jobs"])
with tab1:
    share = pd.DataFrame({"Positive %": daily.pos / daily.n * 100, "Negative %": daily.neg / daily.n * 100})
    st.line_chart(share.rolling(smooth, min_periods=1).mean())
    st.caption("Share of tweets per day (Job 2). Daily tweet volume:"); st.bar_chart(daily.n)
    if ds == "airline":
        by = trend[trend.ds == ds].groupby("group")[["pos", "neg", "neu"]].sum()
        st.subheader("Sentiment by airline"); st.bar_chart(by.div(by.sum(axis=1), axis=0) * 100)
with tab2:
    tp = topics[topics.ds == ds] if topics is not None else None
    if tp is None or tp.empty: st.info("No topic output.")
    else:
        sel = st.multiselect("Topics", sorted(tp.topic.unique()), default=sorted(tp.topic.unique())[:4])
        tt = tp[tp.topic.isin(sel)].groupby(["date", "topic"])[["pos", "neg", "total"]].sum().reset_index()
        tt["net"] = (tt.pos - tt.neg) / tt.total
        if not tt.empty: st.line_chart(tt.pivot(index="date", columns="topic", values="net").rolling(smooth, min_periods=1).mean())
        st.caption("Net sentiment = (positive − negative) / tweets, per topic per day (Job 3).")
        sm = tp.groupby("topic")[["pos", "neg", "total"]].sum(); sm["net"] = (sm.pos - sm.neg) / sm.total
        st.dataframe(sm.sort_values("total", ascending=False))
with tab3:
    if words is None: st.info("No word output.")
    else:
        W = words[words.ds == ds]; c1, c2 = st.columns(2)
        g = c1.selectbox("Group", sorted(W.group.unique()), key="wg"); lab = c2.radio("Sentiment label", sorted(W[W.group == g].label.unique(), key=["neg", "pos", "neu"].index), horizontal=True)
        top = W[(W.group == g) & (W.label == lab)].sort_values("count", ascending=False)
        if top.empty: st.info("No words for this selection.")
        else:
            a, b = st.columns(2); a.bar_chart(top.head(20).set_index("word")["count"])
            fig, ax = plt.subplots(figsize=(6, 4)); ax.axis("off")
            ax.imshow(WordCloud(width=700, height=450, background_color="white").generate_from_frequencies(dict(zip(top.word, top["count"]))))
            b.pyplot(fig)
with tab4:
    C = conf[conf.ds == ds].pivot_table(index="label", columns="pred", values="n", aggfunc="sum").fillna(0)
    st.write("Confusion matrix: rows = dataset label, columns = lexicon prediction (Job 2)"); st.dataframe(C.style.background_gradient(cmap="Blues"))
    acc = (daily.agree / daily.decided).rename("agreement").rolling(smooth, min_periods=1).mean()
    st.line_chart(acc); st.caption("Agreement is measured only where both label and lexicon are positive/negative.")
with tab5:
    st.write("Trigger the MapReduce jobs from the UI.")
    if not HADOOP_OK:
        st.info("Hadoop is not available on this server, so the jobs cannot run here. "
                "This page shows results from a real Hadoop MapReduce run (HDFS + 4 Streaming jobs) made locally. "
                "To run the jobs yourself, clone the repo and follow the README.")
    else:
        mode = st.selectbox("Engine", ["hadoop (HDFS + MapReduce)", "local (pipe simulation, no HDFS)"])
        topics_in = st.text_input("Custom topics for Job 3 (comma separated)", "")
        which = st.radio("Run", ["topics", "all"], horizontal=True)
        if st.button("Run"):
            cmd = [sys.executable, "run_hadoop.py", which] if mode.startswith("hadoop") else ["bash", "run_local.sh", which]
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            if topics_in.strip(): env["TOPICS"] = topics_in.strip()
            with st.spinner("Running... (the full 1.6M run can take several minutes)"):
                # stderr is merged into stdout so Hadoop's log and our own lines stay in the order they happened
                p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", env=env)
            log = p.stdout or ""
            if p.returncode == 0: st.success("Finished OK - results/ refreshed. Reload the other tabs to see the new numbers.")
            else: st.error("Run failed (exit code %d). Key lines are below; the full log is in the expander." % p.returncode)
            keys = ("> ", "completed successfully", "failed", "ERROR", "Exception", "done ->", "command failed", "missing", "Output directory", "not found")
            st.code("\n".join(l[:240] for l in log.splitlines() if any(k in l for k in keys))[-3000:] or "(no output)")
            with st.expander("Full log (last 8000 characters)"): st.code(log[-8000:])
            st.cache_data.clear()
