"""
Social Media Word Frequency & Sentiment Trend Analyzer — Streamlit Analytics Dashboard
Reads Hadoop MapReduce (Streaming, Python) outputs from ../results/ and imports live
tokenization/lexicon logic from ../jobs/common.py for interactive pipeline simulation.
"""
from __future__ import annotations

import datetime as dt
import html
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from wordcloud import WordCloud

# ---------------------------------------------------------------------------
# Paths & Environment Detection
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
JOBS_DIR = ROOT / "jobs"
DATA_DIR = ROOT / "data"

if str(JOBS_DIR) not in sys.path:
    sys.path.insert(0, str(JOBS_DIR))

try:
    import common as mr_common
except Exception:
    mr_common = None

HADOOP_HOME = os.environ.get("HADOOP_HOME", "")
HADOOP_BIN = shutil.which("hadoop")
HADOOP_OK = bool(HADOOP_HOME) and bool(HADOOP_BIN)
BASH_OK = bool(shutil.which("bash"))
TSV_EXISTS = (DATA_DIR / "tweets.tsv").exists()

# ---------------------------------------------------------------------------
# Page Config & Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SentimentMR · Hadoop MapReduce Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "pos": "#10B981",      # Emerald
    "neg": "#F43F5E",      # Rose
    "neu": "#94A3B8",      # Slate
    "accent": "#38BDF8",   # Sky Cyan
    "amber": "#F59E0B",    # Amber
    "violet": "#A78BFA",   # Violet
    "bg": "#0B1120",
    "card": "#111827",
    "border": "#1F2937",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
}

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.55)",
    font=dict(family="Inter, system-ui, -apple-system, sans-serif", color="#E2E8F0", size=12),
    margin=dict(l=20, r=20, t=56, b=40),
    hoverlabel=dict(bgcolor="#0F172A", bordercolor="#334155", font_size=12),
    legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, title_text=""),
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 4.5rem; padding-bottom: 4rem; padding-left: 3rem; padding-right: 3rem; max-width: 1320px; }
    [data-testid="stMainBlockContainer"] h2, [data-testid="stMainBlockContainer"] h3 { margin-top: 1.6rem; margin-bottom: 0.5rem; }
    [data-testid="stMainBlockContainer"] hr { margin: 2.5rem 0 1rem 0; }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, rgba(15,23,42,0.95) 0%, rgba(30,41,59,0.88) 60%, rgba(14,116,144,0.28) 100%);
        border: 1px solid rgba(56,189,248,0.28);
        border-radius: 16px;
        padding: 1.9rem 2rem;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.94rem;
        color: #CBD5E1;
        margin: 0 0 1.15rem 0;
    }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.7rem; }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 600;
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.28);
        color: #E2E8F0;
    }
    .pill-ok { border-color: rgba(16,185,129,0.55); color: #6EE7B7; background: rgba(16,185,129,0.12); }
    .pill-demo { border-color: rgba(56,189,248,0.55); color: #7DD3FC; background: rgba(56,189,248,0.12); }

    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(180deg, rgba(17,24,39,0.95) 0%, rgba(15,23,42,0.95) 100%);
        border: 1px solid rgba(51,65,85,0.75);
        border-top: 3px solid var(--accent, #38BDF8);
        border-radius: 12px;
        padding: 1.2rem 1.25rem;
        height: 100%;
        min-height: 9.5rem;
    }
    .kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94A3B8; font-weight: 600; }
    .kpi-value { font-size: 1.62rem; font-weight: 700; color: #F8FAFC; margin: 0.2rem 0 0.15rem 0; line-height: 1.15; }
    .kpi-delta { font-size: 0.78rem; color: #CBD5E1; }

    /* Section & Info Cards */
    .callout-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 1.2rem 1.4rem;
        margin: 1.25rem 0;
        line-height: 1.6;
        color: #CBD5E1;
        font-size: 0.9rem;
    }
    .pipeline-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        gap: 0.75rem;
        margin: 0.75rem 0 1.25rem 0;
    }
    .pipe-step {
        background: rgba(17,24,39,0.92);
        border: 1px solid rgba(71,85,105,0.65);
        border-radius: 12px;
        padding: 0.9rem;
    }
    .pipe-num {
        display: inline-block;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #38BDF8;
        background: rgba(56,189,248,0.14);
        border-radius: 6px;
        padding: 0.14rem 0.45rem;
        margin-bottom: 0.4rem;
    }
    .pipe-title { font-weight: 700; color: #F8FAFC; font-size: 0.94rem; margin-bottom: 0.25rem; }
    .pipe-desc { font-size: 0.8rem; color: #94A3B8; line-height: 1.4; }

    /* Token Pills for Sandbox */
    .tok-wrap { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.65rem 0 1rem 0; }
    .tok-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.28rem 0.62rem;
        border-radius: 8px;
        font-size: 0.84rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        border: 1px solid rgba(148,163,184,0.3);
        background: rgba(30,41,59,0.75);
        color: #E2E8F0;
    }
    .tok-pos { background: rgba(16,185,129,0.16); border-color: rgba(16,185,129,0.55); color: #6EE7B7; }
    .tok-neg { background: rgba(244,63,94,0.16); border-color: rgba(244,63,94,0.55); color: #FDA4AF; }
    .tok-flip { background: rgba(245,158,11,0.18); border-color: rgba(245,158,11,0.65); color: #FCD34D; }
    .tok-stop { opacity: 0.55; border-style: dashed; }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] { gap: 14px; flex-wrap: wrap; border-bottom: 1px solid #1F2937; padding-bottom: 6px; margin-bottom: 1.25rem; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.48rem 0.9rem;
        font-weight: 600;
        font-size: 0.88rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MIN_DAY_TWEETS = 10  # a daily percentage from fewer tweets than this is noise, not a trend


def show_chart(fig):
    """Draw every Plotly figure the same way. Titles live in the page headings, not inside the plot."""
    fig.update_layout(title_text="")
    fig.update_xaxes(automargin=True, title_standoff=14)
    fig.update_yaxes(automargin=True, title_standoff=14)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Data Loading & Analytics Helpers
# ---------------------------------------------------------------------------
def _result_mtimes() -> tuple[float, ...]:
    files = ("sentiment.tsv", "topics.tsv", "topwords.tsv", "wordfreq.tsv")
    return tuple(
        (RESULTS_DIR / f).stat().st_mtime if (RESULTS_DIR / f).exists() else 0.0
        for f in files
    )


@st.cache_data(show_spinner=False)
def load_core_results(mtimes: tuple[float, ...]):
    def read_tsv(name: str, cols: list[str]) -> pd.DataFrame | None:
        p = RESULTS_DIR / name
        if not p.exists() or p.stat().st_size == 0:
            return None
        return pd.read_csv(p, sep="\t", header=None, names=cols, keep_default_na=False)

    s = read_tsv("sentiment.tsv", ["key", "v"])
    t = read_tsv("topics.tsv", ["key", "v"])
    w = read_tsv("topwords.tsv", ["key", "word", "count"])

    conf = trend = topics = topwords = None

    if s is not None and not s.empty:
        is_conf = s["key"].str.contains(r"\|CONF\|", regex=True)
        c = s[is_conf].copy()
        if not c.empty:
            c[["ds", "_", "label", "pred"]] = c["key"].str.split("|", expand=True)
            c["n"] = c["v"].astype(float)
            conf = c[["ds", "label", "pred", "n"]].reset_index(drop=True)

        d = s[~is_conf].copy()
        if not d.empty:
            d[["ds", "group", "date"]] = d["key"].str.split("|", expand=True)
            num_cols = [
                "n", "lex_pos", "lex_neg", "lex_neu",
                "pos", "neg", "neu", "decided", "agree", "score",
            ]
            d[num_cols] = d["v"].str.split(",", expand=True).astype(float)
            d["date"] = pd.to_datetime(d["date"])
            trend = d.drop(columns=["key", "v"]).sort_values("date").reset_index(drop=True)

    if t is not None and not t.empty:
        t[["ds", "topic", "date"]] = t["key"].str.split("|", expand=True)
        t[["pos", "neg", "neu", "total"]] = t["v"].str.split(",", expand=True).astype(float)
        t["date"] = pd.to_datetime(t["date"])
        topics = t.drop(columns=["key", "v"]).sort_values("date").reset_index(drop=True)

    if w is not None and not w.empty:
        w[["ds", "group", "label"]] = w["key"].str.split("|", expand=True)
        w["count"] = pd.to_numeric(w["count"], errors="coerce").fillna(0).astype(int)
        topwords = w.drop(columns=["key"]).reset_index(drop=True)

    return trend, conf, topics, topwords


@st.cache_data(show_spinner=False)
def load_wordfreq(mtime: float) -> pd.DataFrame | None:
    p = RESULTS_DIR / "wordfreq.tsv"
    if not p.exists() or p.stat().st_size == 0:
        return None
    wf = pd.read_csv(p, sep="\t", header=None, names=["key", "count"], keep_default_na=False)
    parts = wf["key"].str.split("|", n=3, expand=True)
    wf["ds"] = parts[0]
    wf["group"] = parts[1]
    wf["label"] = parts[2]
    wf["word"] = parts[3]
    wf["count"] = pd.to_numeric(wf["count"], errors="coerce").fillna(0).astype(int)
    return wf[["ds", "group", "label", "word", "count"]]


@st.cache_data(show_spinner=False)
def load_afinn_lexicon() -> dict[str, int]:
    afinn_path = JOBS_DIR / "afinn.txt"
    if mr_common is not None and afinn_path.exists():
        return mr_common.load_lexicon(str(afinn_path))
    lex: dict[str, int] = {}
    if afinn_path.exists():
        with open(afinn_path, encoding="utf-8") as f:
            for line in f:
                w, _, s = line.rstrip("\n").rpartition("\t")
                if w:
                    lex[w] = int(s)
    return lex


def compute_classification_metrics(conf_ds: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute per-class Precision/Recall/F1 and summary accuracy/coverage from Job 2 CONF rows."""
    all_labels = [l for l in ["neg", "neu", "pos"] if l in set(conf_ds["label"])]
    all_preds = ["neg", "neu", "pos"]
    mat = (
        conf_ds.pivot_table(index="label", columns="pred", values="n", aggfunc="sum")
        .reindex(index=all_labels, columns=all_preds, fill_value=0.0)
        .fillna(0.0)
    )
    total = float(mat.values.sum())
    correct_all = sum(float(mat.loc[l, l]) for l in all_labels if l in mat.columns)
    overall_acc = correct_all / total if total else 0.0

    # Decided-only (true label != neu AND pred != neu)
    dec_labels = [l for l in ["neg", "pos"] if l in mat.index]
    dec_sub = mat.loc[dec_labels, ["neg", "pos"]] if dec_labels else pd.DataFrame()
    decided_n = float(dec_sub.values.sum()) if not dec_sub.empty else 0.0
    decided_correct = sum(float(dec_sub.loc[l, l]) for l in dec_labels)
    decided_acc = decided_correct / decided_n if decided_n else 0.0

    non_neu_pred = float(mat[["neg", "pos"]].values.sum())
    coverage = non_neu_pred / total if total else 0.0

    rows = []
    for cls in all_labels:
        tp = float(mat.loc[cls, cls]) if cls in mat.columns else 0.0
        support = float(mat.loc[cls].sum())
        pred_total = float(mat[cls].sum()) if cls in mat.columns else 0.0
        prec = tp / pred_total if pred_total else 0.0
        rec = tp / support if support else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        rows.append(
            {
                "Class": cls.upper(),
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "Support": int(support),
            }
        )
    report_df = pd.DataFrame(rows)
    polar_f1 = report_df[report_df["Class"].isin(["POS", "NEG"])]["F1-Score"].mean() if not report_df.empty else 0.0
    summary = {
        "total": total,
        "overall_acc": overall_acc,
        "decided_acc": decided_acc,
        "decided_n": decided_n,
        "coverage": coverage,
        "macro_f1_polar": float(polar_f1) if not np.isnan(polar_f1) else 0.0,
    }
    return report_df, summary


def compute_polarizing_words(df_words: pd.DataFrame, top_k: int = 12) -> pd.DataFrame:
    """Compare positive vs negative word rates using smoothed log2 odds lift."""
    sub = df_words[df_words["label"].isin(["pos", "neg"])]
    if sub.empty:
        return pd.DataFrame()
    piv = sub.pivot_table(index="word", columns="label", values="count", aggfunc="sum").fillna(0)
    if "pos" not in piv.columns or "neg" not in piv.columns:
        return pd.DataFrame()
    total_pos = piv["pos"].sum() + len(piv)
    total_neg = piv["neg"].sum() + len(piv)
    piv["p_pos"] = (piv["pos"] + 1.0) / total_pos
    piv["p_neg"] = (piv["neg"] + 1.0) / total_neg
    piv["log_lift"] = np.log2(piv["p_pos"] / piv["p_neg"])
    piv["total"] = piv["pos"] + piv["neg"]
    min_freq = max(5, int(piv["total"].quantile(0.25)))
    piv = piv[piv["total"] >= min_freq]
    top_pos = piv.sort_values("log_lift", ascending=False).head(top_k)
    top_neg = piv.sort_values("log_lift", ascending=True).head(top_k)
    out = (
        pd.concat([top_pos, top_neg])
        .reset_index()
        .drop_duplicates(subset=["word"])
        .sort_values("log_lift")
        .reset_index(drop=True)
    )
    out["Direction"] = np.where(out["log_lift"] >= 0, "Positive-Skewed", "Negative-Skewed")
    return out


def simulate_tweet_pipeline(text: str, ds: str, group: str, lex: dict[str, int]):
    """Run exact jobs/common.py logic step-by-step for live viva explanation."""
    if mr_common is not None:
        all_toks = mr_common.tokens(text, keep_stop=True)
        clean_toks = mr_common.tokens(text, keep_stop=False)
        negators = mr_common.NEGATORS
        stop_words = mr_common.STOP
        default_topics = mr_common.DEFAULT_TOPICS
    else:
        url_rx = re.compile(r"https?://\S+|www\.\S+")
        mention_rx = re.compile(r"@\w+")
        tok_rx = re.compile(r"[a-z][a-z']+")
        cleaned = mention_rx.sub(" ", url_rx.sub(" ", text.lower())).replace("&amp;", " ")
        all_toks = [w.strip("'") for w in tok_rx.findall(cleaned)]
        negators = {"not", "no", "never", "don't", "dont", "can't", "cant", "won't", "isn't", "didn't", "wasn't", "cannot"}
        stop_words = set()
        clean_toks = [w for w in all_toks if len(w) > 2]
        default_topics = {
            "airline": ["delay", "bag", "customer service", "refund", "cancelled", "seat"],
            "s140": ["obama", "iphone", "google", "twitter", "facebook", "starbucks", "lakers", "amazon", "exam", "monday"],
        }

    trace = []
    score = 0
    flip = False
    for w in all_toks:
        raw_s = lex.get(w, 0)
        eff_s = (-raw_s if flip else raw_s) if raw_s else 0
        was_flipped = bool(raw_s and flip)
        score += eff_s
        trace.append(
            {
                "token": w,
                "is_stop": w in stop_words,
                "is_negator": w in negators,
                "raw_afinn": raw_s,
                "flipped": was_flipped,
                "effective_score": eff_s,
                "running_score": score,
            }
        )
        flip = w in negators

    pred = "pos" if score > 0 else "neg" if score < 0 else "neu"

    low = text.lower()
    topic_hits = [t for t in default_topics.get(ds, []) if re.search(r"\b" + re.escape(t), low)]
    if ds == "airline":
        topic_hits.append(f"airline:{group}")

    return {
        "all_toks": all_toks,
        "clean_toks": clean_toks,
        "trace": trace,
        "score": score,
        "pred": pred,
        "topic_hits": topic_hits,
    }


def kpi_card(col, label: str, value: str, delta: str, accent: str = COLORS["accent"]):
    col.markdown(
        f"""
        <div class="kpi-card" style="--accent: {accent};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-delta">{html.escape(delta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_bytes(size: int) -> str:
    val = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024:
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024
    return f"{val:.1f} TB"


# ---------------------------------------------------------------------------
# Load Data & Check Availability
# ---------------------------------------------------------------------------
mtimes = _result_mtimes()
trend, conf, topics, topwords = load_core_results(mtimes)
wordfreq = load_wordfreq(mtimes[3])
afinn_lex = load_afinn_lexicon()

if trend is None:
    st.error("No MapReduce outputs found in `results/`. Run `python run_hadoop.py` or `./run_local.sh` first.")
    st.stop()

total_indexed_tweets = int(trend["n"].sum())
total_vocab_rows = len(wordfreq) if wordfreq is not None else 0
ds_counts = trend.groupby("ds")["n"].sum().astype(int).to_dict()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎛️ Control Panel")
    ds_label_map = {}
    if "airline" in ds_counts:
        ds_label_map[f"✈️ US Airline Tweets (2015 · {ds_counts['airline']:,})"] = "airline"
    if "s140" in ds_counts:
        ds_label_map[f"🌐 Sentiment140 (2009 · {ds_counts['s140']:,})"] = "s140"
    for extra_ds in sorted(ds_counts.keys()):
        if extra_ds not in ("airline", "s140"):
            ds_label_map[f"📁 {extra_ds} ({ds_counts[extra_ds]:,})"] = extra_ds

    selected_ds_label = st.radio("Dataset", list(ds_label_map.keys()))
    ds = ds_label_map[selected_ds_label]

    T_full = trend[trend["ds"] == ds].copy()
    groups = sorted(T_full["group"].unique())
    if len(groups) > 1:
        grp = st.selectbox(
            "Group / Airline Filter",
            ["ALL"] + groups,
            format_func=lambda x: "All Airlines" if x == "ALL" else x.replace("_", " "),
        )
    else:
        grp = "ALL"

    dmin, dmax = T_full["date"].min().date(), T_full["date"].max().date()
    rng = st.date_input("Date Range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    max_smooth = min(14, max(1, (dmax - dmin).days + 1))
    smooth = st.slider(
        "Moving Average Window (days)",
        min_value=1,
        max_value=max_smooth,
        value=min(max_smooth, 1 if ds == "airline" else 5),
        help="Smooths daily fluctuations across the selected date window.",
    )

    st.divider()
    with st.expander("Result files"):
        for fname in ("sentiment.tsv", "topics.tsv", "topwords.tsv", "wordfreq.tsv"):
            fp = RESULTS_DIR / fname
            if fp.exists():
                ts = dt.datetime.fromtimestamp(fp.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                st.caption(f"✅ `{fname}` · {format_bytes(fp.stat().st_size)} · {ts}")
            else:
                st.caption(f"⚠️ `{fname}` · missing")

    st.divider()
    st.caption("Built with Hadoop Streaming (Python), HDFS, AFINN Lexicon & Streamlit.")

# Apply active filters
T = T_full.copy()
if isinstance(rng, (tuple, list)) and len(rng) == 2 and rng[0] and rng[1]:
    T = T[(T["date"] >= pd.Timestamp(rng[0])) & (T["date"] <= pd.Timestamp(rng[1]))]
if grp != "ALL":
    T = T[T["group"] == grp]

if T.empty:
    st.warning("No tweets match the selected filter range. Adjust the date range or group in the sidebar.")
    st.stop()

daily = (
    T.groupby("date")[["n", "pos", "neg", "neu", "lex_pos", "lex_neg", "lex_neu", "decided", "agree", "score"]]
    .sum()
    .sort_index()
)

# ---------------------------------------------------------------------------
# Hero Header Banner
# ---------------------------------------------------------------------------
env_badge = (
    '<span class="pill pill-ok">● Hadoop Ready (Local / YARN)</span>'
    if HADOOP_OK
    else '<span class="pill pill-demo">● Pre-Computed HDFS Output (Demo Mode)</span>'
)
active_scope = "All Groups" if grp == "ALL" else grp.replace("_", " ")
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">Social Media Word Frequency &amp; Sentiment Trend Analyzer</div>
        <div class="hero-sub">
            End-to-end <b>Hadoop Streaming MapReduce</b> pipeline (4 jobs, Job 4 chained on Job 1 · Combiner · Distributed Cache AFINN · Bounded Min-Heap Top-N)
        </div>
        <div class="pill-row">
            {env_badge}
            <span class="pill">📊 {total_indexed_tweets:,} Total Tweets Indexed</span>
            <span class="pill">🔤 {total_vocab_rows:,} Job-1 Word Keys</span>
            <span class="pill">📚 {len(afinn_lex):,} AFINN Lexicon Terms</span>
            <span class="pill">🎯 Active Scope: {html.escape(ds.upper())} · {html.escape(active_scope)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Top KPI Row
# ---------------------------------------------------------------------------
n_sum = float(daily["n"].sum())
pos_sum = float(daily["pos"].sum())
neg_sum = float(daily["neg"].sum())
neu_sum = float(daily["neu"].sum())
dec_sum = float(daily["decided"].sum())
agr_sum = float(daily["agree"].sum())
score_sum = float(daily["score"].sum())

pos_pct = pos_sum / max(n_sum, 1.0)
neg_pct = neg_sum / max(n_sum, 1.0)
net_sent = (pos_sum - neg_sum) / max(n_sum, 1.0)
avg_afinn = score_sum / max(n_sum, 1.0)
dec_acc = agr_sum / max(dec_sum, 1.0)
lex_cov = float(daily["lex_pos"].sum() + daily["lex_neg"].sum()) / max(n_sum, 1.0)

kcols = st.columns(5)
kpi_card(
    kcols[0],
    "Tweets Analyzed",
    f"{int(n_sum):,}",
    f"{n_sum / max(T_full['n'].sum(), 1):.1%} of {ds} dataset · {len(daily)} days",
    COLORS["accent"],
)
kpi_card(
    kcols[1],
    "Positive (Ground Truth)",
    f"{pos_pct:.1%}",
    f"{int(pos_sum):,} positive tweets",
    COLORS["pos"],
)
kpi_card(
    kcols[2],
    "Negative (Ground Truth)",
    f"{neg_pct:.1%}",
    f"{int(neg_sum):,} negative · {int(neu_sum):,} neutral",
    COLORS["neg"],
)
lex_net = float(daily["lex_pos"].sum() - daily["lex_neg"].sum()) / max(n_sum, 1.0)
if ds == "s140" and abs(pos_pct - 0.5) < 0.005:
    net_note = f"0 by design (50/50 sample). AFINN net: {lex_net:+.2f}"
else:
    net_note = f"(positive - negative) / tweets. AFINN net: {lex_net:+.2f}"
kpi_card(
    kcols[3],
    "Net Sentiment (labels)",
    f"{net_sent:+.2f}",
    net_note,
    COLORS["pos"] if net_sent >= 0 else COLORS["neg"],
)
kpi_card(
    kcols[4],
    "AFINN Decided Accuracy",
    f"{dec_acc:.1%}",
    f"Lexicon coverage: {lex_cov:.1%} non-neutral",
    COLORS["amber"],
)

st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "Trends",
        "Topics",
        "Words",
        "Lexicon check",
        "Sandbox",
        "Architecture",
        "Run jobs",
    ]
)

# ===========================================================================
# TAB 1: SENTIMENT TRENDS & OVERVIEW
# ===========================================================================
with tab1:
    c_left, c_right = st.container(), st.container()

    with c_left:
        st.subheader("Daily Sentiment Share Over Time")
        thin = daily["n"] < MIN_DAY_TWEETS
        share_df = pd.DataFrame(
            {
                "Positive %": (daily["pos"] / daily["n"] * 100.0),
                "Negative %": (daily["neg"] / daily["n"] * 100.0),
                "Neutral %": (daily["neu"] / daily["n"] * 100.0),
            },
            index=daily.index,
        ).mask(thin).rolling(smooth, min_periods=1).mean().mask(thin)
        if thin.any():
            st.caption(f"{int(thin.sum())} day(s) with fewer than {MIN_DAY_TWEETS} tweets are left out of the percentage lines.")

        one_sided = int(((daily["n"] >= MIN_DAY_TWEETS) & ((daily["pos"] == 0) | (daily["neg"] == 0))).sum())
        if ds == "s140" and one_sided:
            st.caption(
                f"{one_sided} day(s) in this range contain only one label. This reflects how Sentiment140 was "
                "collected, so do not read it as a sudden change in public mood."
            )

        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=share_df.index,
                y=share_df["Positive %"],
                name="Positive %",
                mode="lines+markers",
                line=dict(color=COLORS["pos"], width=2.8),
                marker=dict(size=5),
                fill="tozeroy",
                fillcolor="rgba(16,185,129,0.10)",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=share_df.index,
                y=share_df["Negative %"],
                name="Negative %",
                mode="lines+markers",
                line=dict(color=COLORS["neg"], width=2.8),
                marker=dict(size=5),
                fill="tozeroy",
                fillcolor="rgba(244,63,94,0.10)",
            )
        )
        if neu_sum > 0:
            fig_trend.add_trace(
                go.Scatter(
                    x=share_df.index,
                    y=share_df["Neutral %"],
                    name="Neutral %",
                    mode="lines",
                    line=dict(color=COLORS["neu"], width=2, dash="dot"),
                )
            )
        fig_trend.update_layout(
            **PLOTLY_LAYOUT,
            height=430,
            hovermode="x unified",
            yaxis=dict(title="Share of Tweets (%)", range=[0, 102], gridcolor="rgba(148,163,184,0.12)"),
            xaxis=dict(title="", gridcolor="rgba(148,163,184,0.08)"),
            title=f"Smoothed Daily Sentiment Trajectory ({smooth}-day rolling mean)",
        )
        show_chart(fig_trend)

    with c_right:
        st.subheader("Volume & Mean AFINN Score")
        st.caption("The AFINN score adds up word points (-5 to +5) in a tweet. It is not on the same -1 to +1 scale as net sentiment.")
        avg_score_series = (daily["score"] / daily["n"]).mask(thin).rolling(smooth, min_periods=1).mean().mask(thin)
        fig_vol = make_subplots(specs=[[{"secondary_y": True}]])
        fig_vol.add_trace(
            go.Bar(
                x=daily.index,
                y=daily["n"],
                name="Tweet Volume",
                marker_color="rgba(56,189,248,0.45)",
                marker_line_color="#38BDF8",
                marker_line_width=1,
            ),
            secondary_y=False,
        )
        fig_vol.add_trace(
            go.Scatter(
                x=daily.index,
                y=avg_score_series,
                name="Avg AFINN Score",
                mode="lines+markers",
                line=dict(color=COLORS["amber"], width=2.5),
                marker=dict(size=5),
            ),
            secondary_y=True,
        )
        fig_vol.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.4)", secondary_y=True)
        fig_vol.update_layout(
            **PLOTLY_LAYOUT,
            height=430,
            hovermode="x unified",
            title="Daily Volume vs. Lexicon Polarity Intensity",
        )
        fig_vol.update_yaxes(title_text="Tweets / Day", gridcolor="rgba(148,163,184,0.12)", secondary_y=False)
        fig_vol.update_yaxes(title_text="Mean AFINN points per tweet", showgrid=False, secondary_y=True)
        show_chart(fig_vol)

    st.divider()

    if ds == "airline":
        st.subheader("✈️ Airline Sentiment Leaderboard (Full Dataset Comparison)")
        by_air = (
            T_full.groupby("group")[["n", "pos", "neg", "neu", "score", "agree", "decided"]]
            .sum()
            .reset_index()
        )
        by_air["Airline"] = by_air["group"].str.replace("_", " ", regex=False)
        by_air["Pos %"] = by_air["pos"] / by_air["n"] * 100
        by_air["Neg %"] = by_air["neg"] / by_air["n"] * 100
        by_air["Neu %"] = by_air["neu"] / by_air["n"] * 100
        by_air["Net Sentiment"] = (by_air["pos"] - by_air["neg"]) / by_air["n"]
        by_air["Avg AFINN"] = by_air["score"] / by_air["n"]
        by_air["AFINN Agreement"] = by_air["agree"] / by_air["decided"].replace(0, np.nan)
        by_air = by_air.sort_values("Net Sentiment", ascending=True)

        a1, a2 = st.container(), st.container()
        with a1:
            fig_air = go.Figure()
            for label_col, color, nice in [
                ("Neg %", COLORS["neg"], "Negative %"),
                ("Neu %", COLORS["neu"], "Neutral %"),
                ("Pos %", COLORS["pos"], "Positive %"),
            ]:
                fig_air.add_trace(
                    go.Bar(
                        y=by_air["Airline"],
                        x=by_air[label_col],
                        name=nice,
                        orientation="h",
                        marker_color=color,
                        text=by_air[label_col].map(lambda v: f"{v:.1f}%"),
                        textposition="inside",
                    )
                )
            fig_air.update_layout(
                **PLOTLY_LAYOUT,
                barmode="stack",
                height=420,
                xaxis=dict(title="Sentiment Composition (%)", range=[0, 100]),
                yaxis=dict(title=""),
                title="Sentiment Breakdown by Carrier (Sorted Best to Worst)",
            )
            show_chart(fig_air)

        with a2:
            board = by_air.sort_values("Net Sentiment", ascending=False)[
                ["Airline", "n", "Pos %", "Neg %", "Net Sentiment", "Avg AFINN", "AFINN Agreement"]
            ].rename(columns={"n": "Tweets"})
            st.dataframe(
                board.style.format(
                    {
                        "Tweets": "{:,.0f}",
                        "Pos %": "{:.1f}%",
                        "Neg %": "{:.1f}%",
                        "Net Sentiment": "{:+.2f}",
                        "Avg AFINN": "{:+.2f}",
                        "AFINN Agreement": "{:.1%}",
                    }
                ).background_gradient(subset=["Net Sentiment"], cmap="RdYlGn"),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "⬇️ Download Airline Summary CSV",
                data=board.to_csv(index=False).encode("utf-8"),
                file_name="airline_sentiment_summary.csv",
                mime="text/csv",
            )
    else:
        st.subheader("🌐 Ground Truth Labels vs. AFINN Lexicon Distribution")
        d1, d2 = st.columns(2, gap="large")
        with d1:
            fig_gt = px.pie(
                names=["Positive", "Negative"],
                values=[pos_sum, neg_sum],
                hole=0.58,
                color=["Positive", "Negative"],
                color_discrete_map={"Positive": COLORS["pos"], "Negative": COLORS["neg"]},
                title="Dataset Ground-Truth Split",
            )
            fig_gt.update_layout(**PLOTLY_LAYOUT, height=320)
            show_chart(fig_gt)
        with d2:
            fig_lx = px.pie(
                names=["Lexicon Positive", "Lexicon Negative", "Lexicon Neutral"],
                values=[daily["lex_pos"].sum(), daily["lex_neg"].sum(), daily["lex_neu"].sum()],
                hole=0.58,
                color=["Lexicon Positive", "Lexicon Negative", "Lexicon Neutral"],
                color_discrete_map={
                    "Lexicon Positive": COLORS["pos"],
                    "Lexicon Negative": COLORS["neg"],
                    "Lexicon Neutral": COLORS["neu"],
                },
                title="AFINN Lexicon Predicted Split (Job 2)",
            )
            fig_lx.update_layout(**PLOTLY_LAYOUT, height=320)
            show_chart(fig_lx)

        st.markdown(
            """
            <div class="callout-card">
                <b>📊 Data Science Insight (Viva Tip):</b> Sentiment140 is sampled evenly (50% positive / 50% negative),
                yet AFINN assigns ~32% of tweets to <b>Neutral</b> because informal Twitter slang, emoticons, and short posts
                often contain zero matching AFINN dictionary words. That is why Job 2 tracks both <i>overall</i> and <i>decided-only</i> accuracy.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================================================================
# TAB 2: TOPIC & EVENT INTELLIGENCE (JOB 3)
# ===========================================================================
with tab2:
    tp = topics[topics["ds"] == ds].copy() if topics is not None else pd.DataFrame()
    if tp.empty:
        st.info("No Job 3 topic output found for this dataset.")
    else:
        if isinstance(rng, (tuple, list)) and len(rng) == 2 and rng[0] and rng[1]:
            tp_f = tp[(tp["date"] >= pd.Timestamp(rng[0])) & (tp["date"] <= pd.Timestamp(rng[1]))].copy()
        else:
            tp_f = tp.copy()

        if ds == "airline":
            t_mode = st.radio(
                "Topic Category",
                ["All Topics", "Complaint / Issue Keywords Only", "Airline Entities Only"],
                horizontal=True,
            )
            if t_mode == "Complaint / Issue Keywords Only":
                tp_f = tp_f[~tp_f["topic"].str.startswith("airline:")]
            elif t_mode == "Airline Entities Only":
                tp_f = tp_f[tp_f["topic"].str.startswith("airline:")]

        if grp != "ALL":
            st.caption("Job 3 counts topics across the whole dataset, so the airline filter does not apply here. Use the topic list below.")

        sm = tp_f.groupby("topic")[["pos", "neg", "neu", "total"]].sum().reset_index()
        sm["Topic"] = sm["topic"].str.replace("airline:", "✈️ ", regex=False).str.replace("_", " ", regex=False)
        sm["Pos %"] = sm["pos"] / sm["total"] * 100
        sm["Neg %"] = sm["neg"] / sm["total"] * 100
        sm["Neu %"] = sm["neu"] / sm["total"] * 100
        sm["Net Sentiment"] = (sm["pos"] - sm["neg"]) / sm["total"]
        sm = sm.sort_values("total", ascending=False)

        q1, q2 = st.container(), st.container()
        with q1:
            st.subheader("Topic Sentiment Quadrant (Volume vs. Polarity)")
            fig_quad = px.scatter(
                sm,
                x="total",
                y="Net Sentiment",
                size="total",
                color="Net Sentiment",
                text="Topic",
                color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
                range_color=[-1, 1],
                size_max=48,
                hover_data={"total": ":,", "Pos %": ":.1f", "Neg %": ":.1f", "Net Sentiment": ":+.2f", "topic": False},
                title="High-Volume Pain Points (Bottom Right) vs. Positive Drivers (Top Right)",
            )
            # nudge labels of bubbles that sit close together
            nudge = {"seat": "middle left", "customer_service": "middle right", "bag": "middle left",
                     "delay": "bottom center", "cancelled": "middle right", "airline:Southwest": "middle right",
                     "airline:US_Airways": "bottom center", "airline:Delta": "middle left"}
            fig_quad.update_traces(textposition=[nudge.get(t, "top center") for t in sm["topic"]],
                                   textfont=dict(size=12, color="#E2E8F0"), cliponaxis=False)
            fig_quad.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.5)")
            fig_quad.update_layout(
                **PLOTLY_LAYOUT,
                height=520,
                xaxis=dict(title="Total Mentions (Job 3)", gridcolor="rgba(148,163,184,0.12)"),
                yaxis=dict(title="Net Sentiment = (Pos − Neg) / Total", range=[-1.08, 1.08], gridcolor="rgba(148,163,184,0.12)"),
                coloraxis_showscale=False,
            )
            show_chart(fig_quad)

        with q2:
            st.subheader("Sentiment Split by Topic")
            sm_bar = sm.head(12).sort_values("Net Sentiment", ascending=True)
            fig_tbar = go.Figure()
            fig_tbar.add_trace(go.Bar(y=sm_bar["Topic"], x=sm_bar["Neg %"], name="Neg %", orientation="h", marker_color=COLORS["neg"]))
            if sm_bar["Neu %"].sum() > 0:
                fig_tbar.add_trace(go.Bar(y=sm_bar["Topic"], x=sm_bar["Neu %"], name="Neu %", orientation="h", marker_color=COLORS["neu"]))
            fig_tbar.add_trace(go.Bar(y=sm_bar["Topic"], x=sm_bar["Pos %"], name="Pos %", orientation="h", marker_color=COLORS["pos"]))
            fig_tbar.update_layout(
                **PLOTLY_LAYOUT,
                barmode="stack",
                height=520,
                xaxis=dict(title="Share (%)", range=[0, 100]),
                yaxis=dict(title=""),
                title="Top Topics Ranked by Net Polarity",
            )
            show_chart(fig_tbar)

        st.divider()
        st.subheader("Daily Topic Net Sentiment Trajectory")
        avail_topics = sm["topic"].tolist()
        sel_topics = st.multiselect(
            "Compare Topics Over Time",
            options=avail_topics,
            default=avail_topics[: min(5, len(avail_topics))],
            format_func=lambda x: x.replace("airline:", "✈️ ").replace("_", " "),
        )
        min_mentions = st.slider(
            "Minimum tweets per day for a point",
            1, 30, MIN_DAY_TWEETS if ds == "airline" else 5,
            help="A day with one tweet can only score -1 or +1, which looks like a spike. Such days are hidden.",
        )
        if sel_topics:
            tt = tp_f[tp_f["topic"].isin(sel_topics)].groupby(["date", "topic"])[["pos", "neg", "total"]].sum().reset_index()
            tt["net"] = (tt["pos"] - tt["neg"]) / tt["total"]
            piv_n = tt.pivot(index="date", columns="topic", values="total").sort_index()
            thin_t = ~(piv_n >= min_mentions)
            piv_t = tt.pivot(index="date", columns="topic", values="net").sort_index().mask(thin_t).rolling(smooth, min_periods=1).mean().mask(thin_t)
            fig_tl = go.Figure()
            for col_name in piv_t.columns:
                fig_tl.add_trace(
                    go.Scatter(
                        x=piv_t.index,
                        y=piv_t[col_name],
                        name=col_name.replace("airline:", "✈️ ").replace("_", " "),
                        mode="lines+markers",
                        connectgaps=True,
                        line=dict(width=2.4),
                        marker=dict(size=5),
                    )
                )
            fig_tl.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.45)")
            fig_tl.update_layout(
                **PLOTLY_LAYOUT,
                height=440,
                hovermode="x unified",
                yaxis=dict(title="Net Sentiment", range=[-1.05, 1.05], gridcolor="rgba(148,163,184,0.12)"),
                xaxis=dict(title=""),
            )
            show_chart(fig_tl)

        with st.expander("📋 Full Topic Metrics Table & CSV Export", expanded=False):
            tbl = sm[["Topic", "total", "pos", "neg", "neu", "Pos %", "Neg %", "Net Sentiment"]].rename(
                columns={"total": "Mentions", "pos": "Pos", "neg": "Neg", "neu": "Neu"}
            )
            st.dataframe(
                tbl.style.format(
                    {
                        "Mentions": "{:,.0f}",
                        "Pos": "{:,.0f}",
                        "Neg": "{:,.0f}",
                        "Neu": "{:,.0f}",
                        "Pos %": "{:.1f}%",
                        "Neg %": "{:.1f}%",
                        "Net Sentiment": "{:+.2f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "⬇️ Download Topic Metrics CSV",
                data=tbl.to_csv(index=False).encode("utf-8"),
                file_name=f"{ds}_topics_summary.csv",
                mime="text/csv",
            )

# ===========================================================================
# TAB 3: WORD FREQUENCY & VOCABULARY LAB (JOBS 1 & 4)
# ===========================================================================
with tab3:
    if topwords is None or topwords[topwords["ds"] == ds].empty:
        st.info("No Job 4 top-words output available.")
    else:
        W = topwords[topwords["ds"] == ds].copy()
        w_groups = sorted(W["group"].unique())
        default_wg = grp if grp in w_groups else w_groups[0]

        st.subheader("Top-N Frequent Words Explorer (Job 4 · Bounded Min-Heap Reducer)")
        fc1, fc2, fc3 = st.columns([2, 2, 2])
        wg = fc1.selectbox(
            "Group / Airline",
            w_groups,
            index=w_groups.index(default_wg),
            format_func=lambda x: x.replace("_", " "),
            key="word_grp",
        )
        avail_labs = sorted(W[W["group"] == wg]["label"].unique(), key=lambda x: ["neg", "pos", "neu"].index(x))
        wlab = fc2.radio(
            "Sentiment Class",
            avail_labs,
            format_func=lambda x: {"neg": "🔴 Negative", "pos": "🟢 Positive", "neu": "⚪ Neutral"}.get(x, x),
            horizontal=True,
        )
        top_n_slider = fc3.slider("Top-K Words to Display", 10, 40, 20)

        top_sel = W[(W["group"] == wg) & (W["label"] == wlab)].sort_values("count", ascending=False)
        if top_sel.empty:
            st.info("No words found for this selection.")
        else:
            wc1, wc2 = st.columns([1.15, 1], gap="large")
            with wc1:
                bar_df = top_sel.head(top_n_slider).iloc[::-1]
                bar_color = COLORS.get(wlab, COLORS["accent"])
                fig_wbar = go.Figure(
                    go.Bar(
                        x=bar_df["count"],
                        y=bar_df["word"],
                        orientation="h",
                        marker_color=bar_color,
                        text=bar_df["count"].map(lambda v: f"{v:,}"),
                        textposition="outside",
                    )
                )
                fig_wbar.update_layout(
                    **PLOTLY_LAYOUT,
                    height=440,
                    title=f"Top {top_n_slider} Words · {wg.replace('_', ' ')} ({wlab.upper()})",
                    xaxis=dict(title="MapReduce Word Count", gridcolor="rgba(148,163,184,0.12)"),
                    yaxis=dict(title=""),
                )
                show_chart(fig_wbar)

            with wc2:
                st.markdown(f"**WordCloud · {wg.replace('_', ' ')} ({wlab.upper()})**")
                cmap = {"pos": "Greens", "neg": "Reds", "neu": "Blues"}.get(wlab, "cool")
                wc = WordCloud(
                    width=800,
                    height=520,
                    background_color="#0F172A",
                    colormap=cmap,
                    max_words=80,
                    prefer_horizontal=0.85,
                ).generate_from_frequencies(dict(zip(top_sel["word"], top_sel["count"])))
                fig_wc, ax = plt.subplots(figsize=(7, 4.6), facecolor="#0F172A")
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                plt.tight_layout(pad=0)
                st.pyplot(fig_wc)
                plt.close(fig_wc)

        st.divider()
        st.subheader("⚖️ Polarizing Words — Positive vs. Negative Log-Odds Lift")
        st.caption(
            "Compares relative word frequencies across Positive vs. Negative tweets using smoothed log₂ odds ratio "
            "to surface words uniquely characteristic of praise vs. complaints."
        )
        pol_source = wordfreq[(wordfreq["ds"] == ds) & (wordfreq["group"] == wg)] if wordfreq is not None else W[W["group"] == wg]
        pol_df = compute_polarizing_words(pol_source, top_k=12)
        if not pol_df.empty:
            fig_pol = go.Figure(
                go.Bar(
                    x=pol_df["log_lift"],
                    y=pol_df["word"],
                    orientation="h",
                    marker_color=[COLORS["pos"] if v >= 0 else COLORS["neg"] for v in pol_df["log_lift"]],
                    customdata=np.stack([pol_df["pos"], pol_df["neg"]], axis=-1),
                    hovertemplate="<b>%{y}</b><br>Log₂ Lift: %{x:+.2f}<br>Pos count: %{customdata[0]:,.0f}<br>Neg count: %{customdata[1]:,.0f}<extra></extra>",
                )
            )
            fig_pol.add_vline(x=0, line_color="#64748B", line_width=1.2)
            fig_pol.update_layout(
                **PLOTLY_LAYOUT,
                height=480,
                title=f"Most Polarizing Terms in {wg.replace('_', ' ')} (← Negative Skew | Positive Skew →)",
                xaxis=dict(title="Log₂ Relative Frequency Lift (Pos / Neg)", gridcolor="rgba(148,163,184,0.12)"),
                yaxis=dict(title=""),
            )
            show_chart(fig_pol)

        if wordfreq is not None:
            st.divider()
            wf_ds = wordfreq[wordfreq["ds"] == ds]
            uniq_vocab = int(wf_ds["word"].nunique())
            tot_tokens = int(wf_ds["count"].sum())
            st.subheader("🔎 Global Vocabulary Search (Job 1 · Full `wordfreq.tsv`)")
            st.caption(
                f"Query all **{uniq_vocab:,} unique tokens** ({tot_tokens:,} total occurrences emitted by Job 1) "
                f"across every group & sentiment label."
            )
            sc1, sc2 = st.columns([2, 1])
            q_word = sc1.text_input(
                "Enter exact word or prefix (e.g., delay, refund, wifi, awesome, coffee)",
                value="delay" if ds == "airline" else "love",
            ).strip().lower()
            exact_only = sc2.checkbox("Exact match only", value=False)
            if q_word:
                if exact_only:
                    hits = wf_ds[wf_ds["word"] == q_word]
                else:
                    hits = wf_ds[wf_ds["word"].str.startswith(q_word, na=False)]
                if hits.empty:
                    st.warning(f"No tokens matching `{q_word}` found in Job 1 output for `{ds}`.")
                else:
                    h_piv = (
                        hits.pivot_table(index=["word", "group"], columns="label", values="count", aggfunc="sum")
                        .fillna(0)
                        .astype(int)
                    )
                    h_piv["Total"] = h_piv.sum(axis=1)
                    h_piv = h_piv.sort_values("Total", ascending=False).head(30).reset_index()
                    h_piv["group"] = h_piv["group"].str.replace("_", " ", regex=False)
                    st.dataframe(h_piv, width="stretch", hide_index=True)

# ===========================================================================
# TAB 4: LEXICON VS GROUND TRUTH EVALUATION (JOB 2)
# ===========================================================================
with tab4:
    conf_ds = conf[conf["ds"] == ds].copy() if conf is not None else pd.DataFrame()
    if conf_ds.empty:
        st.info("No Job 2 confusion-matrix rows (`|CONF|`) found.")
    else:
        report_df, summary = compute_classification_metrics(conf_ds)

        m_cols = st.columns(4)
        kpi_card(
            m_cols[0],
            "Decided Accuracy",
            f"{summary['decided_acc']:.1%}",
            f"On {int(summary['decided_n']):,} polar tweets (pos/neg)",
            COLORS["pos"],
        )
        kpi_card(
            m_cols[1],
            "Overall Accuracy",
            f"{summary['overall_acc']:.1%}",
            f"All {int(summary['total']):,} tweets incl. neutral",
            COLORS["accent"],
        )
        kpi_card(
            m_cols[2],
            "Lexicon Coverage",
            f"{summary['coverage']:.1%}",
            "Tweets scoring non-zero in AFINN",
            COLORS["amber"],
        )
        kpi_card(
            m_cols[3],
            "Polar Macro-F1",
            f"{summary['macro_f1_polar']:.3f}",
            "Mean F1 across POS & NEG classes",
            COLORS["violet"],
        )

        st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

        e1, e2 = st.container(), st.container()
        with e1:
            st.subheader("Confusion Matrix (Job 2 `|CONF|` Counters)")
            norm_mode = st.radio(
                "Display Mode",
                ["Row-Normalized % (Recall)", "Raw Tweet Counts"],
                horizontal=True,
            )
            all_labels = [l for l in ["neg", "neu", "pos"] if l in set(conf_ds["label"])]
            all_preds = ["neg", "neu", "pos"]
            raw_mat = (
                conf_ds.pivot_table(index="label", columns="pred", values="n", aggfunc="sum")
                .reindex(index=all_labels, columns=all_preds, fill_value=0.0)
                .fillna(0.0)
            )
            if norm_mode.startswith("Row"):
                z_mat = raw_mat.div(raw_mat.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100.0
                text_mat = [
                    [f"{z_mat.iloc[r, c]:.1f}%<br>({int(raw_mat.iloc[r, c]):,})" for c in range(len(all_preds))]
                    for r in range(len(all_labels))
                ]
                cb_title = "Row %"
            else:
                z_mat = raw_mat
                text_mat = [
                    [f"{int(raw_mat.iloc[r, c]):,}" for c in range(len(all_preds))]
                    for r in range(len(all_labels))
                ]
                cb_title = "Tweets"

            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=z_mat.values,
                    x=[p.upper() for p in all_preds],
                    y=[l.upper() for l in all_labels],
                    text=text_mat,
                    texttemplate="%{text}",
                    textfont=dict(size=12),
                    colorscale="Blues",
                    colorbar=dict(title=cb_title),
                )
            )
            fig_cm.update_layout(
                **PLOTLY_LAYOUT,
                height=360,
                xaxis=dict(title="AFINN Lexicon Prediction", side="bottom"),
                yaxis=dict(title="Dataset Ground-Truth Label", autorange="reversed"),
                title="Ground Truth (Rows) vs. AFINN Prediction (Columns)",
            )
            show_chart(fig_cm)

        with e2:
            st.subheader("Per-Class Classification Report")
            st.dataframe(
                report_df.style.format(
                    {
                        "Precision": "{:.1%}",
                        "Recall": "{:.1%}",
                        "F1-Score": "{:.3f}",
                        "Support": "{:,.0f}",
                    }
                ).background_gradient(subset=["F1-Score"], cmap="YlGn"),
                width="stretch",
                hide_index=True,
                height=160,
            )
            st.markdown(
                """
                <div class="callout-card">
                    <b>🧠 Why Does AFINN Disagree With Human Labels?</b>
                    <ul style="margin: 0.45rem 0 0 1.1rem; padding: 0;">
                        <li><b>Sarcasm &amp; Irony:</b> Tweets like <i>"Great job losing my bag again!"</i> score positive in AFINN due to "great", but are human-labeled negative.</li>
                        <li><b>Out-of-Vocabulary Domain Terms:</b> Airline slang like <code>flightled</code> or <code>rebooked</code> is absent from AFINN, causing neutral fallback.</li>
                        <li><b>1-Token Negation Window:</b> <code>common.py</code> flips the immediately following word after a negator (e.g., <i>"not good"</i> → <code>-3</code>), handling direct negation cleanly in O(1) memory without heavy NLP parsing.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.subheader("Daily Agreement & Lexicon Coverage Over Time")
        daily_eval = pd.DataFrame(
            {
                "Decided Agreement %": (daily["agree"] / daily["decided"].replace(0, np.nan) * 100.0),
                "Lexicon Coverage %": ((daily["lex_pos"] + daily["lex_neg"]) / daily["n"] * 100.0),
            },
            index=daily.index,
        ).mask(daily["n"] < MIN_DAY_TWEETS).rolling(smooth, min_periods=1).mean().mask(daily["n"] < MIN_DAY_TWEETS)

        fig_ev = go.Figure()
        fig_ev.add_trace(
            go.Scatter(
                x=daily_eval.index,
                y=daily_eval["Decided Agreement %"],
                name="Decided Agreement %",
                mode="lines+markers",
                line=dict(color=COLORS["pos"], width=2.6),
                marker=dict(size=5),
            )
        )
        fig_ev.add_trace(
            go.Scatter(
                x=daily_eval.index,
                y=daily_eval["Lexicon Coverage %"],
                name="Non-Neutral Coverage %",
                mode="lines",
                line=dict(color=COLORS["accent"], width=2.2, dash="dash"),
            )
        )
        fig_ev.update_layout(
            **PLOTLY_LAYOUT,
            height=320,
            hovermode="x unified",
            yaxis=dict(title="Percentage (%)", range=[0, 105], gridcolor="rgba(148,163,184,0.12)"),
            xaxis=dict(title=""),
            title=f"Agreement & Coverage Stability ({smooth}-day rolling mean)",
        )
        show_chart(fig_ev)

# ===========================================================================
# TAB 5: LIVE MAPREDUCE & LEXICON SANDBOX (VIVA DEMO)
# ===========================================================================
with tab5:
    st.subheader("🧪 Live MapReduce Mapper & AFINN Scoring Sandbox")
    st.caption(
        "Runs the exact production functions from `jobs/common.py` and `jobs/afinn.txt` in real time. "
        "Ideal for demonstrating tokenization, negation-flipping, and literal Hadoop Streaming `key\\tvalue` emissions during a viva."
    )

    presets = {
        "Negation Flip Demo (Airline)": ("airline", "United", "@United the flight was not good and never on time, terrible delay and lost bag!"),
        "Positive Praise Demo (Airline)": ("airline", "Southwest", "@SouthwestAir awesome crew and great customer service today, love flying with you! https://t.co/xyz"),
        "Sarcasm Limitation Demo": ("airline", "US_Airways", "@USAirways oh great, another wonderful 4 hour delay and still no refund..."),
        "Sentiment140 Tech Demo": ("s140", "general", "Just got my new iPhone and Google Maps works amazing, hate waking up for my Monday exam though!"),
    }

    if "sandbox_text" not in st.session_state:
        st.session_state["sandbox_text"] = presets["Negation Flip Demo (Airline)"][2]
        st.session_state["sandbox_ds"] = "airline"
        st.session_state["sandbox_grp"] = "United"

    p_cols = st.columns(len(presets))
    for col, (pname, (pds, pgrp, ptxt)) in zip(p_cols, presets.items()):
        if col.button(pname, width="stretch"):
            st.session_state["sandbox_text"] = ptxt
            st.session_state["sandbox_ds"] = pds
            st.session_state["sandbox_grp"] = pgrp

    in1, in2, in3 = st.columns([3.5, 1, 1])
    sample_text = in1.text_area("Tweet Text to Trace Through Mappers", key="sandbox_text", height=95)
    sb_ds = in2.selectbox("Dataset Context", ["airline", "s140"], index=0 if st.session_state.get("sandbox_ds") == "airline" else 1)
    sb_grp = in3.text_input("Group / Airline", value=st.session_state.get("sandbox_grp", "United"))
    sb_date = dt.date.today().strftime("%Y-%m-%d")

    sb_label = st.radio(
        "Dataset label of this tweet (Jobs 1 and 3 count by this label, not by the AFINN prediction)",
        ["neg", "neu", "pos"] if sb_ds == "airline" else ["neg", "pos"],
        horizontal=True,
    )

    if sample_text.strip():
        sim = simulate_tweet_pipeline(sample_text, sb_ds, sb_grp.replace(" ", "_"), afinn_lex)

        pred_badge_color = COLORS.get(sim["pred"], COLORS["neu"])
        scols = st.columns(4)
        kpi_card(scols[0], "Predicted Label", sim["pred"].upper(), "Based on AFINN score sign", pred_badge_color)
        kpi_card(scols[1], "AFINN Net Score", f"{sim['score']:+d}", f"{sum(1 for x in sim['trace'] if x['raw_afinn'] != 0)} matched AFINN words", COLORS["accent"])
        kpi_card(scols[2], "Negation Flips", str(sum(1 for x in sim["trace"] if x["flipped"])), "1-token lookahead flip", COLORS["amber"])
        kpi_card(scols[3], "Matched Topics (Job 3)", str(len(sim["topic_hits"])), ", ".join(sim["topic_hits"]) or "None", COLORS["violet"])

        st.markdown("#### 1. Token-by-Token AFINN Scoring Trace (`jobs/common.py`)")
        pills_html = ['<div class="tok-wrap">']
        for item in sim["trace"]:
            tok = html.escape(item["token"])
            if item["flipped"]:
                cls = "tok-pill tok-flip"
                tag = f"FLIP {item['raw_afinn']:+d}→{item['effective_score']:+d}"
            elif item["is_negator"]:
                cls = "tok-pill tok-flip"
                tag = "NEGATOR"
            elif item["effective_score"] > 0:
                cls = "tok-pill tok-pos"
                tag = f"{item['effective_score']:+d}"
            elif item["effective_score"] < 0:
                cls = "tok-pill tok-neg"
                tag = f"{item['effective_score']:+d}"
            elif item["is_stop"]:
                cls = "tok-pill tok-stop"
                tag = "stop"
            else:
                cls = "tok-pill"
                tag = "0"
            pills_html.append(f'<span class="{cls}"><b>{tok}</b> <small>{tag}</small></span>')
        pills_html.append("</div>")
        st.markdown("".join(pills_html), unsafe_allow_html=True)

        st.markdown("#### 2. Literal Hadoop Streaming Mapper Outputs (`key \\t value`)")
        m1, m2, m3 = st.tabs(["Job 1 · wordfreq_mapper.py", "Job 2 · lexicon_mapper.py", "Job 3 · topics_mapper.py"])
        with m1:
            wf_lines = [f"{sb_ds}|{sb_grp.replace(' ', '_')}|{sb_label}|{w}\t1" for w in sim["clean_toks"]]
            st.code("\n".join(wf_lines) if wf_lines else "(no non-stopword tokens > 2 chars)", language="text")
            st.caption("Stopwords, URLs, and @mentions are stripped before Job 1 emits `(key, 1)`.")
        with m2:
            pred = sim["pred"]
            decided = int(sb_label != "neu" and pred != "neu")
            vals = [1, pred == "pos", pred == "neg", pred == "neu", sb_label == "pos", sb_label == "neg",
                    sb_label == "neu", decided, decided and pred == sb_label, sim["score"]]
            vec = ",".join(str(int(v)) for v in vals)
            j2_out = (
                f"{sb_ds}|{sb_grp.replace(' ', '_')}|{sb_date}\t{vec}\n"
                f"{sb_ds}|CONF|{sb_label}|{pred}\t1"
            )
            st.code(j2_out, language="text")
            st.caption("Vector schema: `n, lex_pos, lex_neg, lex_neu, lab_pos, lab_neg, lab_neu, decided, agree, score_sum`.")
        with m3:
            if sim["topic_hits"]:
                j3_lines = [
                    f"{sb_ds}|{t.replace(' ', '_')}|{sb_date}\t{int(sb_label=='pos')},{int(sb_label=='neg')},{int(sb_label=='neu')},1"
                    for t in sim["topic_hits"]
                ]
                st.code("\n".join(j3_lines), language="text")
            else:
                st.info("No default topics matched this tweet.")

# ===========================================================================
# TAB 6: ARCHITECTURE & VIVA DEFENSE GUIDE
# ===========================================================================
with tab6:
    st.subheader("🏗️ End-to-End Hadoop MapReduce Pipeline Architecture")
    st.markdown(
        """
        <div class="pipeline-grid">
            <div class="pipe-step">
                <div class="pipe-num">STAGE 1 · INGEST</div>
                <div class="pipe-title">preprocess.py → HDFS</div>
                <div class="pipe-desc">Unifies US Airline CSV &amp; Sentiment140 CSV into a 6-column TSV (<code>ds, date, hour, group, label, text</code>) and uploads to HDFS.</div>
            </div>
            <div class="pipe-step">
                <div class="pipe-num">JOB 1 · WORDFREQ</div>
                <div class="pipe-title">wordfreq_mapper + Combiner</div>
                <div class="pipe-desc">Emits <code>ds|group|label|word → 1</code>. Uses <code>sum_reducer.py</code> as Combiner + optional <code>KeyFieldBasedPartitioner</code>.</div>
            </div>
            <div class="pipe-step">
                <div class="pipe-num">JOB 2 · LEXICON</div>
                <div class="pipe-title">AFINN Distributed Cache</div>
                <div class="pipe-desc">Ships <code>afinn.txt</code> via <code>-files</code>. Computes daily 10-field metric vectors + <code>|CONF|</code> confusion counts in one pass.</div>
            </div>
            <div class="pipe-step">
                <div class="pipe-num">JOB 3 · TOPICS</div>
                <div class="pipe-title">Regex Topic Tagging</div>
                <div class="pipe-desc">Matches default or custom <code>TOPICS</code> env keywords + airline entities to emit daily <code>pos,neg,neu,total</code> vectors.</div>
            </div>
            <div class="pipe-step">
                <div class="pipe-num">JOB 4 · CHAINED</div>
                <div class="pipe-title">Top-N Bounded Min-Heap</div>
                <div class="pipe-desc">Chained on Job 1 HDFS output. <code>topn_reducer.py</code> keeps Top-N words per key in <b>O(N) memory</b> using <code>heapq</code>.</div>
            </div>
            <div class="pipe-step">
                <div class="pipe-num">STAGE 3 · SERVE</div>
                <div class="pipe-title">results/ → Streamlit</div>
                <div class="pipe-desc">Copies HDFS <code>part-*</code> outputs into <code>results/*.tsv</code> for interactive visual analytics &amp; evaluation.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("⚙️ MapReduce Job Technical Specification")
    spec_df = pd.DataFrame(
        [
            {
                "Job": "Job 1: Word Frequency",
                "Mapper → Reducer": "wordfreq_mapper.py → sum_reducer.py",
                "Combiner": "Yes (Associative Sum)",
                "Partitioner / Optimization": "Optional KeyFieldBasedPartitioner",
                "Output Key → Value": "ds|group|label|word → count",
            },
            {
                "Job": "Job 2: Lexicon & Eval",
                "Mapper → Reducer": "lexicon_mapper.py → sum_reducer.py",
                "Combiner": "Yes (Vector Sum)",
                "Partitioner / Optimization": "Distributed Cache (-files afinn.txt) + Counters",
                "Output Key → Value": "ds|group|date → 10-val vector; ds|CONF|lbl|pred → n",
            },
            {
                "Job": "Job 3: Topic Trends",
                "Mapper → Reducer": "topics_mapper.py → sum_reducer.py",
                "Combiner": "Yes (Vector Sum)",
                "Partitioner / Optimization": "Runtime -cmdenv TOPICS injection",
                "Output Key → Value": "ds|topic|date → pos,neg,neu,total",
            },
            {
                "Job": "Job 4: Chained Top-N",
                "Mapper → Reducer": "topn_mapper.py → topn_reducer.py",
                "Combiner": "No (Chained on Job 1)",
                "Partitioner / Optimization": "Bounded Min-Heap O(N) memory via heapq",
                "Output Key → Value": "ds|group|label → word, count (Top 100)",
            },
        ]
    )
    st.dataframe(spec_df, width="stretch", hide_index=True)

    st.divider()
    b1, b2 = st.columns([1.15, 1], gap="large")
    with b1:
        st.subheader("📊 Cross-Dataset Benchmark Summary")
        bench_rows = []
        for d_key in sorted(trend["ds"].unique()):
            td = trend[trend["ds"] == d_key]
            cd = conf[conf["ds"] == d_key] if conf is not None else pd.DataFrame()
            _, sm_eval = compute_classification_metrics(cd) if not cd.empty else (None, {})
            u_words = int(wordfreq[wordfreq["ds"] == d_key]["word"].nunique()) if wordfreq is not None else 0
            bench_rows.append(
                {
                    "Dataset": "US Airline (2015)" if d_key == "airline" else "Sentiment140 (2009)" if d_key == "s140" else d_key,
                    "Tweets": int(td["n"].sum()),
                    "Days": int(td["date"].nunique()),
                    "Groups": int(td["group"].nunique()),
                    "Unique Words": u_words,
                    "Pos %": td["pos"].sum() / td["n"].sum(),
                    "Neg %": td["neg"].sum() / td["n"].sum(),
                    "Decided Acc": sm_eval.get("decided_acc", 0.0),
                    "Coverage": sm_eval.get("coverage", 0.0),
                }
            )
        bench_df = pd.DataFrame(bench_rows)
        st.dataframe(
            bench_df.style.format(
                {
                    "Tweets": "{:,.0f}",
                    "Unique Words": "{:,.0f}",
                    "Pos %": "{:.1%}",
                    "Neg %": "{:.1%}",
                    "Decided Acc": "{:.1%}",
                    "Coverage": "{:.1%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with b2:
        st.subheader("🎓 Quick Viva Key Talking Points")
        with st.expander("Why is sum_reducer.py safe to reuse as a Combiner?"):
            st.write(
                "Vector addition is both **associative** and **commutative** — summing partial counts locally on each Mapper node "
                "before the Shuffle/Sort phase reduces network I/O dramatically while producing the exact same final sum."
            )
        with st.expander("Why use a Bounded Min-Heap in Job 4 instead of sorting?"):
            st.write(
                "Sorting all unique words per group requires **O(V log V)** time and **O(V)** memory in the reducer. "
                "A min-heap of size `N` (`TOPN=100`) streams values in **O(V log N)** time and strictly **O(N)** memory, "
                "preventing OutOfMemory errors on massive vocabularies."
            )
        with st.expander("How does Hadoop distribute afinn.txt to worker nodes?"):
            st.write(
                "Passing `-files jobs/common.py,jobs/afinn.txt,...` leverages Hadoop's **Distributed Cache**, copying the small "
                "39 KB lexicon once per node into each task's working directory instead of repeatedly querying HDFS per tweet."
            )
        with st.expander("How do you handle malformed records in Big Data pipelines?"):
            st.write(
                "`jobs/common.py` validates every TSV line has 6 columns; malformed rows are skipped gracefully and tracked "
                "via Hadoop Streaming custom counters (`reporter:counter:quality,malformed_records,1`), visible in the YARN UI."
            )

    with st.expander("📂 Inspect Raw MapReduce Result Files (`results/*.tsv`)"):
        sel_file = st.selectbox("Choose output artifact", ["sentiment.tsv", "topics.tsv", "topwords.tsv", "wordfreq.tsv"])
        fp = RESULTS_DIR / sel_file
        if fp.exists():
            with open(fp, encoding="utf-8", errors="replace") as f:
                preview_lines = [next(f, "") for _ in range(25)]
            st.caption(f"Showing first 25 lines of `results/{sel_file}` ({format_bytes(fp.stat().st_size)})")
            st.code("".join(preview_lines), language="text")

# ===========================================================================
# TAB 7: RUN HADOOP / LOCAL MAPREDUCE JOBS
# ===========================================================================
with tab7:
    st.subheader("⚙️ Execute MapReduce Pipeline")
    diag1, diag2, diag3, diag4 = st.columns(4)
    diag1.metric("HADOOP_HOME", "Set ✅" if HADOOP_HOME else "Not Set ❌")
    diag2.metric("hadoop CLI", "Found ✅" if HADOOP_BIN else "Not Found ❌")
    diag3.metric("data/tweets.tsv", "Ready ✅" if TSV_EXISTS else "Missing ⚠️")
    diag4.metric("OS / Mode", f"{os.name.upper()} · {'Live' if HADOOP_OK else 'Hosted Demo'}")

    if not HADOOP_OK and not (BASH_OK and TSV_EXISTS):
        st.info(
            "Hadoop is not available on this host (expected on Streamlit Community Cloud). "
            "This dashboard renders real pre-computed outputs from a local Hadoop MapReduce run committed in `results/`. "
            "To execute jobs live, clone the repository locally, run `preprocess.py`, and launch `streamlit run dashboard/app.py`."
        )
    else:
        st.markdown("Configure and trigger the Hadoop Streaming jobs directly from the dashboard:")
        engines = []
        if HADOOP_OK:
            engines.append("Hadoop Local Runner (RUNNER=local, HDFS + MapReduce)")
            engines.append("Hadoop YARN Cluster (run_hadoop.py)")
        if BASH_OK and TSV_EXISTS:
            engines.append("Local Pipe Simulation (run_local.sh, no HDFS)")

        r1, r2 = st.columns(2)
        engine = r1.selectbox("Execution Engine", engines)
        which = r2.radio(
            "Pipeline Scope",
            ["topics", "all"],
            format_func=lambda x: "Job 3 Only (Fast Custom Topics)" if x == "topics" else "All 4 Jobs (Full Pipeline)",
            horizontal=True,
        )

        p1, p2 = st.columns([3, 1])
        topics_in = p1.text_input(
            "Custom Topics for Job 3 (comma-separated, leave blank for defaults)",
            placeholder="e.g., obama, iphone, customer service, wifi",
        )
        topn_in = p2.number_input("Job 4 Top-N", min_value=20, max_value=500, value=100, step=10)

        b_run, b_reload = st.columns([1.2, 1])
        if b_run.button("🚀 Launch MapReduce Job", type="primary", width="stretch"):
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TOPN": str(int(topn_in))}
            if topics_in.strip():
                env["TOPICS"] = topics_in.strip()

            if engine.startswith("Hadoop Local"):
                env["RUNNER"] = "local"
                cmd = [sys.executable, "run_hadoop.py", which]
            elif engine.startswith("Hadoop YARN"):
                env.pop("RUNNER", None)
                cmd = [sys.executable, "run_hadoop.py", which]
            else:
                cmd = ["bash", "run_local.sh", which]

            with st.spinner("Running MapReduce pipeline... (full dataset runs can take a few minutes)"):
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )

            st.session_state["last_job_rc"] = proc.returncode
            st.session_state["last_job_log"] = proc.stdout or ""
            if proc.returncode == 0:
                st.cache_data.clear()

        if b_reload.button("🔄 Refresh Cached Results", width="stretch"):
            st.cache_data.clear()
            st.rerun()

        if "last_job_rc" in st.session_state:
            rc = st.session_state["last_job_rc"]
            log = st.session_state.get("last_job_log", "")
            if rc == 0:
                st.success("✅ Pipeline completed successfully! `results/` refreshed — click **Refresh Cached Results** to update all charts.")
            else:
                st.error(f"❌ Job failed with exit code {rc}. Inspect the summary and full log below.")

            keys = ("> ", "completed successfully", "failed", "ERROR", "Exception", "done ->", "command failed", "missing", "Output directory", "not found")
            filtered_log = "\n".join(l[:240] for l in log.splitlines() if any(k in l for k in keys))[-3500:]
            st.code(filtered_log or "(no summary log lines captured)", language="text")
            with st.expander("Full Execution Log (last 8,000 chars)"):
                st.code(log[-8000:], language="text")
