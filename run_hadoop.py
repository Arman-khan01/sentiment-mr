#!/usr/bin/env python
"""Windows/Linux launcher for the 4 Hadoop Streaming jobs (replaces run_hadoop.sh).
Usage:  python run_hadoop.py [all|topics] [--dry-run]
Env:    HADOOP_HOME (required) | RUNNER=local (use Hadoop's local job runner if YARN is not running)
        TOPICS="obama,iphone" (Job 3 custom topics) | TOPN=100 | REDUCERS=2 | PY=python | PARTITIONER=1"""
import glob, os, pathlib, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent
WHICH = next((a for a in sys.argv[1:] if a in ("all", "topics")), "all")
DRY = "--dry-run" in sys.argv
BASE = "/sentiment_mr"                                   # HDFS working dir
PY = os.environ.get("PY", "python" if os.name == "nt" else "python3")
LOCAL = os.environ.get("RUNNER", "").lower() == "local"
REDUCERS = "1" if LOCAL else os.environ.get("REDUCERS", "2")
# Local runner scratch space: a folder inside the project, so it is always writable
# (the default /tmp/hadoop-<user> breaks when admin and normal terminals mix, or the drive changes).
LOCALDIR = ROOT / "tmp" / "mapred-local"

home = os.environ.get("HADOOP_HOME", "")
jars = sorted(glob.glob(os.path.join(home, "share", "hadoop", "tools", "lib", "hadoop-streaming-*.jar")))
JAR = os.environ.get("STREAM_JAR") or (jars[0] if jars else "")
HADOOP, HDFS = shutil.which("hadoop") or "hadoop", shutil.which("hdfs") or "hdfs"
if not JAR and not DRY:
    sys.exit("hadoop-streaming jar not found: set HADOOP_HOME (or STREAM_JAR).")

def q(a):
    """cmd.exe/hadoop.cmd split unquoted args at , ; = (and treat | & ^ % specially), so quote those on Windows."""
    a = str(a)
    return '"%s"' % a if os.name == "nt" and any(c in a for c in ' ,;=|&^%') else a

def run(cmd, check=True):
    line = " ".join(q(a) for a in cmd)
    print(">", line, flush=True)
    if DRY: return
    r = subprocess.run(line, shell=True) if os.name == "nt" else subprocess.run(cmd)
    if check and r.returncode: sys.exit("command failed (exit %d)" % r.returncode)

def stream(name, mapper, reducer, inp, out, combiner=False, partition=False):
    uris = ",".join((ROOT / "jobs" / f).as_uri() for f in ("common.py", "afinn.txt", mapper, reducer))

    def script(n):
        # local runner: point Python at the real script so no symlinks are needed
        return "%s %s" % (PY, (ROOT / "jobs" / n).as_posix() if LOCAL else n)

    run([HDFS, "dfs", "-rm", "-r", "-f", out], check=False)
    cmd = [HADOOP, "jar", JAR, "-D", "mapreduce.job.name=" + name, "-D", "mapreduce.job.reduces=" + REDUCERS]
    if LOCAL:
        cmd += ["-D", "mapreduce.framework.name=local", "-D", "mapreduce.cluster.local.dir=" + LOCALDIR.as_posix()]
    if partition and os.environ.get("PARTITIONER") == "1":   # '|' is special in cmd.exe, so opt-in on Windows
        cmd += ["-D", "mapreduce.map.output.key.field.separator=|", "-D", "mapreduce.partition.keypartitioner.options=-k1,2",
                "-partitioner", "org.apache.hadoop.mapred.lib.KeyFieldBasedPartitioner"]
    cmd += ["-files", uris, "-mapper", script(mapper), "-reducer", script(reducer)]
    if combiner: cmd += ["-combiner", script(reducer)]
    cmd += ["-input", inp, "-output", out, "-cmdenv", "TOPN=" + os.environ.get("TOPN", "100")]
    if os.environ.get("TOPICS"): cmd += ["-cmdenv", "TOPICS=" + os.environ["TOPICS"]]
    run(cmd)

def getmerge(hdfs_dir, local):
    """Copy job output out of HDFS with -cat (getmerge fails on Windows paths with URISyntaxException)."""
    dest = ROOT / "results" / local
    src = hdfs_dir + "/part-*"
    line = " ".join(q(a) for a in [HDFS, "dfs", "-cat", src])
    print(">", line, ">", dest, flush=True)
    if DRY: return
    with open(dest, "wb") as f:
        r = subprocess.run(line, shell=True, stdout=f) if os.name == "nt" \
            else subprocess.run([HDFS, "dfs", "-cat", src], stdout=f)
    if r.returncode: sys.exit("could not read " + hdfs_dir)

TSV = ROOT / "data" / "tweets.tsv"
if not TSV.exists() and not DRY:
    sys.exit("missing %s - run preprocess.py first (see README)." % TSV)
(ROOT / "results").mkdir(exist_ok=True)
if LOCAL and not DRY: LOCALDIR.mkdir(parents=True, exist_ok=True)
run([HDFS, "dfs", "-mkdir", "-p", BASE + "/input"])                                  # HDFS ingest
run([HDFS, "dfs", "-put", "-f", str(TSV), BASE + "/input/"])
if WHICH == "all":
    stream("job1-wordfreq", "wordfreq_mapper.py", "sum_reducer.py", BASE + "/input", BASE + "/out/wordfreq", True, True)
    stream("job2-lexicon", "lexicon_mapper.py", "sum_reducer.py", BASE + "/input", BASE + "/out/sentiment", True, True)
    stream("job4-topwords", "topn_mapper.py", "topn_reducer.py", BASE + "/out/wordfreq", BASE + "/out/topwords")  # chained on Job 1
    for d, f in (("wordfreq", "wordfreq.tsv"), ("sentiment", "sentiment.tsv"), ("topwords", "topwords.tsv")):
        getmerge(BASE + "/out/" + d, f)
stream("job3-topics", "topics_mapper.py", "sum_reducer.py", BASE + "/input", BASE + "/out/topics", True)
getmerge(BASE + "/out/topics", "topics.tsv")
print("done -> results/")
