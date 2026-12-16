# Social Media Word Frequency & Sentiment Trend Analyzer (INT312)

MapReduce application (Hadoop Streaming, Python mappers/reducers) over the US Airline tweets (14.6k, Feb 2015)
and Sentiment140 (1.6M, Apr–Jun 2009), with a Streamlit dashboard.

```
CSV datasets → preprocess.py (unify schema, dates, labels) → HDFS
  Job 1  wordfreq   word counts per dataset|group|label        (combiner + KeyFieldBased partitioner)
  Job 2  lexicon    AFINN (Distributed Cache) vs dataset label, per day + confusion matrix
  Job 3  topics     topic/airline tagging → daily pos/neg/neu   (custom topics via TOPICS env)
  Job 4  topwords   chained on Job 1 output, top-N words per key (bounded heap reducer)
→ results/*.tsv (hdfs getmerge) → dashboard/app.py
```

## Run
```bash
pip install -r requirements.txt
python3 preprocess.py --airline Tweets.csv --s140 training.1600000.processed.noemoticon.csv   # → data/tweets.tsv
./run_local.sh            # no Hadoop needed: mapper | sort | reducer (same scripts Hadoop runs)
streamlit run dashboard/app.py
```
On Hadoop 3.x (pseudo-distributed is fine; Python 3 on every node):
```bash
export HADOOP_HOME=/path/to/hadoop     # needs hadoop-streaming jar under share/hadoop/tools/lib
./run_hadoop.sh                         # ingest to HDFS, run 4 jobs on YARN, getmerge into results/
TOPICS="obama,iphone,customer service" ./run_hadoop.sh topics   # re-run only Job 3 with your topics
```
Handy for the viva: `hdfs dfs -ls /user/$USER/sentiment_mr/out`, YARN UI at :8088 (job counters include `quality.malformed_records`).
Use `--limit 50000` in preprocess.py for a quick trial.

## Windows (native Hadoop)
```bat
:: 1) start HDFS + YARN (once per session, from %HADOOP_HOME%\sbin) and check with: jps
start-dfs.cmd & start-yarn.cmd
:: 2) from the project folder (A:\...\sentiment-mr)
python run_hadoop.py --dry-run      :: prints every command without running it
python run_hadoop.py                :: all 4 jobs;  python run_hadoop.py topics  -> Job 3 only
set RUNNER=local                    :: use this if YARN is not running (Hadoop local job runner)
```

## Live demo and data
- Live dashboard (Streamlit Community Cloud): _add link here_. It shows results from a real Hadoop MapReduce run; the **Run jobs** tab is disabled on the hosted site because there is no Hadoop server there.
- Datasets are not stored in this repo (too large). Download them and put the CSVs in `data/`:
  - US Airline Sentiment (Tweets.csv): https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
  - Sentiment140 (training.1600000.processed.noemoticon.csv): https://www.kaggle.com/datasets/kazanova/sentiment140
- `results/` holds the committed output of the MapReduce jobs, so the dashboard works straight after cloning.
- Note: the committed results come from Hadoop's local job runner over HDFS (`RUNNER=local`), not a YARN cluster.
