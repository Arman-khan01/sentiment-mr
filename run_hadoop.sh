#!/usr/bin/env bash
# Runs the 4 jobs on a real Hadoop (YARN) cluster using Hadoop Streaming.   Usage: ./run_hadoop.sh [all|topics]
set -euo pipefail; cd "$(dirname "$0")"
JAR=${STREAM_JAR:-$(ls "$HADOOP_HOME"/share/hadoop/tools/lib/hadoop-streaming-*.jar | head -1)}
BASE=/user/$USER/sentiment_mr; R=${REDUCERS:-2}; J=jobs
PART=(-D mapreduce.map.output.key.field.separator='|' -D mapreduce.partition.keypartitioner.options=-k1,2)

stream() {  # name mapper reducer input output combiner(yes/no) [extra generic -D opts...]
  local name=$1 m=$2 r=$3 in=$4 out=$5 comb=$6; shift 6
  local files="$J/common.py,$J/afinn.txt,$J/$m,$J/$r" ; local c=()
  [ "$comb" = yes ] && c=(-combiner "python3 $r")
  hdfs dfs -rm -r -f "$out" >/dev/null 2>&1 || true
  hadoop jar "$JAR" -D mapreduce.job.name="$name" -D mapreduce.job.reduces=$R "$@" -files "$files" \
    -mapper "python3 $m" -reducer "python3 $r" "${c[@]}" -input "$in" -output "$out" \
    -cmdenv TOPICS="${TOPICS:-}" -cmdenv TOPN="${TOPN:-100}"
}

hdfs dfs -mkdir -p $BASE/input && hdfs dfs -put -f data/tweets.tsv $BASE/input/        # HDFS ingest
mkdir -p results
if [ "${1:-all}" = "all" ]; then
  stream "job1-wordfreq"  wordfreq_mapper.py sum_reducer.py  $BASE/input $BASE/out/wordfreq  yes "${PART[@]}" -partitioner org.apache.hadoop.mapred.lib.KeyFieldBasedPartitioner
  stream "job2-lexicon"   lexicon_mapper.py  sum_reducer.py  $BASE/input $BASE/out/sentiment yes "${PART[@]}" -partitioner org.apache.hadoop.mapred.lib.KeyFieldBasedPartitioner
  stream "job4-topwords"  topn_mapper.py     topn_reducer.py $BASE/out/wordfreq $BASE/out/topwords no   # chained: reads Job 1 output
  hdfs dfs -getmerge $BASE/out/wordfreq results/wordfreq.tsv
  hdfs dfs -getmerge $BASE/out/sentiment results/sentiment.tsv
  hdfs dfs -getmerge $BASE/out/topwords results/topwords.tsv
fi
stream "job3-topics" topics_mapper.py sum_reducer.py $BASE/input $BASE/out/topics yes
hdfs dfs -getmerge $BASE/out/topics results/topics.tsv
