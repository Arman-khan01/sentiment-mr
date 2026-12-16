#!/usr/bin/env bash
# Simulates Hadoop Streaming locally:  mapper | sort (shuffle) | reducer.   Usage: ./run_local.sh [all|topics]
set -euo pipefail; export LC_ALL=C
cd "$(dirname "$0")"; mkdir -p results; J=jobs; IN=data/tweets.tsv
if [ "${1:-all}" = "all" ]; then
  python3 $J/wordfreq_mapper.py < $IN | sort | python3 $J/sum_reducer.py > results/wordfreq.tsv ; echo "job1 done"
  (cd $J && python3 lexicon_mapper.py < ../$IN) | sort | python3 $J/sum_reducer.py > results/sentiment.tsv ; echo "job2 done"
  python3 $J/topn_mapper.py < results/wordfreq.tsv | sort | python3 $J/topn_reducer.py > results/topwords.tsv ; echo "job4 done"
fi
python3 $J/topics_mapper.py < $IN | sort | python3 $J/sum_reducer.py > results/topics.tsv ; echo "job3 done"
