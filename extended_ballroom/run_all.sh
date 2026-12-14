#!/bin/zsh
set -e
PY=.venv/bin/python
LOGS=extended_ballroom/results/logs
mkdir -p $LOGS

$PY -W ignore extended_ballroom/prepare.py
$PY -W ignore extended_ballroom/tempo_range.py > $LOGS/tempo_range.log 2>&1
RANGE=$(grep "Chosen range" $LOGS/tempo_range.log | awk '{print $3}')
$PY -W ignore extended_ballroom/run_experiments.py extract --tactus-max ${RANGE#*-} > $LOGS/extract.log 2>&1
$PY -W ignore extended_ballroom/run_experiments.py evaluate > $LOGS/evaluate.log 2>&1
$PY -W ignore extended_ballroom/run_experiments.py evaluate-album > $LOGS/evaluate_album.log 2>&1
$PY -W ignore extended_ballroom/run_experiments.py cross-dataset > $LOGS/cross_dataset.log 2>&1
$PY -W ignore extended_ballroom/run_experiments.py mfcc > $LOGS/mfcc.log 2>&1
$PY -W ignore extended_ballroom/run_experiments.py extract-rubberband > $LOGS/extract_rubberband.log 2>&1
$PY -W ignore extended_ballroom/run_experiments.py evaluate-rubberband > $LOGS/evaluate_rubberband.log 2>&1
$PY extended_ballroom/make_figures.py
