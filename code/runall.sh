#!/bin/sh
# Runs the commands of a job file from list_jobs.py, several at a time.
# usage: sh code/runall.sh JOB_FILE [PARALLEL_JOBS]
jobs=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$0")" || exit 1
xargs -P "${2:-1}" -I{} sh -c '{}' < "$jobs"
