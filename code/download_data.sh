#!/bin/sh
# Downloads the public data sets (about 3.8 GB) and compares them with the files that were used for the article.
# usage: sh code/download_data.sh [FOLDER]      default folder: data/ in the root of the repository
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/../data"}
mkdir -p "$out" && cd "$out" || exit 1

get() { [ -s "$1" ] || curl -fL --retry 3 -o "$1" "$2" || echo "could not download $1 from $2"; }

uci=https://archive.ics.uci.edu/static/public
hub=https://huggingface.co/datasets
get sc2.tar.gz https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz
get dsa.zip "$uci/256/daily+and+sports+activities.zip"
get ins_InsectSound_X.npy "$hub/monster-monash/InsectSound/resolve/main/InsectSound_X.npy"
get ins_InsectSound_y.npy "$hub/monster-monash/InsectSound/resolve/main/InsectSound_y.npy"
get cwru_train.parquet "$hub/alidi/cwru-dataset/resolve/main/data/train-00000-of-00001.parquet"
get cwru_test.parquet "$hub/alidi/cwru-dataset/resolve/main/data/test-00000-of-00001.parquet"
get har.zip "$uci/240/human+activity+recognition+using+smartphones.zip"
get mhealth.zip "$uci/319/mhealth+dataset.zip"
get wisdm.zip "$uci/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip"
get loed.zip "https://zenodo.org/api/records/4121430/files/LoED_LoRaWAN_at_edge_dataset.zip/content"

if command -v sha256sum > /dev/null; then sha256sum -c "$here/data_sha256.txt"; else shasum -a 256 -c "$here/data_sha256.txt"; fi
