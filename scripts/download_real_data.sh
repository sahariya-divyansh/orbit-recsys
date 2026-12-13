#!/usr/bin/env bash
# Optional: fetch real short-video recommendation datasets to replace the
# zero-cost simulator with real logs. Nothing in this repo requires this —
# `orbit/data/simulator.py` runs standalone — but the loaders in
# `orbit/data/loaders.py` expect the raw files laid out as below if you
# want to try ORBIT's modules against real data instead.
#
# These are standard, citable research datasets. This script just
# documents / automates the download; it does not redistribute any data.
set -euo pipefail
mkdir -p data/raw

echo "== KuaiRec (fully-observed user x video matrix) =="
echo "   Paper: https://arxiv.org/abs/2202.10842"
echo "   Repo:  https://github.com/chongminggao/KuaiRec"
echo "   wget https://nas.chongminggao.top/KuaiRec/KuaiRec.zip -O data/raw/KuaiRec.zip"
echo "   (mirror / manual download: https://kuairec.com)"
echo

echo "== KuaiRand (unbiased sequential rec, randomly-exposed videos) =="
echo "   Paper: https://arxiv.org/abs/2208.08696"
echo "   Repo:  https://github.com/chongminggao/KuaiRand"
echo "   Download links are listed on the repo's README (Google Drive / rec mirrors)."
echo

echo "== MovieLens (generic implicit-feedback benchmark, not short-video) =="
echo "   https://grouplens.org/datasets/movielens/ (ml-1m or ml-25m)"
echo

echo "This script does not download anything by default (several of these"
echo "hosts are large files behind Drive links that change), it only prints"
echo "where to get them. Uncomment the line below once you have a reachable"
echo "KuaiRec mirror URL:"
echo
echo "# wget -O data/raw/KuaiRec.zip <your-mirror-url> && unzip data/raw/KuaiRec.zip -d data/raw/"
echo
echo "Then: from orbit.data.loaders import load_kuairec"
echo "      videos, users, interactions = load_kuairec('data/raw/KuaiRec')"
