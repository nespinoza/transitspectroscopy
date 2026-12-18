#!/bin/bash
# SOSS, then NIRSpec G395H: catalogue, download, reduce, push median ramps (fetch_median_ramps.py docstring).
# Usage:  nohup bash run_soss_g395h.sh > run.out 2>&1 &
#   ROOT    raw data, CRDS cache, data clone       (default /astro/planet/nespinoza/nonlinearity)
#   REMOTE  git remote the products are pushed to  (default: the transitspectroscopy repository, over ssh)
#   EXTRA   more options, e.g. "--delete-uncal --download-workers 4 --mem-gb 8"
set -e
cd "$(dirname "$0")"
ROOT=${ROOT:-/astro/planet/nespinoza/nonlinearity}
REMOTE=${REMOTE:-git@github.com:nespinoza/transitspectroscopy.git}
for MODE in soss g395h; do
    python fetch_median_ramps.py catalogue --mode $MODE --root "$ROOT" --remote "$REMOTE" $EXTRA
    python fetch_median_ramps.py run --mode $MODE --root "$ROOT" --remote "$REMOTE" $EXTRA
done
