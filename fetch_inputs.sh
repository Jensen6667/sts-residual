#!/usr/bin/env bash
# Fetch the public third-party inputs into ./data at the versions used in the paper (SNAPSHOTS.md).
#
#   bash fetch_inputs.sh                  hub, hub1, ili, live and maps
#   bash fetch_inputs.sh hub              CDC FluSight forecast hub, seasons 2023-24 to 2025-26: forecast files of all
#                                         models at the pinned commit and the target file (about 1.8 GB)
#   bash fetch_inputs.sh hub1             first FluSight hub, 2021-22 and 2022-23 (Table S27; about 140 MB)
#   bash fetch_inputs.sh ili              FluSight Network archive: score tables and the constant-weight ensemble (about 0.5 GB)
#   bash fetch_inputs.sh ili-components   the same plus the forecast files of the 21 component models (about 3 GB more;
#                                         needed only for Figs S1, S3, S7, S8 and the completeness counts)
#   bash fetch_inputs.sh live             hub files of the 2026-27 season for the prospective record (about 110 MB)
#   bash fetch_inputs.sh maps             US Census state boundaries for the maps of Fig. 3 (less than 1 MB)
#
# Needs git 2.25 or later (partial clone, sparse checkout). Clones are reused if they exist. The NHSN vintages of the
# real-time analysis come from the Delphi Epidata API (src/pull_delphi_nhsn.py) and are also in the data archive.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="$ROOT/data"

HUB_URL=https://github.com/cdcepi/FluSight-forecast-hub
HUB_SHA=7f810f5bdeab5865186bdcf7afabba0c306341b6     # forecast files, 2026-05-22
TRUTH_SHA=84ced0768641839334572560f57fc53facd57ce2   # target data released 2026-10-21 (weeks ending up to 2026-10-17)
TRUTH_BLOB=df260ca47a1dd6dfd3fbe498eac44815b5d2562f
LIVE_SHA=d5c0830e8af2c5aa284d28416fde7def44ccc94f    # 2026-12-02; holds the target-data snapshot of 2026-12-02 used for the prospective record
HUB1_URL=https://github.com/cdcepi/Flusight-forecast-data
HUB1_SHA=c42804d2507ac590b4d900c28143db289f7d5645    # 2023-11-30
ILI_URL=https://github.com/FluSightNetwork/cdc-flusight-ensemble
ILI_SHA=a348416cdb8720a0011fdca60a860ed600d4edbe     # branch first-papers, 2019-11-08
MAPS_URL=https://www2.census.gov/geo/tiger/GENZ2021/shp/cb_2021_us_state_20m.zip   # state boundaries for the maps of Fig. 3

clone_at() {   # url  directory  commit  sparse paths...
  local url=$1 dir=$2 sha=$3
  shift 3
  if [ ! -d "$dir/.git" ]; then
    git -c core.autocrlf=false clone --filter=blob:none --no-checkout "$url" "$dir"
    git -C "$dir" config core.autocrlf false
  fi
  git -C "$dir" cat-file -e "$sha^{commit}" 2>/dev/null || git -C "$dir" fetch --quiet origin
  git -C "$dir" sparse-checkout set --cone "$@"
  git -C "$dir" checkout --quiet --detach "$sha"
  echo "$dir at $(git -C "$dir" rev-parse HEAD)"
}

fetch_hub() {
  clone_at "$HUB_URL" "$DATA/FluSight-forecast-hub" "$HUB_SHA" model-output target-data
  git -C "$DATA/FluSight-forecast-hub" show "$TRUTH_SHA:target-data/target-hospital-admissions.csv" > "$DATA/target-hospital-admissions.csv"
  local blob
  blob=$(git -C "$DATA/FluSight-forecast-hub" hash-object --no-filters "$DATA/target-hospital-admissions.csv")
  if [ "$blob" = "$TRUTH_BLOB" ]; then
    echo "data/target-hospital-admissions.csv: target data of 2026-10-21, checked"
  else
    echo "data/target-hospital-admissions.csv: unexpected content ($blob)" >&2
    exit 1
  fi
  # src/_r4_calendar.py reads every earlier version of the target file through git: fetch those versions now
  git -C "$DATA/FluSight-forecast-hub" rev-list "$HUB_SHA" -- target-data/target-hospital-admissions.csv \
    | sed 's|$|:target-data/target-hospital-admissions.csv|' \
    | git -C "$DATA/FluSight-forecast-hub" cat-file --batch > /dev/null
  echo "history of the target file up to the pinned commit: fetched"
}

fetch_hub1() {
  clone_at "$HUB1_URL" "$DATA/Flusight-forecast-data" "$HUB1_SHA" data-truth \
    data-forecasts/Flusight-ensemble data-forecasts/CMU-TimeSeries data-forecasts/CU-ensemble data-forecasts/MIGHTE-Nsemble \
    data-forecasts/SigSci-TSENS data-forecasts/UVAFluX-Ensemble data-forecasts/CEPH-Rtrend_fluH
}

fetch_ili() {   # optional extra sparse paths
  clone_at "$ILI_URL" "$DATA/cdc-flusight-ensemble" "$ILI_SHA" scores model-forecasts/cv-ensemble-models/constant-weights "$@"
}

fetch_live() {
  local hub="$DATA/FluSight-forecast-hub" out="$DATA/hub_2026-27" m p
  if [ ! -d "$hub/.git" ]; then
    echo "run 'bash fetch_inputs.sh hub' first" >&2
    exit 1
  fi
  git -C "$hub" cat-file -e "$LIVE_SHA^{commit}" 2>/dev/null || git -C "$hub" fetch --quiet origin
  mkdir -p "$out/target-data"
  git -C "$hub" show "$LIVE_SHA:target-data/time-series.csv" > "$out/target-data/time-series.csv"
  for m in CU-STS_base CU-STS_Residual; do
    mkdir -p "$out/model-output/$m"
    for p in $(git -C "$hub" ls-tree --name-only "$LIVE_SHA" "model-output/$m/"); do
      git -C "$hub" show "$LIVE_SHA:$p" > "$out/$p"
    done
  done
  echo "$out: files of commit $LIVE_SHA"
}

fetch_maps() {
  local f="$DATA/cb_2021_us_state_20m.zip"
  [ -s "$f" ] || curl -fsSL -o "$f" "$MAPS_URL"
  echo "$f"
}

mkdir -p "$DATA"
case "${1:-all}" in
  hub) fetch_hub ;;
  hub1) fetch_hub1 ;;
  ili) fetch_ili ;;
  ili-components) fetch_ili model-forecasts/component-models ;;
  live) fetch_live ;;
  maps) fetch_maps ;;
  all) fetch_hub; fetch_hub1; fetch_ili; fetch_live; fetch_maps ;;
  *) echo "usage: bash fetch_inputs.sh [hub|hub1|ili|ili-components|live|maps|all]" >&2; exit 2 ;;
esac
