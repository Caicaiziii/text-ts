#!/usr/bin/env bash
# Run the requested stage sequentially on externally prepared MM-TSFlib CSVs.
set -euo pipefail
: "${MMTS_DATA:?Set MMTS_DATA to the external MM-TSFlib/data directory}"
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_dir"
domains=(Agriculture Climate Economy Energy Environment Public_Health Security SocialGood Traffic)
files=(
  Algriculture/US_RetailBroilerComposite_Month.csv
  Climate/US_precipitation_month.csv
  Economy/US_TradeBalance_Month.csv
  Energy/US_GasolinePrice_Week.csv
  Environment/NewYork_AQI_Day.csv
  Public_Health/US_FLURATIO_Week.csv
  Security/US_FEMAGrant_Month.csv
  SocialGood/Unadj_UnemploymentRate_ALL_processed.csv
  Traffic/US_VMT_Month.csv
)
for file in "${files[@]}"; do
  if [[ ! -r "$MMTS_DATA/$file" ]]; then
    echo "Missing externally prepared CSV: $MMTS_DATA/$file" >&2
    exit 2
  fi
done
for i in "${!domains[@]}"; do
  python -u -m text_ts.run --csv "$MMTS_DATA/${files[i]}" --domain "${domains[i]}" "$@"
done
