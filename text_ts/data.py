"""Load an externally prepared MM-TSFlib CSV. Origins index the first unknown step."""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# The previously unspecified weekly window is a configurable project default.
DOMAINS = {
    "Agriculture": ("US retail broiler composite price", "months", 8, 6),
    "Climate": ("US precipitation", "months", 8, 6),
    "Economy": ("US trade balance", "months", 8, 6),
    "Energy": ("US retail gasoline price", "weeks", 24, 12),
    "Environment": ("New York daily AQI", "days", 96, 48),
    "Public_Health": ("US influenza-like illness visit percentage", "weeks", 24, 12),
    "Security": ("US FEMA grant amount", "months", 8, 6),
    "SocialGood": ("US unadjusted unemployment rate", "months", 8, 6),
    "Traffic": ("US vehicle miles traveled", "months", 8, 6),
}


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dated_report(text, cutoff, monthly):
    entries = re.split(r"(?<!\d)(\d{4}-\d{2}-\d{2}):\s*", str(text))
    if len(entries) == 1:
        return "" if monthly else str(text).strip()
    keep = []
    for date, body in zip(entries[1::2], entries[2::2]):
        stamp = pd.to_datetime(date, errors="coerce")
        body = body.strip(" ;\n")
        if pd.isna(stamp) or stamp >= cutoff or body.upper().strip(".") in {"", "NA", "N/A", "NONE", "NAN"}:
            continue
        if monthly and any(int(y) >= cutoff.year for y in re.findall(r"\b(?:19|20)\d{2}\b", body)):
            continue
        keep.append(f"{date}: {body}")
    return "\n".join(keep)


def observations(history):
    values = np.array(history, dtype=np.float64)
    steps = np.arange(len(values)) - (len(values)-1)/2
    changes = abs(np.diff(values))
    pos = changes.argmax()
    slope = (steps @ (values-values.mean())) / (steps @ steps)
    return np.array([values[0], values[-1], changes[pos], pos+1, slope, values.std()], np.float32)


@dataclass
class Series:
    domain: str
    lookback: int
    horizon: int
    dates: list
    ids: list
    raw: np.ndarray
    scaled: np.ndarray
    reports: list
    splits: dict
    center: float
    scale: float
    csv_sha: str
    protocol: str
    stats_mean: np.ndarray
    stats_sd: np.ndarray

    def window(self, origin):
        return slice(origin-self.lookback, origin)

    def example(self, origin):
        x = self.raw[self.window(origin)]
        return x, self.reports[origin-1]

    def history_batch(self, origins):
        x = np.stack([self.scaled[self.window(i)] for i in origins])
        stats = np.stack([observations(self.raw[self.window(i)]) for i in origins])
        return x, (stats-self.stats_mean)/self.stats_sd

    def target_batch(self, origins):
        return np.stack([self.scaled[i:i+self.horizon] for i in origins])

    def batch(self, origins):
        x, stats = self.history_batch(origins)
        return x, self.target_batch(origins), stats


def load(path, domain, lookback=None, horizon=None, protocol="full"):
    path = Path(path)
    _, unit, default_l, default_h = DOMAINS[domain]
    L = default_l if lookback is None else lookback
    H = default_h if horizon is None else horizon
    if L < 2 or H < 1:
        raise ValueError("history >= 2 and horizon >= 1 required")
    if protocol not in {"full", "aqi-pilot"} or (protocol == "aqi-pilot" and (domain, L, H) != ("Environment", 96, 48)):
        raise ValueError("aqi-pilot requires Environment 96→48")
    cols = ["date", "OT", "Final_Search_4"]
    if domain == "Public_Health":
        cols += ["YEAR", "WEEK"]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df.date = pd.to_datetime(df.date, format="mixed", errors="raise")
    keys = ["YEAR","WEEK"] if domain == "Public_Health" else ["date"]
    df = df.sort_values(keys, kind="stable").reset_index(drop=True)
    if df.duplicated(keys).any() or not df.date.is_monotonic_increasing:
        raise ValueError("Ambiguous time ordering")
    df.OT = pd.to_numeric(df.OT, errors="raise")
    df = df.loc[:df.OT.last_valid_index()].copy()
    if not len(df) or not np.isfinite(df.OT).all():
        raise ValueError("Missing target inside observed series")
    if protocol == "aqi-pilot":
        df = df.iloc[:int(.7*len(df))]
    n = len(df)
    cut = int(.7*n)
    last = n-int(.2*n)
    while cut < n and df.date.iloc[cut] == df.date.iloc[cut-1]:
        cut += 1
    while last < n and df.date.iloc[last] == df.date.iloc[last-1]:
        last += 1
    if protocol == "aqi-pilot":
        bounds = [L] + [int(n*r) for r in (.40,.45,.68,.79,1.)]
        splits = {name: np.linspace(a,b-H,count,dtype=int) for name,a,b,count in
                  zip(("warm","warm_val","train","val","test"),bounds,bounds[1:],(512,16,96,16,32))}
        cut = int(splits["warm"][-1])+H
    else:
        splits = {name: np.arange(max(L,a),b-H+1) for name,a,b in
                  (("train",0,cut),("val",cut,last),("test",last,n))}
        if domain=="Public_Health":
            # At a same-date boundary the preceding week's observations may not yet be public.
            dates_array=df.date.to_numpy()
            splits={k:v[dates_array[v-1]<dates_array[v]] for k,v in splits.items()}
    if min(map(len,splits.values())) < 1:
        raise ValueError("L/H too long for the chronological splits")
    values = df.OT.to_numpy(np.float32)
    fit_values = df.OT.to_numpy(np.float64)[:cut] if protocol == "aqi-pilot" else values[:cut]
    center, scale = float(fit_values.mean()), max(1e-8,float(fit_values.std()))
    dates = df.date.dt.strftime("%Y-%m-%d").tolist()
    ids = (df.YEAR.astype(str)+"-W"+df.WEEK.astype(str)).tolist() if domain == "Public_Health" else dates
    texts = df.Final_Search_4.fillna("").tolist()
    offset = {"days":pd.Timedelta(days=1),"weeks":pd.Timedelta(days=7),"months":pd.offsets.MonthBegin()}[unit]
    reports = []
    for i,(text,date) in enumerate(zip(texts,df.date)):
        cutoff = min(date+offset,df.date.iloc[i+1]) if i+1 < n else date+offset
        reports.append(str(text).strip() if protocol=="aqi-pilot" else dated_report(text,cutoff,unit=="months"))
    stats = np.stack([observations(values[i-L:i]) for i in splits["train"]])
    return Series(domain,L,H,dates,ids,values,(values-center)/scale,reports,splits,center,scale,
                  file_hash(path),protocol,stats.mean(0),stats.std(0).clip(1e-6))
