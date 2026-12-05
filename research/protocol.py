"""Freeze the existing full protocol and partition its private labels."""
from pathlib import Path

from .common import DATA, MMTS_REVISION, load_json, sha256, write


def prepare(settings, run):
    from text_ts.data import load

    root = run / "protocol"
    manifest = root / "manifest.json"
    if manifest.exists():
        return load_json(manifest)
    records = {}
    for domain, (relative, expected) in DATA.items():
        path = Path(settings["paths"]["data"]) / relative
        if sha256(path) != expected:
            raise ValueError(f"Dataset checksum mismatch: {domain}")
        series = load(path, domain, *settings["protocol"]["windows"].get(domain, (None, None)))
        splits = {key: value.tolist() for key, value in series.splits.items()}
        limit = splits["val"][-1] + series.horizon
        names = ("domain", "lookback", "horizon", "dates", "ids", "raw", "scaled", "reports",
                 "center", "scale", "csv_sha", "protocol", "stats_mean", "stats_sd")
        full = {key: getattr(series, key) for key in names}
        for key in ("raw", "scaled", "stats_mean", "stats_sd"):
            full[key] = full[key].tolist()
        full["splits"] = splits
        dev = {**full, "splits": {key: splits[key] for key in ("train", "val")}}
        for key in ("dates", "ids", "raw", "scaled", "reports"):
            dev[key] = full[key][:limit]
        dev_path = root / "dev" / f"{domain}.json"
        test_path = root / "private" / f"{domain}.json"
        write(dev_path, dev)
        write(test_path, full)
        records[domain] = {
            "source": expected,
            "dev": sha256(dev_path),
            "private": sha256(test_path),
            "lookback": series.lookback,
            "horizon": series.horizon,
            "windows": {key: len(origins) for key, origins in splits.items()},
        }
    references = freeze_external(settings, root, records)
    record = {"dataset": MMTS_REVISION, "domains": records, "references": references}
    write(manifest, record)
    return record


def checked_data(run, manifest, domain, split):
    name = "dev" if split == "val" else "private"
    path = run / "protocol" / name / f"{domain}.json"
    if sha256(path) != manifest["domains"][domain][name]:
        raise ValueError(f"Frozen {name} inputs changed for {domain}")
    return path


def history_case(series, origin, treatment):
    start = origin - series["lookback"]
    indices = slice(start, origin)
    if treatment == "blank":
        reports = [""] * series["lookback"]
    elif treatment == "lagged":
        # Use only older reports. The earliest case receives a blank prefix.
        reports = ([""] if start == 0 else []) + series["reports"][max(0, start - 1):origin - 1]
    else:
        reports = series["reports"][indices]
    fields = ("domain", "lookback", "horizon", "center", "scale", "csv_sha",
              "protocol", "stats_mean", "stats_sd")
    return {**{key: series[key] for key in fields}, "dates": series["dates"][indices],
            "ids": series["ids"][indices], "raw": series["raw"][indices],
            "scaled": series["scaled"][indices], "reports": reports, "splits": {}}


def score(series, split, predicted, origins=None):
    origins = series["splits"][split] if origins is None else origins
    horizon = series["horizon"]
    if len(predicted) != len(origins) or not origins:
        raise ValueError("Incomplete forecast coverage")
    import math
    squared, absolute = [], []
    for origin, row in zip(origins, predicted):
        if len(row) != horizon or any(type(x) not in (int, float) or not math.isfinite(x) for x in row):
            raise ValueError("Invalid forecast row")
        target = series["scaled"][origin:origin + horizon]
        if len(target) != horizon:
            raise ValueError("Incomplete target row")
        for p, y in zip(row, target):
            error = p - y
            squared.append(error * error)
            absolute.append(abs(error))
    mse = math.fsum(squared) / len(squared)
    mae = math.fsum(absolute) / len(absolute)
    if not math.isfinite(mse) or not math.isfinite(mae):
        raise ValueError("Non-finite score")
    return {"mse": mse, "mae": mae, "windows": len(predicted)}


def freeze_external(settings, root, records):
    """Validate optional aligned baseline forecasts without scoring test labels."""
    references = {}
    seeds = settings["search"]["seeds"] + settings["search"]["extra_seeds"]
    expected = {(domain, seed, split) for domain in DATA for seed in seeds for split in ("val", "test")}
    for label, path in settings["protocol"].get("references", {}).items():
        artifact = load_json(path)
        if (artifact["dataset"] != MMTS_REVISION or artifact["scale"] != "train-standardized"
                or not isinstance(artifact["source"], str) or not artifact["source"].strip()):
            raise ValueError(f"External baseline lacks matching protocol provenance: {label}")
        rows = artifact["forecasts"]
        keys = {(r["domain"], r["seed"], r["split"]) for r in rows}
        if keys != expected or len(keys) != len(rows):
            raise ValueError(f"External baseline has incomplete or duplicate cases: {label}")
        for domain in DATA:
            series = load_json(root / "private" / f"{domain}.json")
            for row in (value for value in rows if value["domain"] == domain):
                windows = [series["ids"][i] for i in series["splits"][row["split"]]]
                if ((row["lookback"], row["horizon"]) != (records[domain]["lookback"], records[domain]["horizon"])
                        or row["ids"] != windows or len(row["prediction"]) != len(windows)):
                    raise ValueError(f"External forecasts do not align: {label}/{domain}")
        for split in ("val", "test"):
            destination = root / f"reference-{split}" / f"{label}.json"
            write(destination, [r for r in rows if r["split"] == split])
        references[label] = {"source": artifact["source"],
                             **{split: sha256(root / f"reference-{split}" / f"{label}.json")
                                for split in ("val", "test")}}
    return references


def external_scores(run, manifest, split, seeds):
    result = {}
    if split == "test" and not (run / "final.lock.json").is_file():
        raise ValueError("A final lock is required before scoring held-out external predictions")
    series_by_domain = {}
    for name, registration in manifest.get("references", {}).items():
        path = run / "protocol" / f"reference-{split}" / f"{name}.json"
        if sha256(path) != registration[split]:
            raise ValueError(f"Frozen external predictions changed: {name}/{split}")
        result[name] = []
        for row in load_json(path):
            if row["seed"] not in seeds:
                continue
            domain = row["domain"]
            if domain not in series_by_domain:
                series_by_domain[domain] = load_json(checked_data(run, manifest, domain, split))
            series = series_by_domain[domain]
            result[name].append({"job_spec": {"domain": domain, "seed": row["seed"],
                                              "id": f"external:{name}:{domain}:{row['seed']}:{split}"},
                                 "metrics": score(series, split, row["prediction"])})
    return result
