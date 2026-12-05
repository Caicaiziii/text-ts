"""Compute matched validation decisions and per-domain final comparisons."""
from statistics import mean, stdev


def metrics_by_case(records):
    return {(row["job_spec"]["domain"], row["job_spec"]["seed"]): row["metrics"] for row in records}


def rank(candidate, baselines, domains, seeds):
    actual = metrics_by_case(candidate)
    comparators = {name: metrics_by_case(values) for name, values in baselines.items()}
    rows = {}
    for domain in domains:
        pairs = [(domain, seed) for seed in seeds]
        if any(pair not in actual for pair in pairs):
            raise ValueError(f"Incomplete candidate coverage for {domain}")
        scores = [actual[pair] for pair in pairs]
        eligible = {name: mean(values[pair]["mse"] for pair in pairs)
                    for name, values in comparators.items() if all(pair in values for pair in pairs)}
        mse = mean(score["mse"] for score in scores)
        best = min(eligible, key=eligible.get) if eligible else None
        baseline_mse = eligible[best] if best else None
        rows[domain] = {"mse": mse, "mae": mean(score["mae"] for score in scores),
                        "mse_sd": stdev(score["mse"] for score in scores) if len(scores) > 1 else None,
                        "mae_sd": stdev(score["mae"] for score in scores) if len(scores) > 1 else None,
                        "best_baseline": best, "baseline_mse": baseline_mse, "baseline_scores": eligible,
                        "wins": mse < baseline_mse if baseline_mse is not None else None,
                        "relative_mse": mse / baseline_mse if baseline_mse else None,
                        "by_seed": dict(zip(map(str, seeds), scores))}
    comparable = [row for row in rows.values() if row["wins"] is not None]
    ratios = [row["relative_mse"] for row in comparable if row["relative_mse"] is not None]
    return {"wins": sum(row["wins"] for row in comparable), "coverage": len(comparable),
            "relative_mse": mean(ratios) if ratios else None, "domains": rows}


def order(score):
    return score["wins"], -(score["relative_mse"] if score["relative_mse"] is not None else float("inf"))


def screen(candidate, incumbent, tolerance):
    proposal = metrics_by_case(candidate)
    reference = metrics_by_case(incumbent)
    if proposal.keys() != reference.keys() or not proposal:
        raise ValueError("Screening requires matched validation cases")
    ratios = [proposal[k]["mse"] / max(reference[k]["mse"], 1e-12) for k in proposal]
    return {"pass": mean(ratios) <= 1 + tolerance or sum(ratio < 1 for ratio in ratios) > len(ratios) / 2,
            "relative_mse": mean(ratios), "wins": sum(ratio < 1 for ratio in ratios)}
