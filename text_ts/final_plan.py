"""Propose one final architecture using formal validation predictions only."""
import argparse
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean

from .models import Design
from .report import summarize


@dataclass(frozen=True)
class Arm(Design):
    fixed_adapter: bool = False


def priority(arm):
    # Exact validation ties: prefer fewer optional operations, then stable ordering.
    cost = sum((arm.raw != "none", arm.route != "R0", arm.route in {"R2", "R4"},
                arm.readout != "A", arm.lora or arm.fixed_adapter, arm.stats))
    return cost, json.dumps(asdict(arm), sort_keys=True)


def paired_gain(scores, pairs):
    evidence = [
        {"off": asdict(off), "on": asdict(on), "off_score": scores[off],
         "on_score": scores[on], "gain": scores[off] - scores[on]}
        for off, on in sorted(pairs, key=lambda pair: (priority(pair[0]), priority(pair[1])))
    ]
    return {"mean_gain": mean(row["gain"] for row in evidence), "pairs": evidence}


def propose(scores, fixed_ids):
    e0 = Arm()
    raw_arms = [Arm(raw=raw, fusion=fusion) for raw in "PDF" for fusion in ("attn", "gate")]
    missing = [asdict(a) for a in [e0, *raw_arms] if a not in scores]
    if missing:
        return {"status": "waiting_for_validation", "missing_baselines": missing}
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Nonfinite validation score")

    rank = lambda a: (scores[a], priority(a))
    base = min(raw_arms, key=rank)
    # Each option is a whole teacher policy (input, readout and update mode).
    # Transfer effects measured on other raw paths only when the target pair is absent.
    teachers = defaultdict(list)
    for on in scores:
        off = Arm(raw=on.raw, fusion=on.fusion)
        if (off in raw_arms and on.backbone == "spectral" and on.route != "R0"
                and on.readout != "trajectory" and not (on.stats or on.fixed_adapter or on.availability)):
            teachers[replace(on, raw=base.raw, fusion=base.fusion)].append((off, on))
    if not teachers:
        return {"status": "waiting_for_validation", "missing": "paired teacher vs raw-only runs"}
    candidate = base
    options = []
    for target, pairs in teachers.items():
        direct = [(off, on) for off, on in pairs if off == base]
        evidence = paired_gain(scores, direct or pairs)
        options.append({"target": asdict(target), "scope": "direct" if direct else "transfer", **evidence})
    options.sort(key=lambda row: (-row["mean_gain"], row["scope"] != "direct", priority(Arm(**row["target"]))))
    if options[0]["mean_gain"] > 0:
        candidate = Arm(**options[0]["target"])

    raw_removal = None
    teacher_only = replace(candidate, raw="none")
    if candidate.route != "R0" and candidate in scores and teacher_only in scores:
        raw_removal = paired_gain(scores, [(candidate, teacher_only)])
        if raw_removal["mean_gain"] > 0:
            candidate = teacher_only

    stats_pairs = []
    for on in scores:
        off = replace(on, stats=False)
        if on.backbone != "spectral" or not on.stats or on.availability or off not in scores:
            continue
        # For fixed-adapter ablations, every matched domain and seed must use
        # the same source checkpoint on both sides of the statistics switch.
        if on.fixed_adapter and (not fixed_ids.get(on) or fixed_ids[on] != fixed_ids.get(off)):
            continue
        stats_pairs.append((off, on))
    if not stats_pairs:
        return {"status": "waiting_for_validation", "missing": "matched six-statistics on/off runs"}
    direct = [(off, on) for off, on in stats_pairs if off == candidate]
    same_head = [(off, on) for off, on in stats_pairs if (off.raw, off.fusion) == (candidate.raw, candidate.fusion)]
    evidence = paired_gain(scores, direct or same_head or stats_pairs)
    evidence["scope"] = "direct" if direct else "transfer_same_raw_and_head" if same_head else "transfer_other_context"
    # A fixed-adapter result is evidence for the corresponding joint-LoRA model
    # only by transfer; if the exact fixed model wins it can itself be the incumbent.
    if evidence["mean_gain"] > 0:
        candidate = replace(candidate, stats=True)

    incumbent = min(scores, key=rank)
    reference = incumbent if incumbent != candidate else min((a for a in scores if a != candidate), key=rank)
    def describe(a):
        return {"design": asdict(a), "validation_score": scores.get(a)}
    return {
        "status": "reuse_validation" if candidate in scores else "validate_one_candidate",
        "base": describe(base), "teacher_options": options, "remove_raw": raw_removal,
        "statistics": evidence, "candidate": describe(candidate), "previous_best": describe(incumbent),
        "comparison_reference": describe(reference), "e0": describe(e0),
    }


def flags(arm):
    # Newly proposed candidates always use the ordinary single-run entry point.
    if arm.raw == "none" and arm.fusion == "attn":
        experiment = "E0"
    elif arm.raw == "none":
        experiment = "D-Gate"
    else:
        experiment = f"{arm.raw}-{arm.fusion.title()}"
    args = ["--experiment", experiment, "--route", arm.route, "--readout", arm.readout]
    if arm.raw == "none" and arm.fusion == "gate":
        args.append("--teacher-only")
    for enabled, flag in ((arm.lora, "--lora"), (arm.stats, "--stats")):
        if enabled:
            args.append(flag)
    return args


def build(root):
    root = Path(root).resolve()
    folders = defaultdict(dict)
    fixed_ids = defaultdict(dict)
    for path in sorted((root / "formal").glob("*/*/result.json")):
        record = json.loads(path.read_text())
        cfg = record["config"]
        if cfg["smoke"] or (cfg["model"] is not None and cfg["width"] != 4096):
            raise ValueError(f"Expected formal numeric or 9B run in {path.parent}")
        if "val" not in record["scores"]:
            continue
        arm = Arm(**cfg["design"], fixed_adapter=bool(cfg["fixed"]))
        key = f'{cfg["domain"]}/{cfg["protocol"]}/L{cfg["L"]}-H{cfg["H"]}/seed{cfg["seed"]}'
        folders[arm][key] = str(path.parent.relative_to(root))
        if arm.fixed_adapter:
            fixed_ids[arm][key] = cfg["fixed"]
    # Reuse the project scorer: recomputes validation MSE, checks aligned targets,
    # training budgets, and promotes only complete nine-domain/three-seed arms.
    _, macro = summarize(root, split="val", smoke=False)
    scores = {Arm(**json.loads(name)): value for value, name in macro}
    plan = propose(scores, fixed_ids)
    plan["incomplete_observed_designs"] = [asdict(a) for a in sorted(folders.keys() - scores.keys(), key=priority)]
    if "candidate" in plan:
        for field in ("previous_best", "comparison_reference", "candidate", "e0"):
            arm = Arm(**plan[field]["design"])
            plan[field]["existing_runs"] = folders.get(arm, {})
        plan["candidate"]["run_flags"] = flags(Arm(**plan["candidate"]["design"]))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Results root containing formal/")
    parser.add_argument("--save", type=Path, help="Write a new decision file after evidence is ready")
    args = parser.parse_args()
    plan = build(args.out)
    payload = json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False)
    if args.save and "candidate" in plan:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("x") as handle:
            handle.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
