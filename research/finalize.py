"""Seal the selected validation jobs and complete the held-out report."""
import subprocess

from .common import DATA, fingerprint, load_json, sha256, write
from .protocol import external_scores
from .ranking import rank


def seal(queue, incumbent, references, stop):
    run = queue.run
    path = run / "final.lock.json"
    if path.is_file():
        return load_json(path)
    entries = []
    for label, results in {"selected": incumbent["records"], **references}.items():
        for row in results:
            if "checkpoint" not in row:
                continue
            job = row["job_spec"]
            cp = queue.folder(job) / "worker/checkpoint.pt"
            digest = sha256(cp)
            if digest != row["checkpoint"]:
                raise ValueError(f"Changed checkpoint for {job['id']}")
            entries.append({"label": label, "job": job, "checkpoint_hash": digest})
    record = {"candidate": incumbent["candidate"], "validation": incumbent["score"],
              "seeds": queue.settings["search"]["seeds"], "stop": stop,
              "protocol": fingerprint(queue.protocol), "assets": queue.assets_id,
              "entries": entries}
    write(path, {**record, "seal": fingerprint(record)})
    return load_json(path)


def finalize(queue, locked):
    body = {key: value for key, value in locked.items() if key != "seal"}
    if (fingerprint(body) != locked["seal"] or body["protocol"] != fingerprint(queue.protocol)
            or body["assets"] != queue.assets_id):
        raise ValueError("Final lock verification failed")
    results = {}
    manifest = queue.run / "final" / "report.json"
    if manifest.is_file():
        report = load_json(manifest)
        if report["seal"] != locked["seal"]:
            raise ValueError("Final report belongs to a different lock")
        publish(queue, locked, report)
        queue.state.set("phase", "complete")
        return report
    queue.state.set("phase", "final")
    for row in locked["entries"]:
        original = row["job"]
        cp = queue.folder(original) / "worker/checkpoint.pt"
        if sha256(cp) != row["checkpoint_hash"]:
            raise ValueError(f"Locked weights changed: {original['id']}")
        treatments = ("real", "blank", "lagged") if row["label"] == "selected" else ("real",)
        for treatment in treatments:
            result = queue.submit(queue.job(
                original, original["domain"], original["seed"], "test",
                source_job=original["id"], checkpoint_hash=row["checkpoint_hash"], treatment=treatment),
                checkpoint=str(cp))
            label = row["label"] if treatment == "real" else f"selected-{treatment}"
            results.setdefault(label, []).append(result)
    results.update(external_scores(queue.run, queue.protocol, "test", locked["seeds"]))
    base = {key: value for key, value in results.items() if not key.startswith("selected")}
    comparison = rank(results["selected"], base, DATA, locked["seeds"])
    goal = queue.settings["search"]["wins_goal"]
    report = {"seal": locked["seal"], "candidate": locked["candidate"], "selection": locked["validation"],
              "target_domains": goal, "target_met": comparison["coverage"] == len(DATA) and comparison["wins"] >= goal,
              "comparison": comparison, "baseline_labels": list(base),
              "baseline_metrics": {name: rank(rows, {"e0": base["numeric-e0"]}, DATA, locked["seeds"])
                                   for name, rows in base.items()},
              "external_references": queue.protocol.get("references", {}),
              "text_interventions": {
                  name: rank(results[name], {"selected": results["selected"]}, DATA, locked["seeds"])
                  for name in ("selected-blank", "selected-lagged")},
              "test_jobs": {label: [row["job_spec"]["id"] for row in rows] for label, rows in results.items()},
              "budget": {name: dict(zip(("attempts", "gpu_seconds"), queue.state.spent(name)))
                         for name in ("search", "final")},
              "stop": locked["stop"]}
    write(manifest, report)
    publish(queue, locked, report)
    queue.state.set("phase", "complete")
    return report


def publish(queue, locked, report):
    final = queue.run / "final"
    candidate = locked["candidate"]
    comparison = report["comparison"]
    lines = ["# MM-TSFlib held-out results", "", f"Code: `{candidate['commit']}`",
             f"Comparable wins: **{comparison['wins']}/{len(DATA)}**",
             f"Target met against the registered baselines: **{report['target_met']}**", "",
             "| Domain | MSE | MAE | MSE SD | Best registered baseline | Baseline MSE | Win |",
             "| --- | ---: | ---: | ---: | --- | ---: | --- |"]
    for name, row in comparison["domains"].items():
        sd = f"{row['mse_sd']:.6f}" if row["mse_sd"] is not None else "—"
        ref = f"{row['baseline_mse']:.6f}" if row["baseline_mse"] is not None else "—"
        lines.append(f"| {name} | {row['mse']:.6f} | {row['mae']:.6f} | {sd} | {row['best_baseline']} | {ref} | {row['wins']} |")
    lines += ["", "The blank and one-step-lagged text interventions reuse the selected weights. "
              "Their per-domain scores, seed records and job IDs are in report.json.", "",
              "Comparisons are limited to the registered models on the frozen full protocol."]
    (final / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (final / "Research-Wiki.md").write_text(
        "# Research history\n\n" + "\n".join(
            f"- **{event['kind']}** {event.get('hypothesis') or event.get('id') or event.get('reason', '')}"
            for event in queue.state.events()) + "\n", encoding="utf-8")
    repo = queue.run / "repository"
    archive = final / "selected-source.tar.gz"
    if not archive.exists():
        temporary = final / "selected-source.tar.gz.part"
        subprocess.run(["git", "-C", str(repo), "archive", "--format=tar.gz", "--prefix=text-ts/",
                        f"--output={temporary}", candidate["commit"]], check=True)
        temporary.replace(archive)
