"""Resume-safe orchestration of baseline, proposal, promotion and final scoring."""
import subprocess

from .agent import propose
from .common import BASELINES, DATA, DESIGN_DEFAULTS, EDITABLE, fingerprint, load_json, sha256, write
from .finalize import finalize, seal
from .protocol import external_scores
from .queue import BudgetEnded, JobFailed
from .ranking import order, rank, screen
from .repository import snapshot


class Controller:
    def __init__(self, queue, base, proposer=propose):
        self.queue = queue
        self.run = queue.run
        self.settings = queue.settings
        self.state = queue.state
        self.search = self.settings["search"]
        self.seeds = self.search["seeds"]
        self.proposer = proposer
        self.baselines = {name: {"id": name, "commit": base, "design": design}
                          for name, design in BASELINES.items()}
        self.starter = {"id": "starter", "commit": base, "design": {"experiment": "D-Gate", **DESIGN_DEFAULTS},
                        "hypothesis": "Use dated raw reports through a conditional gate."}

    def batch(self, candidate, domains, seeds, phase="confirm"):
        return [self.queue.submit(self.queue.job(candidate, domain, seed, phase))
                for domain in domains for seed in seeds]

    def smoke(self, candidate=None):
        first = ["Economy"]
        candidates = [candidate] if candidate else [self.baselines["numeric-e0"],
                                                     self.baselines["spectf-official"], self.starter]
        return [self.batch(item, first, self.seeds[:1], "smoke")[0] for item in candidates]

    def references(self, seeds):
        return {**{name: self.batch(item, DATA, seeds) for name, item in self.baselines.items()},
                **external_scores(self.run, self.queue.protocol, "val", seeds)}

    def run_search(self):
        lock = self.run / "final.lock.json"
        if lock.exists():
            return finalize(self.queue, load_json(lock))
        self.state.set("phase", "search")
        self.smoke()
        references = self.references(self.seeds)
        progress = self.state.get("progress")
        if not progress:
            initial = self.batch(self.starter, DATA, self.seeds)
            incumbent = {"candidate": self.starter, "records": initial,
                         "score": rank(initial, references, DATA, self.seeds)}
            progress = {"incumbent": incumbent, "round": 0, "stale": 0, "seen": []}
            self.state.set("progress", progress)
        stop = "round limit"
        while progress["round"] < self.search["rounds"]:
            if progress["stale"] >= self.search["patience_rounds"]:
                stop = "validation plateau"
                break
            try:
                action = self.iterate(progress, references)
            except BudgetEnded as exc:
                stop = str(exc)
                break
            progress["round"] += 1
            if action and action["promoted"]:
                progress["incumbent"] = action["candidate"]
                progress["stale"] = 0
            else:
                progress["stale"] += 1
            if action:
                progress["seen"].append(action["id"])
            self.state.set("progress", progress)
            self.leaderboard(progress, references)
        self.leaderboard(progress, references)
        locked = seal(self.queue, progress["incumbent"], references, stop)
        self.state.event("search-ended", {"reason": stop, "seal": locked["seal"]})
        self.state.set("phase", "final")
        return finalize(self.queue, locked)

    def leaderboard(self, progress, references):
        write(self.run / "validation.json", {"round": progress["round"],
              "incumbent": progress["incumbent"]["candidate"], "score": progress["incumbent"]["score"],
              "baselines": {name: rank(rows, {"e0": references["numeric-e0"]}, DATA, self.seeds)
                            for name, rows in references.items()},
              "history": self.state.events()})

    def iterate(self, progress, references):
        n = progress["round"] + 1
        incumbent = progress["incumbent"]
        parent = incumbent["candidate"]
        attempts = self.state.get("agent_calls", 0)
        saved = self.run / "agent" / f"round-{n}" / "candidate.json"
        if not saved.exists():
            if attempts >= self.settings["budget"]["agent_calls"]:
                raise BudgetEnded("Agent call budget exhausted")
            self.state.set("agent_calls", attempts + 1)
        evidence = {"goal": self.search["wins_goal"], "parent": parent, "validation": incumbent["score"],
                    "strong_baselines": list(references),
                    "budget_spent": self.state.spent("search"),
                    "budget_limit": {key: self.settings["budget"][key] for key in
                                     ("search_attempts", "search_gpu_hours", "agent_calls")},
                    "recent": self.state.events()[-12:]}
        try:
            candidate = self.proposer(self.settings, self.run, parent, n, evidence)
        except (ValueError, subprocess.SubprocessError) as exc:
            self.state.event("proposal-failed", {"round": n, "reason": str(exc)[:250]})
            return None
        identity = fingerprint([sha256(snapshot(self.run, candidate["commit"]) / EDITABLE),
                                candidate["design"]])
        candidate["id"] = identity
        parent_id = fingerprint([sha256(snapshot(self.run, parent["commit"]) / EDITABLE), parent["design"]])
        if identity == parent_id or identity in progress["seen"]:
            self.state.event("duplicate", {"round": n, "id": identity, "hypothesis": candidate["hypothesis"]})
            return {"id": identity, "promoted": False}
        self.state.event("candidate", {"round": n, **candidate})
        try:
            self.smoke(candidate)
            domains = self.search["screen_domains"]
            previous = self.batch(parent, domains, self.seeds[:1], "screen")
            small = self.batch(candidate, domains, self.seeds[:1], "screen")
            gate = screen(small, previous, self.search["screen_tolerance"])
            if not gate["pass"]:
                self.state.event("screen-rejected", {"round": n, "id": identity, "score": gate})
                return {"id": identity, "promoted": False}
            tested = self.batch(candidate, DATA, self.seeds)
            score = rank(tested, references, DATA, self.seeds)
            promoted = order(score) > order(incumbent["score"])
            recheck = None
            if promoted and self.near_tie(score, incumbent["score"]):
                extra = self.search["extra_seeds"]
                confirm_seeds = self.seeds + extra
                combined = {name: references[name] + rows for name, rows in self.references(extra).items()}
                challenger = rank(tested + self.batch(candidate, DATA, extra), combined, DATA, confirm_seeds)
                existing = rank(incumbent["records"] + self.batch(parent, DATA, extra),
                                combined, DATA, confirm_seeds)
                recheck = {"candidate": challenger, "incumbent": existing}
                promoted = order(challenger) > order(existing)
        except JobFailed as exc:
            self.state.event("experiment-failed", {"round": n, "id": identity, "reason": str(exc)[:350]})
            return {"id": identity, "promoted": False}
        self.state.event("promoted" if promoted else "retained-incumbent",
                         {"round": n, "id": identity, "hypothesis": candidate["hypothesis"],
                          "score": score, "seed_recheck": recheck})
        return {"id": identity, "promoted": promoted,
                "candidate": {"candidate": candidate, "records": tested, "score": score}}

    def near_tie(self, challenger, incumbent):
        if not self.search["extra_seeds"] or challenger["wins"] != incumbent["wins"]:
            return False
        left, right = challenger["relative_mse"], incumbent["relative_mse"]
        return left is not None and right is not None and abs(left - right) <= self.search["seed_recheck_margin"]
