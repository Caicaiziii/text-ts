"""Decision-rule regression tests. All scores and forecast files are synthetic."""
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from text_ts.data import DOMAINS
from text_ts.final_plan import Arm, build, propose


class FinalPlanTests(unittest.TestCase):
    def setUp(self):
        self.base = Arm(raw="D", fusion="attn")
        self.donor = Arm(raw="P", fusion="gate")
        self.teacher = replace(self.donor, route="R4", readout="B")
        self.target = replace(self.base, route="R4", readout="B")
        self.scores = {Arm(): 1.0}
        self.scores.update({Arm(raw=r, fusion=f): .98 for r in "PDF" for f in ("attn", "gate")})
        self.scores.update({self.base: .94, self.teacher: .93, replace(self.base, stats=True): .92})

    def test_propose_one_unseen_combination(self):
        plan = propose(self.scores, {})
        self.assertEqual(plan["status"], "validate_one_candidate")
        self.assertEqual(plan["candidate"]["design"], asdict(replace(self.target, stats=True)))
        self.assertIsNone(plan["candidate"]["validation_score"])
        self.assertEqual(plan["teacher_options"][0]["scope"], "transfer")
        self.assertEqual(plan["statistics"]["scope"], "transfer_same_raw_and_head")
        self.assertEqual(plan["previous_best"]["validation_score"], .92)

    def test_direct_setback_takes_precedence_and_existing_runs_are_reused(self):
        self.scores[self.target] = .95
        plan = propose(self.scores, {})
        self.assertEqual(plan["status"], "reuse_validation")
        self.assertEqual(plan["candidate"]["design"], asdict(replace(self.base, stats=True)))
        self.assertNotEqual(plan["comparison_reference"], plan["previous_best"])
        self.scores.update({self.target: .90, replace(self.target, stats=True): .91})
        plan = propose(self.scores, {})
        self.assertEqual(plan["candidate"]["design"], asdict(self.target))
        self.assertEqual(plan["statistics"]["scope"], "direct")

    def test_fixed_teachers_have_to_match_within_each_pair(self):
        del self.scores[replace(self.base, stats=True)]
        fixed = replace(self.base, route="R3", fixed_adapter=True)
        on = replace(fixed, stats=True)
        self.scores.update({fixed: .90, on: .88})
        ids = {fixed: {"seed0": "checkpoint-a"}, on: {"seed0": "checkpoint-b"}}
        self.assertEqual(propose(self.scores, ids)["status"], "waiting_for_validation")

    def test_formal_inputs_only_and_no_test_prediction_reads(self):
        # Deliberately disagreeing result.json scores and unreadable test.npz:
        # the decision must use only metrics recomputed from aligned val.npz.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "smoke/unknown/run"
            bad.mkdir(parents=True)
            (bad / "result.json").write_text("invalid")
            self.assertEqual(build(root)["status"], "waiting_for_validation")
            for n, (arm, score) in enumerate(self.scores.items()):
                design = asdict(arm)
                del design["fixed_adapter"]
                for domain in DOMAINS:
                    for seed in (0, 1, 2):
                        p = root / "formal" / domain / f"{n}-{seed}"
                        p.mkdir(parents=True)
                        cfg = dict(domain=domain, seed=seed, L=8, H=1, protocol="full",
                                   design=design, fixed=None, smoke=False, model=None if n==0 else "model",
                                   width=None if n==0 else 4096, epochs=50, batch=32, micro=1,
                                   patience=20, code={"models": "version"}, data=domain)
                        (p / "result.json").write_text(json.dumps({"config": cfg, "scores": {"val": 0, "test": -5}}))
                        np.savez(p / "val.npz", ids=["window"], truth=[[0.]], prediction=[[score**.5]])
                        (p / "test.npz").write_bytes(b"invalid")
            plan = build(root)
            self.assertEqual(plan["status"], "validate_one_candidate")
            self.assertEqual(plan["candidate"]["run_flags"], ["--experiment","D-Attn","--route","R4","--readout","B","--stats"])
            self.assertEqual(len(plan["previous_best"]["existing_runs"]), 27)
            self.assertEqual(plan["candidate"]["existing_runs"], {})
            (root / "formal/Economy/1-0/result.json").unlink()
            self.assertEqual(build(root)["status"], "waiting_for_validation")


if __name__ == "__main__":
    unittest.main()
