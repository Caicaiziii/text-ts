"""Pair two named configurations by dataset, horizon and seed (including a future locked combination)."""
import argparse
import json
from pathlib import Path

import numpy as np


def read_results(paths,split):
    rows={}
    families=set()
    for item in paths:
        folder=Path(item)
        record=json.loads((folder/"result.json").read_text())
        c=record["config"]
        if split not in record["scores"]:
            raise ValueError(f"Run has no {split} predictions: {folder}")
        families.add(json.dumps([c["design"],bool(c["fixed"])],sort_keys=True))
        key=c["domain"],c["protocol"],c["L"],c["H"],c["seed"]
        if key in rows:
            raise ValueError(f"Duplicate run {key}")
        with np.load(folder/(split+".npz"),allow_pickle=False) as f:
            rows[key]=(c,f["ids"],f["truth"],f["prediction"])
    if len(families)!=1:
        raise ValueError("Each side must represent exactly one architecture")
    return rows


def compare(candidate,reference,split):
    left,right=(read_results(paths,split) for paths in (candidate,reference))
    if left.keys()!=right.keys():
        raise ValueError("Different domains, protocols, L/H or seeds")
    rows=[]
    for key in sorted(left):
        c,ids,y,p=left[key]
        r,other,y2,p2=right[key]
        if any(c[k]!=r[k] for k in ("data","smoke","batch","micro","epochs","patience","code")):
            raise ValueError(f"Unequal data, implementation or training budget: {key}")
        if c["model"] and r["model"] and c["model"]!=r["model"]:
            raise ValueError("Language-model fingerprints differ")
        np.testing.assert_array_equal(ids,other)
        np.testing.assert_array_equal(y,y2)
        e=p.astype(float)-y
        ref=p2.astype(float)-y
        rows.append(dict(domain=key[0],protocol=key[1],L=key[2],H=key[3],seed=key[4],
                         delta_mse=float(np.mean(e**2-ref**2)),delta_mae=float(np.mean(abs(e)-abs(ref)))))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",nargs="+",required=True)
    p.add_argument("--reference",nargs="+",required=True)
    p.add_argument("--split",choices=("val","test"),default="val")
    a=p.parse_args()
    print(json.dumps(compare(a.candidate,a.reference,a.split),indent=2))
