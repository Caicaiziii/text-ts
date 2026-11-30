"""Compare paired runs with identical targets and splits. Validation selects the architecture."""
import argparse
from collections import defaultdict
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .data import DOMAINS


def summarize(root,split="val",smoke=False):
    groups=defaultdict(dict)
    protocol={}
    settings=set()
    language_models=set()
    partition="smoke" if smoke else "formal"
    for path in sorted((Path(root)/partition).glob("*/*/result.json")):
        record=json.loads(path.read_text())
        cfg=record["config"]
        if split not in record["scores"]:
            continue
        settings.add(json.dumps([cfg[k] for k in ("epochs","batch","micro","patience","code")],sort_keys=True))
        if cfg["model"] is not None:
            language_models.add(cfg["model"])
        key=(cfg["domain"],cfg["L"],cfg["H"],cfg["protocol"],cfg["seed"])
        with np.load(path.with_name(split+".npz"),allow_pickle=False) as arr:
            truth=arr["truth"]
            ids=arr["ids"]
            error=arr["prediction"].astype(float)-truth
            metrics=np.array([np.square(error).mean(),np.abs(error).mean()])
        if key in protocol:
            ref=protocol[key]
            if ref[0]!=cfg["data"] or not np.array_equal(ref[1],ids) or not np.array_equal(ref[2],truth):
                raise ValueError(f"Unpaired data for {key}")
        else:
            protocol[key]=(cfg["data"],ids,truth)
        design=dict(cfg["design"])
        design["fixed_adapter"]=cfg["fixed"] is not None
        name=json.dumps(design,sort_keys=True,separators=(",",":"))
        if key in groups[name]:
            raise ValueError(f"Multiple runs for {key} and {name}; select one protocol/run root")
        groups[name][key]=metrics
    if len(settings)>1 or len(language_models)>1:
        raise ValueError("Use one training budget, code revision and language-model snapshot per comparison root")
    from .models import Design
    from dataclasses import asdict
    base=json.dumps({**asdict(Design()),"fixed_adapter":False},sort_keys=True,separators=(",",":"))
    refs=groups.get(base,{})
    rows=[]
    macro=[]
    for name,samples in groups.items():
        domains=defaultdict(list)
        for key,metrics in samples.items():
            domains[key[:-1]].append((key,metrics))
        ratios=defaultdict(list)
        for (domain,L,H,protocol_name),runs in sorted(domains.items()):
            values=np.stack([m for k,m in runs])
            sd=values.std(0,ddof=1) if len(values)>1 else (None,None)
            matched=all(k in refs for k,m in runs)
            delta=np.mean([m-refs[k] for k,m in runs],axis=0) if matched else (None,None)
            ratio=None
            if matched and all(refs[k][0]>0 for k,m in runs):
                ratio=float(np.mean([m[0]/refs[k][0] for k,m in runs]))
                if {k[-1] for k,m in runs}=={0,1,2}:
                    ratios[domain].append(ratio)
            rows.append(dict(design=name,domain=domain,L=L,H=H,protocol=protocol_name,
                       seeds=",".join(str(k[-1]) for k,m in sorted(runs,key=lambda pair:pair[0])),
                       mse=values[:,0].mean(),mae=values[:,1].mean(),mse_sd=sd[0],mae_sd=sd[1],
                       paired_mse_minus_e0=delta[0],paired_mae_minus_e0=delta[1],mse_ratio_e0=ratio))
        if (set(ratios)==set(DOMAINS) and samples.keys()==refs.keys() and
                all({k[-1] for k,m in runs}=={0,1,2} for runs in domains.values())):
            macro.append((float(np.mean([np.mean(v) for v in ratios.values()])),name))
    return rows,sorted(macro)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True)
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    rows,macro=summarize(a.out,a.split,a.smoke)
    if not rows:
        p.error("No matching results")
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    if a.split=="val":
        print(json.dumps({"complete_nine_domain_scores":macro}),file=sys.stderr)


if __name__=="__main__":
    main()
