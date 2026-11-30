"""Exercise every forecast family, the real teacher, and checkpoint reload on one dataset."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .check_teacher import probe_origins
from .data import load
from .models import Design
from .qwen import Teacher
from .report import summarize
from .run import Runner, experiment, external, fit


def cases():
    yield "E0",Design()
    yield "iTransformer",experiment("iTransformer")
    yield "TaTS-style",experiment("TaTS")
    yield "SpecTF-text",experiment("SpecTF-text")
    for raw in "PDF":
        for fusion in ("attn","gate"):
            yield raw+"-"+fusion,Design(raw=raw,fusion=fusion)
    for fusion in ("attn","gate"):
        yield "availability-"+fusion,Design(raw="F",fusion=fusion,availability=True)
        for route in ("R1","R2","R3","R4"):
            yield f"{fusion}-{route}-A",Design(raw="D",fusion=fusion,route=route)
        for route in ("R3","R4"):
            yield f"{fusion}-{route}-B",Design(raw="D",fusion=fusion,route=route,readout="B")
        yield "teacher-only-"+fusion,Design(fusion=fusion,route="R4")
    yield "TESS-style",Design(raw="D",route="R3",readout="structured")
    yield "VoT-style-alone",Design(backbone="trajectory",route="R3",readout="trajectory")
    yield "VoT-style-fused",Design(route="R3",readout="trajectory")
    yield "E0+stats",Design(stats=True)
    yield "raw+stats",Design(raw="D",stats=True)
    yield "raw+teacher+stats",Design(raw="D",route="R3",stats=True)
    for route in ("R3","R4"):
        yield "LoRA-"+route,Design(raw="D",route=route,lora=True)


def run(args):
    s=load(args.csv,args.domain)
    teacher=Teacher(args.model,args.cache,args.device,smoke=True)
    train_origin=probe_origins(s,"train")[0]
    assert s.reports[train_origin-1]
    rows={}
    kwargs=dict(epochs=1,batch=1,micro=1,smoke=True,test=True)
    for name,design in cases():
        print("START",name,flush=True)
        folder=fit(s,design,teacher,args.out,0,args.device,**kwargs)
        result=json.loads((folder/"result.json").read_text())
        assert result["scores"].keys()=={"val","test"}
        with np.load(folder/"test.npz") as rec:
            assert rec["prediction"].shape==(1,s.horizon) and np.isfinite(rec["prediction"]).all()
        if design.lora:
            state=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)["state"]["adapters"]
            assert state and all(t.isfinite().all() for t in state.values())
            assert any(t.abs().max()>0 for k,t in state.items() if k.endswith(".b.weight"))
            if design.route=="R3":
                fixed=Design(raw="D",route="R3",stats=True)
                with_fixed=fit(s,fixed,teacher,args.out,0,args.device,fixed_path=folder/"best.pt",**kwargs)
                rows["fixed-LoRA+stats"]=str(with_fixed)
        rows[name]=str(folder)
        print("PASS",name,flush=True)
    # Reload the best adapter and head via the ordinary repeat-run path.
    folder=Path(rows["LoRA-R4"])
    with np.load(folder/"test.npz") as f:
        before=f["prediction"].copy()
    fit(s,Design(raw="D",route="R4",lora=True),teacher,args.out,0,args.device,**kwargs)
    with np.load(folder/"test.npz") as f:
        np.testing.assert_array_equal(before,f["prediction"])
    validate_missing(s,teacher,args.device)
    summary,_=summarize(args.out,"test",smoke=True)
    assert len(summary)>=len(rows) and all(r["mse_ratio_e0"] is not None for r in summary)
    print("PASS reload / missing text / paired summary;",len(rows),"cases",flush=True)


def validate_missing(s,teacher,device):
    with torch.no_grad():
        for raw in "PDF":
            for fusion in ("attn","gate"):
                runner=Runner(s,Design(raw=raw,fusion=fusion),teacher,device,0)
                model=runner.model.eval()
                x=torch.randn(2,s.lookback,device=device)
                stats=torch.zeros(2,6,device=device)
                z=torch.randn(2,s.lookback,teacher.width,device=device)
                mask=torch.zeros(2,s.lookback,dtype=torch.bool,device=device)
                torch.testing.assert_close(model(x,stats,z,mask),model(x,stats,numeric_only=True),
                                           atol=1e-5,rtol=1e-5)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("csv","cache","model","out"):
        p.add_argument("--"+name,type=external,required=True)
    p.add_argument("--domain",default="Economy")
    p.add_argument("--device",default="cpu")
    run(p.parse_args())
