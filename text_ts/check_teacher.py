"""Verify genuine multimodal/LoRA paths on one small external dataset."""
import argparse
from pathlib import Path

import torch

from .data import load
from .qwen import Teacher


def probe_origins(series,split,n=1):
    valid=[i for i in series.splits[split] if series.reports[i-1]]
    valid.sort(key=lambda i:(abs(len(series.reports[i-1])-240),int(i)))
    other=[i for i in series.splits[split] if not series.reports[i-1]]
    return sorted((valid+other)[:n])


def check(series,engine):
    i=probe_origins(series,"train")[0]
    assert series.reports[i-1], "Choose a smoke domain with text"
    assert torch.isfinite(engine.raw(series.reports[i-1])).all()
    for route,mode in (("R1","A"),("R2","A"),("R3","A"),("R4","A"),
                       ("R3","B"),("R4","B"),("R3","structured"),("R3","trajectory")):
        row=engine.read(series,i,route,mode)
        z=row["feature"]
        assert z.shape==(series.horizon if mode=="trajectory" else engine.width,) and z.isfinite().all()
        print("teacher",route,mode,list(z.shape),row.get("output","prefill"),flush=True)
    engine.install_lora()
    for route in ("R3","R4"):
        engine.adapters.zero_grad(set_to_none=True)
        z=engine.read(series,i,route,"A",lora=True,training=True)["feature"]
        z.square().mean().backward()
        grads=[p.grad for p in engine.adapters.parameters() if p.requires_grad and p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads) and any(g.abs().max()>0 for g in grads)
        assert not any(p.grad is not None for p in engine.net.parameters() if not p.requires_grad)
        print("teacher",route,"LoRA gradient verified",len(grads),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("csv","domain","model","cache","device"):
        cli.add_argument("--"+name,required=True)
    a=cli.parse_args()
    check(load(a.csv,a.domain),Teacher(a.model,Path(a.cache),a.device,smoke=True))
