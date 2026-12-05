"""Train/evaluate a prespecified design. All assets and outputs are external."""
import argparse
import dataclasses
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .candidate import build_forecaster
from .check_teacher import probe_origins
from .data import DOMAINS, file_hash, load
from .models import Design, Forecaster
from .qwen import Teacher, digest, save_pt

ROOT=Path(__file__).resolve().parents[1]


def external(path):
    path=Path(path).expanduser().resolve()
    if path==ROOT or ROOT in path.parents:
        raise ValueError(f"Use a path outside the source checkout: {path}")
    return path


def json_file(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False))
    os.replace(tmp,path)


def experiment(name,route="R0",readout="A",stats=False,lora=False,only=False,availability=False):
    shared=dict(route=route,readout=readout,stats=stats,lora=lora,availability=availability)
    if name=="E0":
        return Design(**shared)
    if name=="iTransformer":
        return Design(backbone="itransformer",**shared)
    if name=="TaTS":
        return Design(backbone="tats",raw="D",**shared)
    if name=="SpecTF-text":
        return Design(backbone="spectf_text",raw="D",**shared)
    if name=="trajectory":
        return Design(backbone="trajectory",**shared)
    raw,fusion=name.split("-")
    return Design(raw="none" if only else raw,fusion=fusion.lower(),**shared)


EXPERIMENTS=["E0","iTransformer","TaTS","SpecTF-text","trajectory"]+[r+"-"+f for r in "PDF" for f in ("Attn","Gate")]


class Runner:
    def __init__(self,series,design,teacher,device,seed,fixed=None):
        self.s=series
        self.c=design
        self.teacher=teacher
        self.device=device
        self.seed=seed
        self.fixed=fixed is not None
        torch.manual_seed(seed)
        self.model=build_forecaster(series.lookback,series.horizon,
                                    teacher.width if teacher else 1,design,Forecaster).to(device)
        self.adapters={}
        if design.lora or self.fixed:
            modules=teacher.install_lora()
            # A reused engine starts each trial with freshly initialized adapters.
            for m in modules.values():
                torch.nn.init.kaiming_uniform_(m.a.weight,a=5**.5)
                torch.nn.init.zeros_(m.b.weight)
            self.adapters={n:p for n,p in modules.named_parameters() if ".base." not in n}
            if fixed is not None:
                self.copy_adapters(fixed)
        self.raw_cache={}
        self.frozen_teacher_cache={}

    def copy_adapters(self,state):
        if set(self.adapters)!=set(state):
            raise ValueError("Adapter state mismatch")
        with torch.no_grad():
            for name,p in self.adapters.items():
                p.copy_(state[name])

    def forecast(self,ids,warm=False):
        s,c=self.s,self.c
        x,stats=(torch.from_numpy(a).to(self.device) for a in s.history_batch(ids))
        raw=mask=teacher=None
        if c.raw!="none" and not warm:
            index=np.stack([np.arange(i-s.lookback,i) for i in ids])
            mask=torch.tensor([[bool(s.reports[j]) for j in window] for window in index],device=self.device)
            if not c.availability:
                for j in np.unique(index):
                    if j not in self.raw_cache:
                        self.raw_cache[j]=self.teacher.raw(s.reports[j])
                raw=torch.stack([torch.stack([self.raw_cache[j] for j in row]) for row in index]).to(self.device)
        if c.route!="R0" and not warm:
            vectors=[]
            for i in ids:
                if not c.lora and i in self.frozen_teacher_cache:
                    vectors.append(self.frozen_teacher_cache[i].to(self.device))
                    continue
                grad=c.lora and self.model.training and torch.is_grad_enabled()
                with torch.set_grad_enabled(grad):
                    record=self.teacher.read(s,i,c.route,c.readout,c.lora or self.fixed,grad)
                if not c.lora:
                    self.frozen_teacher_cache[i]=record["feature"].detach().cpu()
                vectors.append(record["feature"].to(self.device))
            teacher=torch.stack(vectors)
            if c.readout=="trajectory":
                teacher=(teacher-s.center)/s.scale
        pred=self.model(x,stats,raw,mask,teacher,warm)
        if pred.shape!=(len(ids),s.horizon) or not pred.isfinite().all():
            raise ValueError("Invalid forecast")
        return pred

    def predict(self,ids,warm=False):
        future=torch.from_numpy(self.s.target_batch(ids)).to(self.device)
        return self.forecast(ids,warm),future

    def state(self):
        return {"predictor":{k:p.detach().cpu().clone() for k,p in self.model.state_dict().items()},
                "adapters":{k:p.detach().cpu().clone() for k,p in self.adapters.items()}}

    def restore(self,state):
        self.model.load_state_dict(state["predictor"])
        self.copy_adapters(state["adapters"])

    @torch.no_grad()
    def score(self,indices,micro,warm=False):
        self.model.eval()
        pred,truth=[],[]
        for chunk in range(0,len(indices),micro):
            p,y=self.predict(indices[chunk:chunk+micro],warm)
            pred.extend(p.cpu().numpy())
            truth.extend(y.cpu().numpy())
        pred,truth=np.asarray(pred),np.asarray(truth)
        err=pred.astype(np.float64)-truth
        return dict(mse=float(np.mean(err**2)),mae=float(np.abs(err).mean())),pred,truth

    def phase(self,train,val,epochs,patience,batch,micro,warm=False):
        extra_ids={id(p) for p in self.model.modules_text.parameters()}
        groups=[{"params":[p for p in self.model.parameters() if id(p) not in extra_ids],"lr":.001},
                {"params":list(self.model.modules_text.parameters()),"lr":.005}]
        if self.c.lora and not warm:
            groups.append({"params":list(self.adapters.values()),"lr":2e-5})
        opt=torch.optim.Adam(groups)
        best=float("inf")
        selected=0
        history=[]
        rng=np.random.default_rng(self.seed)
        for epoch in range(1,epochs+1):
            self.model.train()
            order=rng.permutation(train)
            for k in range(0,len(order),batch):
                ids=order[k:k+batch]
                opt.zero_grad(set_to_none=True)
                for j in range(0,len(ids),micro):
                    part=ids[j:j+micro]
                    pred,y=self.predict(part,warm)
                    loss=(pred-y).square().mean()*(len(part)/len(ids))
                    if not loss.isfinite():
                        raise FloatingPointError("Nonfinite loss")
                    loss.backward()
                opt.step()
            scores,*_=self.score(val,micro,warm)
            history.append(scores)
            if scores["mse"]<best:
                best=scores["mse"]
                selected=epoch
                weights=self.state()
            if epoch-selected>=patience:
                break
        self.restore(weights)
        return selected,history


def fit(s,design,engine,out,seed,device,*,epochs=50,batch=32,micro=1,patience=20,
        smoke=False,test=False,fixed_path=None,smoke_count=1):
    if min(epochs,batch,micro,patience,smoke_count)<1:
        raise ValueError("Epochs and batch sizes must be positive")
    splits={k:np.asarray(probe_origins(s,k,smoke_count) if smoke else v,dtype=int) for k,v in s.splits.items()}
    signature=digest([s.domain,s.csv_sha,s.lookback,s.horizon,s.protocol,s.center,s.scale,
                      {k:v.tolist() for k,v in splits.items()}])
    config=dict(design=dataclasses.asdict(design),seed=seed,domain=s.domain,L=s.lookback,H=s.horizon,
                protocol=s.protocol,data=signature,source_sha=s.csv_sha,center=s.center,scale=s.scale,
                model=engine.fingerprint if engine is not None and design.needs_model else None,
                width=engine.width if engine is not None and design.needs_model else None,
                epochs=epochs,batch=batch,micro=micro,patience=patience,smoke=smoke,
                fixed=file_hash(fixed_path) if fixed_path else None,
                code={name:file_hash(Path(__file__).with_name(name)) for name in
                      ("run.py","models.py","candidate.py","qwen.py","data.py","check_teacher.py")})
    folder=external(out)/("smoke" if smoke else "formal")/s.domain/digest(config)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"run.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        checkpoint=folder/"best.pt"
        fixed=None
        if fixed_path:
            if design.lora or design.readout!="A" or design.route=="R0":
                raise ValueError("Fixed adapters require a frozen A arm")
            prior=torch.load(fixed_path,map_location="cpu",weights_only=True)
            pc=prior["config"]
            if (not pc["design"]["lora"] or pc["design"]["route"]!=design.route or
                    any(pc[k]!=config[k] for k in ("data","seed","model","smoke"))):
                raise ValueError("Fixed LoRA weights must match data, seed, model and teacher input")
            fixed=prior["state"]["adapters"]
        runner=Runner(s,design,engine,device,seed,fixed)
        if checkpoint.is_file():
            saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
            if saved["config"]!=config:
                raise ValueError("Incompatible checkpoint")
            runner.restore(saved["state"])
        else:
            started=time.monotonic()
            selected=0
            traces={}
            if design.backbone!="trajectory":
                if "warm" in splits:
                    _,traces["warm"]=runner.phase(splits["warm"],splits["warm_val"],min(16,epochs),16,batch,micro,True)
                selected,traces["fit"]=runner.phase(splits["train"],splits["val"],epochs,patience,batch,micro)
            saved=dict(state=runner.state(),config=config,epoch=selected,history=traces,
                       fit_wall_seconds=time.monotonic()-started)
            save_pt(checkpoint,saved)
        summary=dict(config=config,epoch=saved["epoch"],scores={},origins={k:v.tolist() for k,v in splits.items()},
                     fit_wall_seconds=saved.get("fit_wall_seconds"),score_seconds_per_window={},
                     trainable_predictor=sum(p.numel() for p in runner.model.parameters() if p.requires_grad),
                     trainable_lora=sum(p.numel() for p in runner.adapters.values()) if design.lora else 0,
                     empty_history_windows={k:sum(not any(s.reports[s.window(i)]) for i in v) for k,v in splits.items()})
        for split in (("val","test") if test else ("val",)):
            ids=splits[split]
            started=time.monotonic()
            scores,pred,y=runner.score(ids,micro)
            summary["score_seconds_per_window"][split]=(time.monotonic()-started)/len(ids)
            summary["scores"][split]=scores
            tmp=folder/(split+".tmp.npz")
            np.savez(tmp,origin=ids,ids=[s.ids[i] for i in ids],date=[s.dates[i] for i in ids],
                     prediction=pred,truth=y)
            os.replace(tmp,folder/(split+".npz"))
        # A validation-only invocation preserves a previously completed test record.
        path=folder/"result.json"
        if path.exists():
            previous=json.loads(path.read_text())
            summary["scores"]={**previous["scores"],**summary["scores"]}
            summary["score_seconds_per_window"]={**previous.get("score_seconds_per_window",{}),
                                                  **summary["score_seconds_per_window"]}
        json_file(path,summary)
        return folder


def stage_designs(stage,name,route,readout,stats,lora,only,availability):
    if stage=="single":
        return [experiment(name,route,readout,stats,lora,only,availability)]
    if stage=="baselines":
        return [experiment(n) for n in ("E0","iTransformer","TaTS","SpecTF-text")]
    if stage=="raw":
        return [experiment(r+"-"+f) for r in "PDF" for f in ("Attn","Gate")]
    if name not in EXPERIMENTS[-6:]:
        raise ValueError("Choose the shortlisted architecture with --experiment")
    if stage=="teacher":
        return [experiment(name)]+[experiment(name,r,m) for r in ("R3","R4") for m in ("A","B")]
    if stage=="teacher-controls":
        return [experiment(name,r,readout) for r in ("R1","R2")]+[experiment(name,"R4",readout,only=True)]
    if stage=="lora":
        return [experiment(name,r,"A",lora=adapt) for r in ("R3","R4") for adapt in (False,True)]
    if stage=="stats":
        if route=="R0":
            raise ValueError("Choose the validated teacher input for the 2x2")
        return [experiment(name,r,readout if r!="R0" else "A",stats=use) for r in ("R0",route)
                for use in (False,True)]+[Design(),Design(stats=True)]
    if stage=="extensions":
        if route=="R0":
            raise ValueError("Select the teacher input for the extensions")
        return [experiment(name,route,"structured"),experiment("trajectory",route,"trajectory"),
                experiment("E0",route,"trajectory")]
    raise ValueError(stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",required=True,type=external)
    p.add_argument("--domain",required=True,choices=DOMAINS)
    p.add_argument("--out",required=True,type=external)
    p.add_argument("--cache",type=external)
    p.add_argument("--model",type=external)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--history",type=int)
    p.add_argument("--horizon",type=int)
    p.add_argument("--protocol",default="full",choices=("full","aqi-pilot"))
    p.add_argument("--experiment",choices=EXPERIMENTS,default="E0")
    p.add_argument("--stage",default="single",choices=("single","baselines","raw","teacher","teacher-controls","lora","stats","extensions"))
    p.add_argument("--route",default="R0",choices=("R0","R1","R2","R3","R4"))
    p.add_argument("--readout",default="A",choices=("A","B","structured","trajectory"))
    for name in ("stats","lora","teacher-only","availability","smoke","test"):
        p.add_argument("--"+name,action="store_true")
    p.add_argument("--fixed-adapter",type=external)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--micro",type=int)
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--patience",type=int,default=20)
    a=p.parse_args()
    if a.stage!="single" and any((a.stats,a.lora,a.teacher_only,a.availability)):
        p.error("Individual module switches apply to --stage single")
    if a.teacher_only and (a.route=="R0" or a.experiment not in EXPERIMENTS[-6:]):
        p.error("--teacher-only requires a shortlisted raw architecture and an active route")
    designs=stage_designs(a.stage,a.experiment,a.route,a.readout,a.stats,a.lora,a.teacher_only,a.availability)
    series=load(a.csv,a.domain,a.history,a.horizon,a.protocol)
    engine=None
    if any(d.needs_model for d in designs):
        if a.model is None or a.cache is None:
            p.error("Text experiments require --model and --cache")
        engine=Teacher(a.model,a.cache,a.device,smoke=a.smoke)
    for design in designs:
        for seed in a.seeds:
            folder=fit(series,design,engine,a.out,seed,a.device,epochs=1 if a.smoke else a.epochs,
                       batch=a.batch,micro=a.micro or 1,patience=a.patience,smoke=a.smoke,test=a.test,
                       fixed_path=a.fixed_adapter if design.route!="R0" else None)
            print(folder,flush=True)


if __name__=="__main__":
    main()
