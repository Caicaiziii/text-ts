"""Independent univariate implementation of the active SpecTF frequency path and ablations."""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Design:
    backbone: str="spectral"
    raw: str="none"
    fusion: str="attn"
    route: str="R0"
    readout: str="A"
    stats: bool=False
    lora: bool=False
    availability: bool=False

    def __post_init__(self):
        options={"backbone":("spectral","spectf_text","itransformer","tats","trajectory"),
                 "raw":("none","P","D","F"),"fusion":("attn","gate"),
                 "route":("R0","R1","R2","R3","R4"),"readout":("A","B","structured","trajectory")}
        for k,allowed in options.items():
            if getattr(self,k) not in allowed:
                raise ValueError(f"Invalid {k}={getattr(self,k)}")
        if self.lora and (self.route not in ("R3","R4") or self.readout!="A"):
            raise ValueError("LoRA requires R3/R4 input and A prefill")
        if self.availability and self.raw!="F":
            raise ValueError("Availability-only ablation requires F")
        if self.backbone in {"tats","itransformer"} and (self.raw!=("D" if self.backbone=="tats" else "none") or
                self.route!="R0" or self.stats or self.fusion!="attn"):
            raise ValueError("TaTS uses D; iTransformer only uses numeric inputs")
        if self.readout!="A" and self.route=="R0":
            raise ValueError("Specify an active teacher route")
        if self.backbone=="spectf_text" and (self.raw!="D" or self.fusion!="attn" or self.route!="R0" or self.stats):
            raise ValueError("Text-only frequency memory baseline uses direct D embeddings")
        if self.backbone=="trajectory" and (self.readout!="trajectory" or self.raw!="none" or self.stats):
            raise ValueError("Direct VoT-style trajectory requires trajectory readout alone")

    @property
    def needs_model(self):
        return (self.raw!="none" and not self.availability) or self.route!="R0"


def sinusoid(n,d):
    t=torch.arange(n).float()[:,None]
    f=torch.exp(torch.arange(0,d,2)*(-math.log(10000)/d))
    return torch.stack(((t*f).sin(),(t*f).cos()),-1).flatten(1)


def shrink(z):
    return torch.view_as_complex(F.softshrink(torch.view_as_real(z.contiguous()),.01))


class ComplexLinear(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__()
        self.real=nn.Linear(inputs,outputs)
        self.imag=nn.Linear(inputs,outputs)

    def forward(self,z):
        return torch.complex(self.real(z.real)-self.imag(z.imag),self.real(z.imag)+self.imag(z.real))


class Spectrum(nn.Module):
    def __init__(self,L,H,d):
        super().__init__()
        self.H=H
        self.embed=nn.Parameter(torch.randn(d,2)*.1)
        self.decode=nn.Parameter(torch.randn(d,2)*.1)
        self.query=ComplexLinear(d,d)
        self.key=ComplexLinear(d,d)
        self.value_real=nn.Linear(d,d)
        self.freq_map=ComplexLinear(L//2+1,H//2+1)
        self.dropout=nn.Dropout(.1)
        self.register_buffer("pos",sinusoid(L//2+1,d))

    def tokens(self,x):
        z=torch.fft.rfft(x,dim=1,norm="ortho")[:,:,None]*torch.view_as_complex(self.embed)
        return shrink(z+torch.complex(self.pos,self.pos))

    def forecast(self,z,extra=None,valid=None,text_only=False):
        memory=z if extra is None else (extra if text_only else torch.cat((z,extra),1))
        q=shrink(self.query(z))
        k=shrink(self.key(memory))
        # The pinned SpecTF implementation shares the imaginary K projection with V.
        v=shrink(torch.complex(self.value_real(memory.real)-self.key.imag(memory.imag),
                               self.value_real(memory.imag)+self.key.imag(memory.real)))
        scores=(q@k.transpose(1,2)).abs()/math.sqrt(z.shape[-1])
        if valid is not None:
            mask=valid if text_only else torch.cat((torch.ones_like(z[:,:,0].real,dtype=torch.bool),valid),1)
            if text_only:
                # Empty windows have a zero attention output and keep the numeric residual.
                scores=scores.masked_fill(~mask[:,None],-torch.inf)
                scores=torch.where(mask.any(1)[:,None,None],scores,0.)
            else:
                scores=scores.masked_fill(~mask[:,None],-torch.inf)
        weights=self.dropout(scores.softmax(-1))
        if text_only and valid is not None:
            weights=weights*valid[:,None]
        z=z*(1+weights.to(v.dtype)@v)
        dims=(1,2)
        real=(z.real-z.real.mean(dims,keepdim=True))*torch.rsqrt(z.real.var(dims,unbiased=False,keepdim=True)+1e-5)
        imag=(z.imag-z.imag.mean(dims,keepdim=True))*torch.rsqrt(z.imag.var(dims,unbiased=False,keepdim=True)+1e-5)
        future=shrink(self.freq_map(torch.complex(real,imag).transpose(1,2)).transpose(1,2))
        spectrum=shrink((future*torch.view_as_complex(self.decode)).sum(-1))
        return torch.fft.irfft(spectrum,n=self.H,dim=1,norm="ortho")


class Forecaster(nn.Module):
    def __init__(self,L,H,width,design):
        super().__init__()
        self.design=design
        d=16
        self.modules_text=nn.ModuleDict()
        self.H=H
        if design.backbone=="trajectory":
            return
        if design.backbone in {"itransformer","tats"}:
            self.input=nn.Linear(L,512)
            self.transformer=nn.TransformerEncoder(nn.TransformerEncoderLayer(512,8,2048,.1,
                                      activation="gelu",batch_first=True),2,enable_nested_tensor=False)
            self.head=nn.Linear(512,H)
            if design.backbone=="tats":
                self.modules_text["tats"]=nn.Sequential(nn.Linear(width,96),nn.ReLU(),nn.Linear(96,12),nn.ReLU(),nn.Dropout(.3))
            return
        self.numeric=Spectrum(L,H,d)
        # Create all numerical parameters before optional modules for paired seeds.
        self.register_buffer("date_pos",sinusoid(L,d))
        m=self.modules_text
        if design.raw!="none" and not design.availability:
            m["raw"]=nn.Sequential(nn.Linear(width,32),nn.ReLU(),nn.Dropout(.2),
                                   nn.Linear(32,d if design.raw=="F" else d*2))
        if design.raw=="F":
            m["coverage"]=nn.Linear(1,d,bias=False)
        trajectory=design.route!="R0" and design.readout=="trajectory"
        teacher=design.route!="R0" and not trajectory
        if teacher:
            m["teacher"]=nn.Sequential(nn.Linear(width,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,2*d))
        if trajectory:
            m["trajectory_gate"]=nn.Linear(H*2,1)
        raw_tokens={"none":0,"P":1,"D":L,"F":L//2+1}[design.raw]
        if design.fusion=="gate" and raw_tokens+int(teacher):
            flat=(raw_tokens+int(teacher))*2*d
            m["delta"]=nn.Sequential(nn.Linear(flat,32),nn.ReLU(),nn.Linear(32,H))
            m["gate"]=nn.Linear(flat+H,1)
        if design.stats:
            self.stat=nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,2*d))

    @staticmethod
    def complex_pairs(tensor):
        return torch.view_as_complex(tensor.reshape(*tensor.shape[:-1],-1,2).contiguous())

    def memories(self,raw,mask,teacher):
        c=self.design
        tokens,valid=[],[]
        if c.raw!="none":
            keep=mask.unsqueeze(-1)
            av=mask.any(1,keepdim=True)
            if c.raw=="F":
                v=self.modules_text["coverage"](keep.float())
                if not c.availability:
                    v=v+self.modules_text["raw"](raw)*keep
                z=torch.fft.rfft(v,dim=1,norm="ortho")
                flags=av.expand(-1,z.shape[1])
            elif c.raw=="P":
                pooled=(raw*keep).sum(1,keepdim=True)/keep.sum(1,keepdim=True).clamp_min(1)
                z=self.complex_pairs(self.modules_text["raw"](pooled))
                flags=av
            else:
                z=self.complex_pairs(self.modules_text["raw"](raw))+self.date_pos
                flags=mask
            tokens.append(z*flags.unsqueeze(-1))
            valid.append(flags)
        if teacher is not None and c.readout!="trajectory":
            z=self.complex_pairs(self.modules_text["teacher"](teacher))[:,None]
            tokens.append(z)
            valid.append(torch.ones(z.shape[:2],dtype=torch.bool,device=z.device))
        return (torch.cat(tokens,1),torch.cat(valid,1)) if tokens else (None,None)

    def forward(self,x,stats,raw=None,mask=None,teacher=None,numeric_only=False):
        c=self.design
        if c.backbone=="trajectory":
            return teacher
        mean=x.mean(1,keepdim=True).detach()
        sd=(x.var(1,unbiased=False,keepdim=True)+1e-5).sqrt()
        norm=(x-mean)/sd
        if c.backbone in {"itransformer","tats"}:
            channels=norm[:,None,:]
            if c.backbone=="tats" and not numeric_only:
                aux=self.modules_text["tats"](raw)*mask.unsqueeze(-1)
                channels=torch.cat((channels,aux.transpose(1,2)),1)
            return self.head(self.transformer(self.input(channels))[:,0])*sd+mean
        z=self.numeric.tokens(norm)
        if c.stats and not numeric_only:
            z=z+self.complex_pairs(self.stat(stats))[:,None]
        extra,valid=(None,None) if numeric_only else self.memories(raw,mask,teacher)
        attn=c.fusion=="attn"
        pred=self.numeric.forecast(z,extra if attn else None,valid if attn else None,
                                   text_only=c.backbone=="spectf_text" and extra is not None)
        if extra is not None and not attn:
            vec=torch.view_as_real(extra).flatten(1)
            gate=self.modules_text["gate"](torch.cat((vec,pred),1)).sigmoid()
            pred=pred+valid.any(1,keepdim=True)*gate*self.modules_text["delta"](vec)
        pred=.9*(pred*sd+mean)+.1*mean
        if c.readout=="trajectory" and teacher is not None:
            w=self.modules_text["trajectory_gate"](torch.cat((pred,teacher),1)).sigmoid()
            pred=pred+w*(teacher-pred)
        return pred
