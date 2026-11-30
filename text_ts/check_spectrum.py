"""Optional numerical parity check against an external pinned SpecTF source checkout."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from .data import file_hash, load
from .models import Design, Forecaster


def check(source,csv,domain):
    sys.path.insert(0,str(Path(source).resolve()))
    from models.SpecTF import FreqModelHistPred
    s=load(csv,domain)
    L,H=s.lookback,s.horizon
    cfg=SimpleNamespace(task_name="long_term_forecast",seq_len=L,pred_len=H,llm_emb_size=768,
            embed="timeF",freq="m",dropout=.1,text_dropout=.2,text_emb=32,mm_emb_size=16,
            mm_hidden_size=16,n_ts_features=1,channel_independence=False,proj_per_freq=True,
            freq_cut_off_rate=1,only_text_input=False,fuse_history=True,use_product=True,sum_fusion=False)
    torch.manual_seed(0)
    original=FreqModelHistPred(cfg).eval()
    model=Forecaster(L,H,1,Design()).eval()
    numeric=model.numeric
    layer=original.freq_attn_layer
    with torch.no_grad():
        numeric.embed.copy_(torch.stack([original.embedding_real.flatten(),original.embedding_imag.flatten()],-1))
        numeric.decode.copy_(torch.stack([original.embedding_real_dec.flatten(),original.embedding_imag_dec.flatten()],-1))
        for new,old in ((numeric.query.real,layer.query_projection_real),(numeric.query.imag,layer.query_projection_imag),
                        (numeric.key.real,layer.key_projection_real),(numeric.key.imag,layer.key_projection_imag),
                        (numeric.value_real,layer.value_projection_real),(numeric.freq_map.real,original.freq_upsampler_real),
                        (numeric.freq_map.imag,original.freq_upsampler_imag)):
            new.load_state_dict(old.state_dict())
        x=torch.from_numpy(s.batch(s.splits["train"][:4])[0])
        dummy=torch.zeros(len(x),1,L,L//2+1,16,dtype=torch.complex64)
        # Replace external K/V with the exact numerical Q at the original attention boundary.
        handle=layer.register_forward_pre_hook(lambda _,args:(args[0],args[0],args[0],None))
        try:
            ref=.9*original(x.unsqueeze(-1),None,text_embeddings=dummy).squeeze(-1)+.1*x.mean(1,keepdim=True)
        finally:
            handle.remove()
        candidate=model(x,torch.zeros(len(x),6))
        torch.testing.assert_close(candidate,ref,rtol=2e-5,atol=2e-6)
        print("E0 parity max abs error",float((candidate-ref).abs().max()),"source_sha",file_hash(Path(source)/"models/SpecTF.py"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","csv","domain"):
        p.add_argument("--"+name,required=True)
    a=p.parse_args()
    check(a.source,a.csv,a.domain)
