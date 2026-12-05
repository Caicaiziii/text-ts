"""Pinned upstream SpecTF forecast modules on the frozen MM-TSFlib protocol."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import GPT2Config, GPT2Model, GPT2Tokenizer

from text_ts.data import DOMAINS
from text_ts.qwen import digest, save_pt
from text_ts.run import Runner


class GPT2Features:
    def __init__(self, device, snapshot, cache):
        self.device = device
        self.cache = cache / "gpt2-six-layer-mean"
        self.tokenizer = GPT2Tokenizer.from_pretrained(snapshot, local_files_only=True)
        cfg = GPT2Config.from_pretrained(snapshot, local_files_only=True, n_layer=6)
        self.model = GPT2Model.from_pretrained(snapshot, config=cfg, local_files_only=True).to(device).eval()

    @torch.no_grad()
    def raw(self, text):
        text = text.strip() or "No information available"
        path = self.cache / (digest(text) + ".pt")
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True)
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        vector = self.model(**encoded, use_cache=False).last_hidden_state[0].mean(0).cpu()
        save_pt(path, vector)
        return vector


class OfficialForecast(nn.Module):
    def __init__(self, lookback, horizon, freq):
        super().__init__()
        from models.SpecTF import FreqModelHistPred, TextEncoder

        self.cfg = SimpleNamespace(task_name="long_term_forecast", seq_len=lookback, pred_len=horizon,
            llm_emb_size=768, embed="timeF", freq=freq, dropout=.1, text_dropout=.2, text_emb=32,
            mm_emb_size=16, mm_hidden_size=16, n_ts_features=1, channel_independence=False,
            proj_per_freq=True, freq_cut_off_rate=1, only_text_input=False, fuse_history=True,
            use_product=True, sum_fusion=False)
        self.modules_text = nn.ModuleDict({"encoder": TextEncoder(self.cfg)})
        self.forecaster = FreqModelHistPred(self.cfg)

    def forward(self, x, calendar, text):
        encoded = self.modules_text["encoder"](text, calendar)
        forecast = self.forecaster(x.unsqueeze(-1), calendar, text_embeddings=encoded).squeeze(-1)
        return .9 * forecast + .1 * x.mean(1, keepdim=True)


class OfficialRunner(Runner):
    def __init__(self, series, device, seed, cache):
        self.s, self.device, self.seed = series, device, seed
        self.teacher = GPT2Features(device, Path("/gpt2"), cache)
        self.adapters = {}
        self.raw_cache = {}
        self.frozen_teacher_cache = {}
        self.c = SimpleNamespace(lora=False)
        self.freq = {"days": "d", "weeks": "w", "months": "m"}[DOMAINS[series.domain][1]]
        torch.manual_seed(seed)
        self.model = OfficialForecast(series.lookback, series.horizon, self.freq).to(device)

    def forecast(self, ids, warm=False):
        from utils.timefeatures import time_features

        series = self.s
        index = np.stack([np.arange(i - series.lookback, i) for i in ids])
        for i in np.unique(index):
            if i not in self.raw_cache:
                self.raw_cache[i] = self.teacher.raw(series.reports[i])
        text = torch.stack([torch.stack([self.raw_cache[i] for i in row]) for row in index]).to(self.device)
        freq = {"d": "D", "w": "W", "m": "ME"}[self.freq]
        dates = pd.DatetimeIndex(series.dates)
        calendar = torch.from_numpy(time_features(dates, freq=freq).T.copy()).float().to(self.device)
        history, _ = series.history_batch(ids)
        return self.model(torch.from_numpy(history).to(self.device), calendar[torch.as_tensor(index, device=self.device)], text)
