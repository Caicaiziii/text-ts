# MM-TSFlib text gain

Develop one text-enhanced forecast architecture for the nine configured domains.
Target lower test MSE than the strongest comparable baseline on at least six
domains. The primary metric is MSE, with MAE and equal-domain error ratios
reported alongside it. Validation alone drives research decisions.

Investigate how text is represented and how the numeric history conditions its
use. Reuse frozen representations where possible. The native search covers
P/D/F representations, attention/gating, teacher routes and optional LoRA.
Architecture changes go in `text_ts/candidate.py`. The candidate must accept the
provided historical features per example. Test-time input interventions and
a pure time-series baseline reveal dependence on text. Protocol, baseline code,
and metric implementation are fixed by the runner config and source revision.
