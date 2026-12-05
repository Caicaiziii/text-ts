"""Shared paths, serialization and immutable experiment settings."""
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARIS_REVISION = "3fefd34146d3317e407aec65a5a29335de87b9ee"
SPECTF_REVISION = "85185c7b883fed7de40098d76ce6782ba1eba016"
MMTS_REVISION = "e789ce78c9bafd8e3ba0d8850f9ad2becbe83548"
CODEX_VERSION = "0.169.0"
DATA = {
    "Agriculture": ("Algriculture/US_RetailBroilerComposite_Month.csv", "5282f65522dd454b60607cf953cb5d8032238b9c02693da88c9d1a94ee5fc028"),
    "Climate": ("Climate/US_precipitation_month.csv", "bc408ff580ad498385189af99f529ab70d605f76983908f92787f494fe718353"),
    "Economy": ("Economy/US_TradeBalance_Month.csv", "14f1500baa505ad40ec9389b3038cea8ac92de6177b8337cc0990786b63e30a8"),
    "Energy": ("Energy/US_GasolinePrice_Week.csv", "b52a39670b0c082b7df3e1d518a083180b061b3d59cb8e9c32a23de37533bbdc"),
    "Environment": ("Environment/NewYork_AQI_Day.csv", "39227170fe0aa773a44643694b8eb55e1b4721949831d131c113d50b57ad3caa"),
    "Public_Health": ("Public_Health/US_FLURATIO_Week.csv", "0b0e6170e14a021f28905b6ef1840c6e0605cafb81e1aace71a912b7e2d89930"),
    "Security": ("Security/US_FEMAGrant_Month.csv", "6eae9bea431b61c8e718135b28cb086bcfc0dccb54e77994ae29805989d677e2"),
    "SocialGood": ("SocialGood/Unadj_UnemploymentRate_ALL_processed.csv", "1d75dc22b739cb657e7af0d9b5f64c23313c9065ce76b79a7cccd5f85d5f92b8"),
    "Traffic": ("Traffic/US_VMT_Month.csv", "0389d74a266626ab00e0c3ddc47d5810b58fe74d10726a50ec759df3f984e615"),
}
BASELINES = {
    "numeric-e0": {"experiment": "E0"},
    "itransformer": {"experiment": "iTransformer"},
    "tats-controlled": {"experiment": "TaTS"},
    "spectf-official": {"experiment": "SpecTF-original"},
}
MODEL_FILES = ("run.py", "data.py", "models.py", "candidate.py", "qwen.py")
EDITABLE = "text_ts/candidate.py"
CANDIDATE_EXPERIMENTS = [f"{raw}-{fusion}" for raw in "PDF" for fusion in ("Attn", "Gate")]
DESIGN_DEFAULTS = {"route": "R0", "readout": "A", "stats": False, "lora": False}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "hypothesis": {"type": "string"},
        "design": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "experiment": {"type": "string", "enum": CANDIDATE_EXPERIMENTS},
                "route": {"type": "string", "enum": ["R0", "R1", "R2", "R3", "R4"]},
                "readout": {"type": "string", "enum": ["A", "B", "structured"]},
                "stats": {"type": "boolean"},
                "lora": {"type": "boolean"},
            },
            "required": ["experiment", *DESIGN_DEFAULTS],
        },
    },
    "required": ["hypothesis", "design"],
}


def json_text(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load_json(path):
    return json.loads(read(path))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        tmp = Path(target.name)
        try:
            target.write((json_text(value) + "\n").encode())
            target.flush()
            os.fsync(target.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def positive(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return value


def read_design(value, lora_allowed):
    if not isinstance(value, dict) or set(value) != set(SCHEMA["properties"]["design"]["required"]):
        raise ValueError("Invalid candidate design fields")
    for key, field in SCHEMA["properties"]["design"]["properties"].items():
        if field["type"] == "boolean":
            if type(value[key]) is not bool:
                raise ValueError(f"{key} must be boolean")
        elif value[key] not in field["enum"]:
            raise ValueError(f"Unsupported {key}: {value[key]}")
    if value["route"] == "R0" and value["readout"] != "A":
        raise ValueError("A teacher readout requires an active route")
    if value["lora"] and (not lora_allowed or value["route"] not in ("R3", "R4") or value["readout"] != "A"):
        raise ValueError("LoRA requires an authorized search and the R3/R4 A readout")
    return value


def load_config(path):
    settings = load_json(path)
    if set(settings) != {"paths", "gpu", "protocol", "train", "search", "budget", "agent"}:
        raise ValueError("Configuration must define the seven sections from research.example.json")
    paths = settings["paths"]
    for key in ("data", "qwen", "gpt2", "spectf", "aris", "codex", "runs"):
        p = Path(os.path.expandvars(paths[key])).expanduser().resolve()
        if p == ROOT or ROOT in p.parents or p == Path("/"):
            raise ValueError(f"{key} must point outside the source checkout")
        paths[key] = str(p)
    if len(set(paths.values())) != len(paths):
        raise ValueError("Configure a separate path for each asset and the run root")
    run = Path(paths["runs"])
    for key, value in paths.items():
        asset = Path(value)
        if key != "runs" and (asset in run.parents or run in asset.parents):
            raise ValueError(f"Run root and {key} must be separate directories")
    gpu = settings["gpu"]
    if not gpu["indices"] or any(type(i) is not int or i < 0 for i in gpu["indices"]):
        raise ValueError("Specify authorized NVIDIA GPU indices")
    integer(gpu["min_free_mib"], "gpu.min_free_mib")
    integer(gpu["wait_seconds"], "gpu.wait_seconds", 0)
    protocol = settings["protocol"]
    if set(protocol["windows"]) - DATA.keys():
        raise ValueError("Unknown domain in protocol.windows")
    for domain, pair in protocol["windows"].items():
        if len(pair) != 2:
            raise ValueError(f"Expected [lookback, horizon] for {domain}")
        integer(pair[0], domain + " lookback", 2)
        integer(pair[1], domain + " horizon")
    references = protocol.setdefault("references", {})
    if not isinstance(references, dict):
        raise ValueError("protocol.references must map baseline names to aligned forecast files")
    for label, path in references.items():
        if label in BASELINES or label.startswith("selected"):
            raise ValueError(f"Reserved baseline name: {label}")
        run_id(label)
        file = Path(os.path.expandvars(path)).expanduser().resolve()
        if ROOT in file.parents or run in file.parents:
            raise ValueError("External baseline forecasts must be outside source and run directories")
        references[label] = str(file)
    search = settings["search"]
    if not search["screen_domains"] or not set(search["screen_domains"]) <= DATA.keys():
        raise ValueError("screen_domains must name MM-TSFlib domains")
    if len(set(search["screen_domains"])) != len(search["screen_domains"]):
        raise ValueError("Duplicate screening domain")
    seeds = search["seeds"]
    extra = search["extra_seeds"]
    if not isinstance(seeds, list) or not isinstance(extra, list) or not seeds:
        raise ValueError("Configure a nonempty seed list")
    if not set(seeds).isdisjoint(extra) or len(set(seeds + extra)) != len(seeds + extra):
        raise ValueError("Seeds must be unique")
    for seed in seeds + extra:
        integer(seed, "seed", 0)
    integer(search["wins_goal"], "wins_goal")
    if search["wins_goal"] > len(DATA):
        raise ValueError("wins_goal cannot exceed nine domains")
    for key in ("epochs", "batch", "micro", "patience", "screen_epochs"):
        integer(settings["train"][key], "train." + key)
    if settings["train"]["screen_epochs"] > settings["train"]["epochs"]:
        raise ValueError("screen_epochs must not exceed epochs")
    for key in ("job_timeout_seconds", "max_attempts", "search_attempts", "final_attempts", "agent_calls"):
        integer(settings["budget"][key], "budget." + key)
    for key in ("search_gpu_hours", "final_gpu_hours"):
        positive(settings["budget"][key], "budget." + key)
    for key in ("patience_rounds", "rounds"):
        integer(search[key], "search." + key)
    for key in ("screen_tolerance", "seed_recheck_margin"):
        value = search[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid search.{key}")
    if type(search["allow_lora"]) is not bool:
        raise ValueError("search.allow_lora must be boolean")
    if settings["budget"]["search_attempts"] < 3 + len(DATA) * len(seeds) * (len(BASELINES) + 1):
        raise ValueError("Search-attempt budget cannot cover the starting baselines")
    if settings["budget"]["final_attempts"] < len(DATA) * len(seeds) * (len(BASELINES) + 3):
        raise ValueError("Final-attempt budget cannot cover all locked baselines and text interventions")
    integer(settings["agent"]["timeout_seconds"], "agent.timeout_seconds")
    for value in settings["agent"].values():
        if isinstance(value, str) and "\n" in value:
            raise ValueError("Invalid agent setting")
    return settings


def run_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise ValueError("Research identifier must contain only letters, digits, dots, underscores and hyphens")
    return value
