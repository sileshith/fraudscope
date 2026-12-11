"""Small YAML loader for the reference config. No extra dependency."""
import os
from pathlib import Path

_REQUIRED = ("split", "lag_days", "capacity", "review_fee", "false_alarm_friction",
             "fraud_recovery_fraction", "logistic", "hist_gradient_boosting",
             "isolation_forest", "gnn", "demo", "serving")


def _strip_comment(line):
    quote = None
    for i, ch in enumerate(line):
        if ch in ("'", '"') and quote is None:
            quote = ch
        elif ch == quote:
            quote = None
        elif ch == "#" and quote is None:
            return line[:i].rstrip()
    return line.rstrip()


def _scalar(text):
    text = text.strip()
    if text in ("true", "True"):
        return True
    if text in ("false", "False"):
        return False
    if text in ("null", "None", "~", ""):
        return None
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_scalar(part) for part in inner.split(",")]
    try:
        if any(c in text for c in ".eE"):
            return float(text)
        return int(text)
    except ValueError:
        return text


def parse_yaml(text):
    root = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = _strip_comment(raw.strip())
        if not line or ":" not in line:
            raise ValueError(f"Unsupported YAML line: {raw!r}")
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not isinstance(parent, dict):
            raise ValueError(f"Cannot nest under {key}")
        if value == "":
            child = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _scalar(value)
    return root


def default_config_path():
    env = os.getenv("FRAUDSCOPE_CONFIG")
    if env:
        return Path(env)
    candidates = [Path.cwd() / "configs" / "config.yaml"]
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "configs" / "config.yaml")
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def load_config(path=None):
    path = Path(path) if path else default_config_path()
    if not path.is_file():
        raise FileNotFoundError(f"FraudScope config not found: {path}")
    cfg = parse_yaml(path.read_text())
    missing = [key for key in _REQUIRED if key not in cfg]
    if missing:
        raise ValueError(f"config missing {missing}")
    ends = [cfg["split"]["train_end"], cfg["split"]["calibration_end"], cfg["split"]["validation_end"]]
    if not (0 < float(ends[0]) < float(ends[1]) < float(ends[2]) < 1):
        raise ValueError("split fractions must increase inside (0, 1)")
    if not 0 < float(cfg["capacity"]) <= 1:
        raise ValueError("capacity must be in (0, 1]")
    rule = cfg["serving"]["rule"]
    if rule not in ("explicit", "validation_cost"):
        raise ValueError("serving.rule must be explicit or validation_cost")
    if not str(cfg["serving"]["model"]).strip():
        raise ValueError("serving.model is required")
    return cfg


def resolve_serving(research_winner, cfg=None):
    """Separate the served model from the research validation-cost winner."""
    cfg = cfg or load_config()
    serving = cfg["serving"]
    rule = serving["rule"]
    named = serving["model"]
    if rule == "explicit":
        served = named
        changed = False
    elif rule == "validation_cost":
        served = research_winner
        changed = research_winner != named
    else:
        raise ValueError("serving.rule must be explicit or validation_cost")
    return {"served_model": served, "serving_rule": rule, "serving_seed": int(serving["seed"]),
            "research_winner": research_winner, "serving_model_changed": changed}
