"""AMRx: AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation.

Modern Communication Systems (25EC2205E).
"""

from pathlib import Path
import yaml

__version__ = "0.1.0"


def _deep_merge(base: dict, update: dict) -> dict:
    """Recursively merge dictionary update into base."""
    merged = base.copy()
    for k, v in update.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(
    config_path: str | Path | None = None,
    scenario_path: str | Path | None = None,
) -> dict:
    """Load system configuration from YAML file, optionally merging a scenario.

    Parameters
    ----------
    config_path : str | Path | None
        Path to base configuration file (defaults to configs/default.yaml).
    scenario_path : str | Path | None
        Optional path to scenario configuration file (e.g. configs/scenarios/awgn.yaml).

    Returns
    -------
    cfg : dict
        Merged configuration dictionary.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent
    if config_path is None:
        config_path = repo_root / "configs" / "default.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if scenario_path is not None:
        scenario_file = Path(scenario_path)
        if not scenario_file.is_absolute():
            # Check relative to configs/scenarios
            cand1 = repo_root / "configs" / "scenarios" / scenario_file
            cand2 = repo_root / scenario_file
            if cand1.exists():
                scenario_file = cand1
            elif cand2.exists():
                scenario_file = cand2
        if not scenario_file.exists():
            raise FileNotFoundError(f"Scenario file not found: {scenario_path}")

        with open(scenario_file, "r", encoding="utf-8") as f:
            scen_cfg = yaml.safe_load(f)
        cfg = _deep_merge(cfg, scen_cfg)

    return cfg
