from __future__ import annotations

import re
from pathlib import Path


def local_model_path(model_path: str | Path) -> Path:
    directory = Path(model_path).expanduser().resolve()
    if not directory.is_dir() or not (directory / "config.json").is_file():
        raise ValueError("provide an existing local model directory with config.json")
    return directory


def _prefill_options(execution: str | None, *, compact_prefill: bool, causal_blocks: bool) -> dict[str, bool]:
    options = {}
    for name, value in (("compact_prefill", compact_prefill), ("causal_blocks", causal_blocks)):
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
        if value:
            if execution != "buffered_cpu_graph":
                raise ValueError(f"{name} requires buffered_cpu_graph execution")
            options[name] = True
    return options


def supra_config(model_path: str | Path, device: str = "cpu", *, native_rms_norm: bool = False,
                 policy: str = "fixed", lookup_costs: dict | None = None, execution: str | None = None,
                 compact_prefill: bool = False, causal_blocks: bool = False) -> dict:
    """Build a local Supra-50M preset. Explicit backends and priced lookup use eager attention.

    On buffered_cpu_graph, compact_prefill keeps only the last prompt query in the final layer.
    Enable causal_blocks to skip future keys in long prompts with paired query heads.
    """
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", device):
        raise ValueError("Supra presets support cpu or cuda")
    cpu_graph = execution in ("cpu_graph", "buffered_cpu_graph")
    if not cpu_graph and execution not in (None, "eager"):
        raise ValueError("execution must be eager, cpu_graph or buffered_cpu_graph")
    if cpu_graph and device != "cpu":
        raise ValueError("CPU graph requires device=cpu")
    prefill = _prefill_options(execution, compact_prefill=compact_prefill, causal_blocks=causal_blocks)
    if type(native_rms_norm) is not bool:
        raise ValueError("native_rms_norm must be a boolean")
    if policy not in ("fixed", "time", "cost_table", "adaptive_lookup"):
        raise ValueError("policy must be fixed, time, cost_table or adaptive_lookup")
    if lookup_costs is not None and policy != "adaptive_lookup":
        raise ValueError("lookup costs require the adaptive_lookup policy")
    directory = local_model_path(model_path)
    config = {
        "threads": 1,
        "mode": "exact",
        "verifier": "block",
        "target": {
            "model": str(directory), "device": device, "precision": "fp32",
            "attn_implementation": "sdpa" if device == "cpu" and execution is None else "eager",
            "local_files_only": True, "trust_remote_code": False, "record_hidden": False,
            **({"native_rms_norm": True} if native_rms_norm else {}),
            **prefill,
        },
        "lanes": {"ngram": {"max_ngram": 4, "min_ngram": 1}},
        "decode": {"max_new_tokens": 32, "draft_len": 4},
    }
    if cpu_graph:
        config["target"]["execution"] = execution
    if policy == "adaptive_lookup":
        from dart.drafters.adaptive_lookup import lookup_cost_tables

        tables = lookup_cost_tables(lookup_costs)
        config["lanes"] = {"adaptive_lookup": tables}
        config["target"]["attn_implementation"] = "eager"
        config["verifier"] = "tree"
        config["decode"].update(draft_len=max(8, max(tables["block_costs"]) - 1), max_tree_nodes=15)
    elif policy != "fixed":
        config["scheduler"] = {"type": policy}
    if policy == "cost_table":
        config["scheduler"].update(draft_lengths=[2, 4, 8], verifiers=["block", "tree"])
    return config
