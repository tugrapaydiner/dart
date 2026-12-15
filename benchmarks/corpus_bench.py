from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace

from benchmarks.corpus_eval import evaluate_corpus
from benchmarks.headroom import BASELINES, lookup_headroom
from benchmarks.hf_static import PersistentStaticControl
from benchmarks.profiling import profile_methods
from benchmarks.run_bench import (
    build_hf_method,
    build_target_method,
    with_hidden_recording,
)
from benchmarks.timing import measure_methods, summarize_samples
from dart.data.corpus import Prompt, encode_prompt
from dart.drafters.adaptive_lookup import AdaptiveLookupDrafter
from dart.drafters.ngram import NGramDrafter
from dart.runtime.engine import DartEngine
from dart.runtime.scheduler import SchedulerConfig
from dart.runtime.time_scheduler import TimeScheduler
from dart.runtime.types import DecodeConfig

COMPARISON_BASELINES = (*BASELINES, "hf_prompt_lookup")
STATIC_CONTROL = "hf_static_greedy"
PERSISTENT_CONTROL = "hf_persistent_static_greedy"
NORM_CONTROL = "dart_model_norm"
POLICY_CONTROLS = {
    "fixed2": (2, "block"), "fixed4": (4, "block"), "fixed8": (8, "block"),
    "tree2": (2, "tree"), "tree4": (4, "tree"), "tree8": (8, "tree"), "time4": (4, "block"),
}


def select_records(records: list[Prompt], per_workload: int) -> list[Prompt]:
    if type(per_workload) is not int or not 1 <= per_workload <= 32:
        raise ValueError("per_workload must be an integer from 1 to 32")
    selected = []
    for workload in sorted({row.workload for row in records}):
        group = sorted((row for row in records if row.workload == workload), key=lambda row: row.id)
        if len(group) < per_workload:
            raise ValueError(f"{workload}: fewer than {per_workload} prompts available")
        selected.extend(group[:per_workload])
    if not selected:
        raise ValueError("benchmark corpus must not be empty")
    return sorted(selected, key=lambda row: row.id)


def _summarize(samples: list[dict], seed: int) -> dict:
    timing = summarize_samples(samples, "hf_greedy", seed)
    baselines = [*COMPARISON_BASELINES, *(name for name in (STATIC_CONTROL, PERSISTENT_CONTROL) if name in timing),
                 *(name for name in POLICY_CONTROLS if name in timing),
                 *([NORM_CONTROL] if NORM_CONTROL in timing else [])]
    fastest = min(baselines, key=lambda name: timing[name]["mean_ms"])
    comparison = summarize_samples(samples, fastest, seed)
    result = {
        "timing": timing, "fastest_baseline": fastest,
        "vs_fastest": {name: {key: row[key] for key in ("speedup", "ci95_speedup")}
                       for name, row in comparison.items()},
    }
    if NORM_CONTROL in timing:
        ablation = summarize_samples(samples, NORM_CONTROL, seed)["dart"]
        result["norm_ablation"] = {key: ablation[key] for key in ("speedup", "ci95_speedup")}
    return result


def _policy_settings(engine: DartEngine, config: DecodeConfig) -> dict:
    if getattr(engine.target, "uses_replay_cache", False):
        raise ValueError("policy comparisons require eager execution; tree replay is unsupported")
    if config.mode != "exact" or config.full_kv_residency != "gpu":
        raise ValueError("policy comparisons require exact mode and resident target KV")
    drafter = engine.lanes.get("ngram") if engine.lanes is not None else engine.drafter
    if type(drafter) is not NGramDrafter:
        drafter = NGramDrafter()  # Controls use standard lookup when the primary has another drafter.
    ngram = {key: getattr(drafter, key) for key in ("min_ngram", "max_ngram", "tree_width", "max_scan")}
    return {name: {"draft_len": length, "verifier": verifier, "ngram": dict(ngram), "scheduler": None}
            for name, (length, verifier) in POLICY_CONTROLS.items()}


def benchmark_corpus(
    engine: DartEngine, records: list[Prompt], config: DecodeConfig | None = None, *,
    warmup: int = 2, repeats: int = 10, seed: int = 17, progress=None,
    on_timing: Callable[[dict], None] | None = None,
    lookup_tokens: int | None = None, lookup_max_ngram: int = 4,
    profile: bool = True,
    norm_control: DartEngine | None = None,
    compare_policies: bool = False,
    hf_static_capacity: int | None = None,
    hf_persistent_capacity: int | None = None,
) -> dict:
    """Compare full requests. Fixed and timed controls share the target and use their own n-gram lanes."""
    if type(warmup) is not int or type(repeats) is not int or warmup < 1 or repeats < 2:
        raise ValueError("use warmup >= 1 and repeats >= 2")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(profile) is not bool:
        raise ValueError("profile must be a boolean")
    if type(compare_policies) is not bool:
        raise ValueError("compare_policies must be a boolean")
    if compare_policies and norm_control is not None:
        raise ValueError("policy comparisons cannot use a norm control")
    target = engine.target
    if engine.verifier_name not in ("block", "tree"):
        raise ValueError("corpus benchmarking requires a block or tree verifier")
    if engine.verifier_name == "tree" and getattr(target, "uses_replay_cache", False):
        raise ValueError("the tree verifier requires eager execution")
    config = config or engine.default_decode_config or DecodeConfig()
    config.validate()
    policy_settings = _policy_settings(engine, config) if compare_policies else {}
    if norm_control is not None:
        if profile:
            raise ValueError("norm controls require profile=False; capture separate decode traces")
        if (
            engine.verifier_name != "block" or norm_control.verifier_name != "block"
            or engine.scheduler is not None or norm_control.scheduler is not None
            or type(engine.drafter) is not NGramDrafter or type(norm_control.drafter) is not NGramDrafter
            or vars(engine.drafter) != vars(norm_control.drafter)
            or target.record_hidden != norm_control.target.record_hidden
        ):
            raise ValueError("norm controls require matching fixed ngram engines and hidden-state settings")
    lookup_settings = {
        "prompt_lookup_num_tokens": config.draft_len if lookup_tokens is None else lookup_tokens,
        "max_matching_ngram_size": lookup_max_ngram,
    }
    lookup = {budget: build_hf_method(target, budget, record_hidden=False, **lookup_settings)
              for budget in {row.max_new_tokens for row in records}}
    static = {}
    static_settings = None
    if hf_static_capacity is not None:
        static = {budget: build_hf_method(target, budget, record_hidden=False, static_capacity=hf_static_capacity)
                  for budget in {row.max_new_tokens for row in records}}
        for row in records:
            prompt = encode_prompt(row, target.tokenizer, target.model.config.max_position_embeddings)
            target.validate_generation(len(prompt), row.max_new_tokens)
            if len(prompt) + row.max_new_tokens > hf_static_capacity:
                raise ValueError("prompt and output budget exceed hf_static_capacity")
        static_settings = {"capacity": hf_static_capacity, "cache_implementation": "static", "compile": False,
                           "cache_lifetime": "request", "allocation_scope": "included in request timing"}
    persistent_settings = None
    if hf_persistent_capacity is not None:
        PersistentStaticControl.validate(target, hf_persistent_capacity)
        for row in records:
            prompt = encode_prompt(row, target.tokenizer, target.model.config.max_position_embeddings)
            target.validate_generation(len(prompt), row.max_new_tokens)
            if len(prompt) + row.max_new_tokens > hf_persistent_capacity:
                raise ValueError("prompt and output budget exceed hf_persistent_capacity")
    if norm_control is not None:
        checks = evaluate_corpus(engine, records, config, reference_target=norm_control.target)
    else:
        checks = evaluate_corpus(engine, records, config)
    if progress:
        progress("Correctness checks passed; starting warm-up and repeated timing")
    prompts = [encode_prompt(row, target.tokenizer, target.model.config.max_position_embeddings) for row in records]
    keys = [tuple(prompt) for prompt in prompts]
    configs = {key: replace(config, max_new_tokens=row.max_new_tokens, prompt_kind=output["prompt_kind"])
               for key, row, output in zip(keys, records, checks["outputs"])}
    hf = {key: build_hf_method(target, row.max_new_tokens, record_hidden=False) for key, row in zip(keys, records)}
    direct = {key: build_target_method(target, row.max_new_tokens) for key, row in zip(keys, records)}
    with ExitStack() as stack:
        baseline = stack.enter_context(DartEngine(target))
        profile_engines = {"target_only": baseline, "dart": engine}
        methods = {
            "hf_greedy": lambda prompt: hf[tuple(prompt)](prompt),
            "hf_prompt_lookup": lambda prompt: lookup[configs[tuple(prompt)].max_new_tokens](prompt),
            "target_greedy": lambda prompt: direct[tuple(prompt)](prompt),
            "target_only": lambda prompt: baseline.generate(prompt, configs[tuple(prompt)]),
            "dart": lambda prompt: engine.generate(prompt, configs[tuple(prompt)]),
        }
        if static:
            methods[STATIC_CONTROL] = lambda prompt: static[configs[tuple(prompt)].max_new_tokens](prompt)
        if hf_persistent_capacity is not None:
            persistent = stack.enter_context(PersistentStaticControl(target, hf_persistent_capacity))
            methods[PERSISTENT_CONTROL] = lambda prompt: persistent.generate(prompt, configs[tuple(prompt)].max_new_tokens)
            persistent_settings = {
                "capacity": hf_persistent_capacity, "cache_implementation": "static", "compile": False,
                "cache_lifetime": "comparison", "cache_count": 1, "cache_bytes": persistent.cache_bytes,
                "preallocation_ms": persistent.setup_ms,
                "allocation_scope": "preallocation measured separately; request timing includes reset before and after generation",
                "memory_scope": "persistent cache remains resident during every method; allocator peaks include it",
            }
        for name, settings in policy_settings.items():
            drafter = NGramDrafter(**settings["ngram"])
            options = {"drafter": drafter}
            if name == "time4":
                scheduler = TimeScheduler(SchedulerConfig(available_lanes=["ngram"], draft_len=settings["draft_len"]))
                options = {"lanes": {"ngram": drafter}, "scheduler": scheduler}
                settings["scheduler"] = {
                    "type": "time", "draft_len": scheduler.config.draft_len, "ewma_alpha": scheduler.config.ewma_alpha,
                    "warmup_rounds": scheduler.warmup_rounds, "retry_interval": scheduler.retry_interval,
                    "min_time_saving": scheduler.min_time_saving,
                }
            control = stack.enter_context(DartEngine(target, verifier=settings["verifier"], owns_drafters=True, **options))
            profile_engines[name] = control
            control_configs = {key: replace(cfg, draft_len=settings["draft_len"], allowed_lanes=None)
                               for key, cfg in configs.items()}
            methods[name] = lambda prompt, control=control, configs=control_configs: control.generate(prompt, configs[tuple(prompt)])
        if norm_control is not None:
            methods[NORM_CONTROL] = lambda prompt: norm_control.generate(prompt, configs[tuple(prompt)])
        hidden_settings = {name: target.record_hidden if name in ("dart", NORM_CONTROL) or name in policy_settings else False
                           for name in methods}
        methods = {
            name: with_hidden_recording(
                norm_control.target if name == NORM_CONTROL else target, hidden_settings[name], method,
            ) for name, method in methods.items()
        }
        timing = measure_methods(
            methods, prompts, target.device, warmup=warmup, repeats=repeats, seed=seed, progress=progress,
        )
        for sample in timing["samples"]:
            if sample["output_hash"] != checks["outputs"][sample["prompt_index"]]["output_hash"]:
                raise ValueError("reference output changed between correctness and timing")
        if on_timing is not None:
            on_timing({
                "schema": "dart-corpus-timing-v1", "status": "timing_complete",
                "split": checks["split"], "selected_corpus_hash": checks["selected_corpus_hash"],
                "seed": seed, "correctness": checks, "timing": timing,
                "hf_prompt_lookup": lookup_settings,
                "hf_static_greedy": static_settings,
                "hf_persistent_static_greedy": persistent_settings,
                "profiling_requested": profile,
                "record_hidden_by_method": hidden_settings,
                "normalization_control": NORM_CONTROL if norm_control is not None else None,
                "policy_controls": policy_settings,
                "default_verifier": engine.verifier_name,
            })
        profile_report = None
        if profile:
            if progress:
                progress("Repeated timing passed; starting separate phase profiling")
            profile_report = profile_methods(methods, prompts, target, profile_engines)
    profile_samples = profile_report["samples"] if profile_report is not None else []
    for sample in [*timing["samples"], *profile_samples]:
        if sample["output_hash"] != checks["outputs"][sample["prompt_index"]]["output_hash"]:
            raise ValueError("reference output changed between correctness, timing and profiling")
    headroom = None
    if type(engine.drafter) is AdaptiveLookupDrafter and engine.verifier_name == "tree" and config.mode == "exact":
        estimates = []
        for prompt, row in zip(prompts, checks["outputs"], strict=True):
            cfg = configs[tuple(prompt)]
            max_block = getattr(target, "max_block_tokens", None)
            if max_block is not None:
                cfg = replace(cfg, draft_len=min(cfg.draft_len, max(0, max_block - 1)))
            estimate = lookup_headroom(engine.drafter, prompt, row["token_ids"], cfg, eos_token_ids=target.eos_token_ids)
            if any(estimate["policy"][field] != row[field] for field in ("rounds", "draft_tokens_proposed")):
                raise ValueError(f"{row['id']}: lookup replay disagreed with verification work")
            estimates.append({"id": row["id"], **estimate})
        headroom = {
            "scope": "estimated verification cost in lookup table units, excluding prefill and drafting",
            "minima": "independent hindsight minima for cost and calls over linear or all priced offers, including greedy",
            "per_prompt": estimates,
        }
    return {
        "schema": "dart-corpus-benchmark-v1", "split": checks["split"],
        **({"lookup_headroom": headroom} if headroom is not None else {}),
        "selected_corpus_hash": checks["selected_corpus_hash"], "seed": seed,
        "correctness": checks, "timing": timing, "profile": profile_report,
        "profiling_requested": profile,
        "hf_prompt_lookup": lookup_settings,
        "hf_static_greedy": static_settings,
        "hf_persistent_static_greedy": persistent_settings,
        "baseline_methods": [*COMPARISON_BASELINES, *([STATIC_CONTROL] if static else []),
                             *([PERSISTENT_CONTROL] if persistent_settings is not None else []),
                             *policy_settings, *([NORM_CONTROL] if norm_control is not None else [])],
        "normalization_control": NORM_CONTROL if norm_control is not None else None,
        "policy_controls": policy_settings,
        "default_verifier": engine.verifier_name,
        "lookup_scope": "native HF lookup; prompt must not end in EOS; reserve draft length minus one extra context positions",
        "timing_scope": "token ids through generation and output decoding; loading, tokenization, correctness and warm-up excluded",
        "acceptance_scope": "one separate full-output correctness pass",
        "memory_scope": ("allocator peak with two target models resident for the normalization comparison" if norm_control is not None
                         else "allocator peak with one shared target and all policy engines resident" if compare_policies
                         else "allocator peak with one shared target and both engine instances resident")
                        + ("; one persistent native cache resident during all methods" if persistent_settings is not None else ""),
        "interval_scope": "paired repeat intervals for fixed prompts; each comparison uses its observed fastest baseline",
        "record_hidden_by_method": hidden_settings,
        "summary": _summarize(timing["samples"], seed),
        "by_workload": {
            workload: _summarize([sample for sample in timing["samples"]
                                  if records[sample["prompt_index"]].workload == workload], seed)
            for workload in sorted({row.workload for row in records})
        },
        "by_budget": {
            str(budget): _summarize([sample for sample in timing["samples"]
                                    if records[sample["prompt_index"]].max_new_tokens == budget], seed)
            for budget in sorted({row.max_new_tokens for row in records})
        },
    }
