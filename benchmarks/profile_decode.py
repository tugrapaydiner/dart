from __future__ import annotations

import argparse
import cProfile
import json
import platform
import pstats
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
import transformers

from benchmarks.profiling import profile_methods
from benchmarks.run_bench import build_hf_method
from benchmarks.timing import synchronize
from benchmarks.workloads import load_frozen
from dart.cli import _read_lookup_costs
from dart.data.corpus import encode_prompt
from dart.data.teacher import target_fingerprint
from dart.models.target import TargetModel
from dart.presets import supra_config
from dart.runtime.factory import build_engine
from dart.runtime.metrics import output_hash
from dart.verification.tree_verify import DraftTree, _is_chain


def trace_decode(engine, prompt, config, trace_path: str | Path) -> dict:
    """One warm request with operator tracing; these times are diagnostic only."""
    config.validate()
    if config.mode != "exact":
        raise ValueError("decode tracing requires exact greedy mode")
    if not 1 <= config.max_new_tokens <= 32:
        raise ValueError("trace output budget must be from 1 to 32 tokens")
    trace_path = Path(trace_path)
    if trace_path.exists():
        raise FileExistsError(f"trace already exists: {trace_path}")
    target = engine.target
    target.validate_generation(len(prompt), config.max_new_tokens)
    reference = build_hf_method(target, config.max_new_tokens, record_hidden=False)
    expected = reference(prompt).token_ids
    generate = lambda ids: engine.generate(ids, config)
    if generate(prompt).token_ids != expected:
        raise ValueError("complete token mismatch during trace warmup")
    phases = profile_methods(
        {"hf_greedy": reference, "dart": generate}, [prompt], target, {"dart": engine}, repeats=1,
    )

    def labelled(call, name):
        @wraps(call)
        def run(*args, **kwargs):
            with torch.profiler.record_function(name):
                return call(*args, **kwargs)
        run._profiled_method = getattr(call, "_profiled_method", call)
        return run

    resolve = engine._resolve_verifier
    proposal_shapes = {
        shape: {"rounds": 0, "proposed_nodes": 0, "accepted_tokens": 0, "committed_tokens": 0}
        for shape in ("greedy", "linear", "tree")
    }

    @wraps(resolve)
    def traced_verifier(name, needs_entropy):
        call = labelled(resolve(name, needs_entropy), f"dart.verify.{name}")
        verify = labelled(call, "dart.verify")

        @wraps(verify)
        def run(target, state, pending, drafts):
            nodes = len(drafts)  # Count the proposal before the verifier simplifies it.
            if nodes == 0:
                shape = "greedy"
            elif isinstance(drafts, DraftTree) and not _is_chain(drafts):
                shape = "tree"
            else:
                shape = "linear"
            result = verify(target, state, pending, drafts)
            counts = proposal_shapes[shape]
            counts["rounds"] += 1
            counts["proposed_nodes"] += nodes
            counts["accepted_tokens"] += result.n_draft_accepted
            counts["committed_tokens"] += len(result.committed)
            return result

        return run

    traced_verifier._profiled_method = getattr(resolve, "_profiled_method", resolve)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.device(target.device).type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    synchronize(target.device)
    with ExitStack() as stack:
        prefill = "_run_model" if config.max_new_tokens == 1 and type(target) is TargetModel else "prefill"
        stack.enter_context(patch.object(target, prefill, labelled(getattr(target, prefill), "dart.prefill")))
        stack.enter_context(patch.object(engine, "_round_drafts", labelled(engine._round_drafts, "dart.draft")))
        stack.enter_context(patch.object(engine, "_resolve_verifier", traced_verifier))
        with torch.profiler.profile(activities=activities, profile_memory=True) as profiler:
            start = time.perf_counter()
            with torch.profiler.record_function("dart.request"):
                output = generate(prompt)
                synchronize(target.device)
            request_ms = (time.perf_counter() - start) * 1_000
    if output.token_ids != expected:
        raise ValueError("complete token mismatch during operator tracing")
    with cProfile.Profile() as python_profiler:
        python_output = generate(prompt)
        synchronize(target.device)
    if python_output.token_ids != expected:
        raise ValueError("complete token mismatch during Python profiling")
    python_calls = [{
        "file": Path(location[0]).name, "line": location[1], "name": location[2],
        "calls": values[1], "self_ms": values[2] * 1_000, "total_ms": values[3] * 1_000,
    } for location, values in pstats.Stats(python_profiler).stats.items()]
    operations = [{
        "name": event.key, "calls": event.count,
        "self_cpu_ms": event.self_cpu_time_total / 1_000,
        "self_device_ms": event.self_device_time_total / 1_000,
        "cpu_total_ms": event.cpu_time_total / 1_000,
        "self_cpu_bytes": event.self_cpu_memory_usage,
        "self_device_bytes": event.self_device_memory_usage,
    } for event in profiler.key_averages()]
    gpu_events = sum(event.device_type == torch.autograd.DeviceType.CUDA for event in profiler.events())
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    profiler.export_chrome_trace(str(trace_path))
    return {
        "schema": "dart-decode-profile-v1",
        "scope": "one warmed, instrumented request; phase diagnostics are separate; not headline latency",
        "time_scope": "CPU and device activity can overlap; total and self times must not be added together",
        "memory_scope": "operator allocation deltas, including frees; not peak memory or retained storage",
        "python_scope": "a separate warmed request; host elapsed time includes device waits and profiler overhead",
        "prompt_tokens": len(prompt), "decode": asdict(config),
        "generated_tokens": len(output.token_ids), "output_hash": output_hash(output.token_ids),
        "finished_eos": output.metadata["finished_eos"], "rounds": len(output.rounds),
        "proposal_shapes": proposal_shapes,
        "request_ms": request_ms, "gpu_events": gpu_events,
        "gpu_timeline_available": gpu_events > 0, "trace_bytes": trace_path.stat().st_size,
        "phases": phases,
        "operations": sorted(operations, key=lambda row: row["self_cpu_ms"], reverse=True),
        "python_calls": sorted(python_calls, key=lambda row: row["self_ms"], reverse=True),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Capture a bounded decode trace from a frozen pilot or validation prompt.")
    parser.add_argument("--model", required=True, help="existing local Supra-50M directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native-rms-norm", action="store_true", help="use PyTorch RMSNorm for float32 Llama layers")
    parser.add_argument("--lookup-costs", metavar="FILE", help="trace adaptive lookup with a measured cost table")
    parser.add_argument("--case", default="v03-train-code-00")
    parser.add_argument("--max-new", type=int, default=8)
    parser.add_argument("--out", required=True, help="new JSON report; a .trace.json file is saved beside it")
    args = parser.parse_args(argv)
    output = Path(args.out)
    trace = output.with_suffix(".trace.json")
    if not 1 <= args.max_new <= 32:
        parser.error("max-new must be from 1 to 32")
    if output.exists() or trace.exists():
        parser.error("report and trace paths must be new")
    costs = _read_lookup_costs(args.lookup_costs) if args.lookup_costs is not None else None
    policy = "adaptive_lookup" if args.lookup_costs is not None else "fixed"
    preset = supra_config(args.model, args.device, native_rms_norm=args.native_rms_norm, policy=policy, lookup_costs=costs)
    with build_engine(preset) as engine:
        records = load_frozen(engine.target.tokenizer, engine.target.model.config.max_position_embeddings)
        selected = [row for row in records if row.id == args.case and row.split != "test"]
        if len(selected) != 1:
            parser.error("case must identify one frozen pilot or validation prompt")
        row = selected[0]
        prompt = encode_prompt(row, engine.target.tokenizer, engine.target.model.config.max_position_embeddings)
        config = replace(engine.default_decode_config, max_new_tokens=args.max_new)
        report = trace_decode(engine, prompt, config, trace)
        report.update({
            "prompt_id": row.id, "split": row.split, "policy": policy, "target": target_fingerprint(engine.target),
            "environment": {
                "python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "cuda": torch.version.cuda,
                "threads": torch.get_num_threads(),
                "device_name": torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
            },
        })
    with output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
        destination.write("\n")
    print(f"Wrote {output} and {trace}; GPU timeline available: {report['gpu_timeline_available']}")


if __name__ == "__main__":
    main()
