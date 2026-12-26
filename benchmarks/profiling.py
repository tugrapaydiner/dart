from __future__ import annotations

import hashlib
import json
import time
from contextlib import ExitStack
from functools import wraps
from statistics import mean
from unittest.mock import patch

from benchmarks.timing import Method, synchronize, tokens
from dart.models.buffered import BufferedCpuGraphTarget
from dart.models.cpu_graph import CpuGraphTarget
from dart.models.replay import CapacityBuckets, CudaGraphTarget
from dart.models.target import TargetModel
from dart.runtime.engine import DartEngine
from dart.runtime.metrics import output_hash
from dart.runtime.types import DraftTree, GenerationOutput

_CPU_GRAPHS = (CpuGraphTarget, BufferedCpuGraphTarget)


def _observe_prefill(stack, target, stamp):
    marks = []

    def before_forward(*args):
        if not marks:
            marks.append(stamp())

    def after_forward(*args):
        if len(marks) == 1:
            marks.append(stamp())

    before_forward._dart_observer = after_forward._dart_observer = True
    observers = stack.enter_context(ExitStack())
    observers.callback(target.model.register_forward_pre_hook(before_forward).remove)
    observers.callback(target.model.register_forward_hook(after_forward).remove)
    if type(target) in _CPU_GRAPHS:
        forward = target._run_model

        @wraps(forward)
        def first_forward(*args, **kwargs):
            observers.close()  # Remove our HF hooks and this wrapper before graph validation.
            before_forward()
            output = forward(*args, **kwargs)
            after_forward()
            return output

        observers.enter_context(patch.object(target, "_run_model", first_forward))
    return marks


def _proposal(name, drafts):
    tokens, parents = (drafts.tokens, drafts.parent) if isinstance(drafts, DraftTree) else (drafts, ())
    for values in (tokens, parents):
        if type(values) not in (list, tuple) or any(type(v) is not int for v in values):
            return None  # Avoid reading tensors back from the device.
    return name, tuple(tokens), tuple(parents)


def _proposal_hash(proposals):
    if not proposals or None in proposals:
        return None
    payload = json.dumps(proposals, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _verifier_work(stack, target, proposals):
    targets = target.buckets if isinstance(target, CapacityBuckets) else (target,)
    fields = ("verify_target_calls", "verify_input_positions")
    cpu_fields = ("verify_cpu_graph_calls", "verify_cpu_graph_positions", "verify_cpu_fallbacks")
    if any(type(item) not in (TargetModel, CudaGraphTarget, *_CPU_GRAPHS) for item in targets):
        return dict.fromkeys(fields + cpu_fields), lambda verify, name: verify
    totals = dict.fromkeys(fields, 0) | dict.fromkeys(cpu_fields)
    verifying = False

    if type(target) in _CPU_GRAPHS:
        fallback = target._replay_fallback
        reasons = {}
        totals.update(verify_cpu_graph_calls=0, verify_cpu_graph_positions=0, verify_cpu_fallbacks=reasons)

        @wraps(fallback)
        def dispatch(state, size, mask, **kwargs):
            reason = fallback(state, size, mask, **kwargs)
            if verifying:
                if reason is None:
                    totals["verify_cpu_graph_calls"] += 1
                    totals["verify_cpu_graph_positions"] += size
                else:
                    reasons[reason] = reasons.get(reason, 0) + 1
            return reason

        stack.enter_context(patch.object(target, "_replay_fallback", dispatch))

    def observe(forward):
        @wraps(forward)
        def counted(state, input_ids, **kwargs):
            if verifying:
                totals["verify_target_calls"] += 1
                totals["verify_input_positions"] += input_ids.numel()
            return forward(state, input_ids=input_ids, **kwargs)
        counted._profiled_method = forward
        return counted

    for item in targets:
        names = ("_run_model", "_run_replay_block") if isinstance(item, CudaGraphTarget) else ("_run_model",)
        for name in names:  # Count the selected dispatch without changing verifier routing.
            stack.enter_context(patch.object(item, name, observe(getattr(item, name))))

    def during_verification(verify, name):
        @wraps(verify)
        def run(target, state, pending, drafts, **kwargs):
            nonlocal verifying
            proposals.append(_proposal(name, drafts))
            previous, verifying = verifying, True
            try:
                return verify(target, state, pending, drafts, **kwargs)
            finally:
                verifying = previous
        return run

    return totals, during_verification


def profile_methods(
    methods: dict[str, Method],
    prompts: list[list[int]],
    target: TargetModel,
    engines: dict[str, DartEngine] | None = None,
    reference: str = "hf_greedy",
    repeats: int = 2,
) -> dict:
    """Separate diagnostics; phase barriers add overhead to these requests."""
    engines = engines or {}
    if reference not in methods or not prompts or type(repeats) is not int or repeats < 1:
        raise ValueError("profiling needs a reference, prompts, and repeats >= 1")
    if any(engine.target is not target for engine in engines.values()):
        raise ValueError("profiling requires engines sharing the target")

    def stamp():
        synchronize(target.device)
        return time.perf_counter()

    def timed_resolver(resolve, timer, observe):
        @wraps(resolve)
        def wrapped(name, needs_entropy):
            return observe(timer(resolve(name, needs_entropy), "verify_ms"), name)
        wrapped._profiled_method = resolve
        return wrapped

    expected = [list(tokens(methods[reference](prompt))) for prompt in prompts]
    samples = []
    for repeat in range(repeats):
        for index, prompt in enumerate(prompts):
            for name, method in methods.items():
                phases = {"draft_ms": 0.0, "verify_ms": 0.0}

                def timed(call, phase, totals=phases):
                    @wraps(call)
                    def run(*args, **kwargs):
                        start = stamp()
                        try:
                            return call(*args, **kwargs)
                        finally:
                            totals[phase] += (stamp() - start) * 1_000
                    run._profiled_method = call
                    return run

                with ExitStack() as stack:
                    engine = engines.get(name)
                    proposals = []
                    work, observe = _verifier_work(stack, target if engine is not None else None, proposals)
                    prefill = _observe_prefill(stack, target, stamp)
                    if engine is not None:
                        stack.enter_context(patch.object(engine, "_round_drafts", timed(engine._round_drafts, "draft_ms")))
                        resolver = timed_resolver(engine._resolve_verifier, timed, observe)
                        stack.enter_context(patch.object(engine, "_resolve_verifier", resolver))
                    start = stamp()
                    output = method(prompt)
                    end = stamp()
                if tokens(output) != expected[index]:
                    raise ValueError(f"{name}: complete token mismatch on prompt {index}")
                if len(prefill) != 2:
                    raise ValueError(f"{name}: target prefill was not observed")
                if isinstance(output, GenerationOutput) and output.metadata.get("mode", "exact") != "exact":
                    raise ValueError("phase profiling supports exact greedy mode only")
                samples.append({
                    "method": name, "prompt_index": index, "repeat": repeat,
                    "tokens": len(tokens(output)), "output_hash": output_hash(tokens(output)),
                    "proposal_hash": _proposal_hash(proposals),
                    "request_ms": (end - start) * 1_000,
                    "setup_ms": (prefill[0] - start) * 1_000,
                    "prefill_ms": (prefill[1] - prefill[0]) * 1_000,
                    "decode_ms": (end - prefill[1]) * 1_000,
                    **(phases if engine is not None else {key: None for key in phases}),
                    **work,
                })
    fields = ("request_ms", "setup_ms", "prefill_ms", "decode_ms", "draft_ms", "verify_ms",
              "verify_target_calls", "verify_input_positions", "verify_cpu_graph_calls", "verify_cpu_graph_positions")
    summary = {}
    for name in methods:
        rows = [row for row in samples if row["method"] == name]
        summary[name] = {
            key: mean(row[key] for row in rows) if rows[0][key] is not None else None
            for key in fields
        }
    return {
        "scope": "separate diagnostic requests with synchronized phase barriers; excluded from headline latency",
        "prefill_scope": ("first forward, including CPU graph validation on target calls"
                          if type(target) is CpuGraphTarget else
                          "first target model forward, including cache construction inside the model"),
        "decode_scope": "everything after that forward, including first-token selection and output decoding",
        "draft_verify_scope": "engine draft construction and verification calls; subsets of decode time, null for baselines without an engine",
        "verify_work_scope": "target forwards and input token positions during verification on built-in eager and replay targets",
        "verify_cpu_scope": "CPU graph calls and input positions during verification, with eager calls counted by first fallback reason per sample",
        "proposal_hash_scope": "SHA-256 of ordered verifier names, draft IDs and parents per round, null for missing or unsupported proposals",
        "policy_scope": "phase barriers can change adaptive decisions; these requests are separate from headline timing",
        "repeats": repeats, "samples": samples, "summary": summary,
    }
