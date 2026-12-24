"""
Build replay buckets from the command line.

    python -m c3.analysis.analysis build-buckets --task T --split S --policy_ckpt P --target_role R --out F

A bucket is one decision point: the alternatives of one role, the replays under
each, and their returns. The drivers in `scripts/70_rebuild/` run this command
once per cell, and `c3.analysis.rebuild` computes the measurements of the paper
from the files it writes.

The second continuation seed of E1b:
  E1b measures the noise of a credit vector by building one cell twice and
  comparing the two advantage vectors element by element. Element j of the two
  vectors stands for the same action only if both runs replayed the same
  alternative at j, so the second run must reuse the alternatives of the first
  and redraw the replays alone. That is what
  `build-buckets --reuse_candidates_from <first run's buckets.jsonl> --seed <B>`
  does: alternatives come from the file, matched on question_id and ctx_hash,
  and every replay below them follows seed B. Redrawing the alternatives too,
  which is what a plain second run does, mixes the difference between two
  alternatives into what is reported as noise.

Both spellings of an argument are accepted where the project has used two, for
example --task / --task_yaml, --split / --suite and --out / --out_jsonl.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, NoReturn, Optional, Sequence, Tuple

from c3.analysis.rebuild.summary import source_path


# -----------------------------------------------------------------------------
# IO / small utils (no external deps)
# -----------------------------------------------------------------------------

def _eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def _die(msg: str, *, code: int = 2) -> NoReturn:
    _eprint(f"[analysis] ERROR: {msg}")
    raise SystemExit(code)


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _import_symbol(dotted: str) -> Any:
    """Import `pkg.mod:attr` or `pkg.mod.attr`."""
    if ":" in dotted:
        mod, sym = dotted.split(":", 1)
    else:
        parts = dotted.split(".")
        if len(parts) < 2:
            _die(f"Invalid symbol path: {dotted!r} (expected 'pkg.mod:attr' or 'pkg.mod.attr').")
        mod, sym = ".".join(parts[:-1]), parts[-1]

    try:
        m = importlib.import_module(mod)
    except Exception as e:
        _die(f"Failed to import module {mod!r}: {e}")
    try:
        return getattr(m, sym)
    except Exception as e:
        _die(f"Module {mod!r} has no attribute {sym!r}: {e}")


def _try_load_yaml(path: Path) -> Dict[str, Any]:
    """Load YAML to dict (requires PyYAML)."""
    try:
        import yaml  # type: ignore
    except Exception:
        _die("PyYAML is required for --analysis_yaml. Install pyyaml or omit --analysis_yaml.")
    try:
        data = yaml.safe_load(_read_text(path))
    except Exception as e:
        _die(f"Failed to parse YAML {str(path)!r}: {e}")
    if data is None:
        return {}
    if not isinstance(data, dict):
        _die(f"YAML root must be a mapping/dict. Got: {type(data).__name__}")
    return data


def _cfg_get(d: Mapping[str, Any], path: Sequence[str], default: Any) -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, Mapping) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _as_bool_tri(v: str) -> Optional[bool]:
    """Parse tri-state bool: auto -> None; true/false -> bool."""
    s = v.strip().lower()
    if s == "auto":
        return None
    if s in {"true", "1", "yes", "y", "t"}:
        return True
    if s in {"false", "0", "no", "n", "f"}:
        return False
    _die(f"Invalid tri-state boolean: {v!r} (expected auto,true,false).")
    return None  # unreachable


def _as_dict(x: Any) -> Dict[str, Any]:
    if isinstance(x, dict):
        return x
    if dataclasses.is_dataclass(x):
        return dataclasses.asdict(x)
    if hasattr(x, "dict") and callable(getattr(x, "dict")):
        return x.dict()  # type: ignore[no-any-return]
    if hasattr(x, "to_dict") and callable(getattr(x, "to_dict")):
        return x.to_dict()  # type: ignore[no-any-return]
    _die(f"Unsupported bucket object type: {type(x).__name__} (expected dict/dataclass or .to_dict()).")


def _merge_extra_meta(bucket_dict: Dict[str, Any], extra_meta: Mapping[str, Any]) -> Dict[str, Any]:
    """Add experiment-level meta keys to one bucket dict without overwriting.

    Keys the runner already wrote win, so a caller cannot silently contradict
    the recorded configuration of the run. With an empty `extra_meta` the input
    object is returned unchanged, which keeps the default output byte identical.
    """
    if not extra_meta:
        return bucket_dict

    meta = bucket_dict.get("meta")
    if isinstance(meta, Mapping):
        merged: Dict[str, Any] = dict(meta)
    elif meta is None:
        merged = {}
    else:
        merged = {"meta_raw": meta}

    for k, v in extra_meta.items():
        merged.setdefault(str(k), v)

    bucket_dict["meta"] = merged
    return bucket_dict


#: The shapes the E3a null action can be reported as.
#:   empty        the injected text is the empty string; the assembly drops the role's
#:                paragraph, separator and label, so the downstream roles see the same
#:                prompt as if the role had never acted (the leave-one-agent-out
#:                counterfactual CCPO subtracts)
#:   placeholder  a fixed literal message is injected; the role stays present in the
#:                context but contributes nothing
#:   deleted      accepted as an alias of empty: build_render_context filters falsy
#:                outputs out of {context} and both prompt composers leave the Context
#:                section out when nothing is left, so deletion and an empty message
#:                are one assembly here
NULL_ARM_FORMS = ("empty", "placeholder", "deleted")

#: Written on every bucket that carries an injected null action.
NULL_FORM_NOTE = (
    "empty (alias deleted): the role's output is the empty string and the assembly "
    "drops its paragraph, separator and label, so downstream prompts equal those of "
    "a run in which the role never acted. placeholder: a fixed literal message is "
    "injected, so the role is present but contributes nothing."
)


def _apply_null_arm_meta(bucket_dict: Dict[str, Any], null_meta: Mapping[str, Any]) -> Dict[str, Any]:
    """Record the injected null action on one bucket dict.

    Unlike `_merge_extra_meta` these keys overwrite: they state what this run
    actually injected, so a value carried in through --meta_json cannot
    contradict them. With no injection the input object is returned unchanged,
    which keeps the default output byte identical.
    """
    if not null_meta:
        return bucket_dict

    meta = bucket_dict.get("meta")
    if isinstance(meta, Mapping):
        merged: Dict[str, Any] = dict(meta)
    elif meta is None:
        merged = {}
    else:
        merged = {"meta_raw": meta}

    for k, v in null_meta.items():
        merged[str(k)] = v

    bucket_dict["meta"] = merged
    return bucket_dict


# -----------------------------------------------------------------------------
# Imports from analysis package (fail-fast diagnostics)
# -----------------------------------------------------------------------------

def _import_analysis_modules() -> Tuple[Any, Any]:
    """Return (replay_mod, buckets_mod)."""
    mods: Dict[str, Any] = {}
    for name in ("c3.analysis.replay", "c3.analysis.buckets"):
        try:
            mods[name] = importlib.import_module(name)
        except Exception as e:
            _die(f"Cannot import {name}. Import error: {e}")
    return mods["c3.analysis.replay"], mods["c3.analysis.buckets"]


def _make_runner(args: argparse.Namespace, replay_mod: Any, *, decode_defaults: Mapping[str, Any] | None = None) -> Any:
    """
    Runner construction protocol:
      - Optional: --runner_factory pkg.mod:make_runner(args)->ReplayRunner
      - Default : ReplayRunner.from_cli(...) (should ignore unknown kwargs)
    """
    if getattr(args, "runner_factory", None):
        factory = _import_symbol(args.runner_factory)
        if not callable(factory):
            _die(f"--runner_factory must be callable. Got: {factory!r}")
        return factory(args)

    ReplayRunner = getattr(replay_mod, "ReplayRunner", None)
    if ReplayRunner is None:
        _die("replay.py must define ReplayRunner.")
    if not (hasattr(ReplayRunner, "from_cli") and callable(getattr(ReplayRunner, "from_cli"))):
        _die("ReplayRunner.from_cli not found. Either finish analysis replay implementation or use --runner_factory.")

    return ReplayRunner.from_cli(
        task=args.task,
        split=args.split,
        policy_ckpt=args.policy_ckpt,
        method=getattr(args, "method", None),
        seed=args.seed,
        device=getattr(args, "device", None),
        engine=getattr(args, "engine", "auto"),
        cache_dir=getattr(args, "cache_dir", None),
        tensor_parallel_size=getattr(args, "tensor_parallel_size", None),
        decode_defaults=dict(decode_defaults or {}),
    )


def _iter_restart_states(
    runner: Any,
    *,
    num_instances: int,
    seed: int,
    split: str,
    task: str,
    target_role: str,
    prefix_decoding: Mapping[str, Any] | None,
    prefixes: Mapping[str, Mapping[str, str]] | None = None,
) -> Iterable[Any]:
    """RestartState protocol compatibility layer. `prefixes` (the reuse source's recorded prefixes, by question id)
    goes to iter_restart_states only when given."""
    if hasattr(runner, "iter_restart_states") and callable(getattr(runner, "iter_restart_states")):
        return runner.iter_restart_states(
            task=task,
            split=split,
            target_role=target_role,
            limit=num_instances,
            seed=seed,
            prefix_decoding=prefix_decoding,
            **({} if prefixes is None else {"prefixes": prefixes}),
        )

    if hasattr(runner, "load_restart_states") and callable(getattr(runner, "load_restart_states")):
        return runner.load_restart_states(
            task=task,
            split=split,
            target_role=target_role,
            limit=num_instances,
            seed=seed,
            prefix_decoding=prefix_decoding,
        )

    if hasattr(runner, "restart_states"):
        states = getattr(runner, "restart_states")
        return list(states)[:num_instances]

    _die(
        "ReplayRunner must provide restart states via iter_restart_states/load_restart_states/restart_states. "
        "If your project uses a different protocol, supply --runner_factory."
    )


# -----------------------------------------------------------------------------
# Role helpers
# -----------------------------------------------------------------------------

def _canonical_role(name: str, roles_topo: Sequence[str]) -> str:
    for r in roles_topo:
        if r.lower() == name.lower():
            return r
    _die(f"Unknown role={name!r}. Available roles: {list(roles_topo)!r}")
    return name  # unreachable


def _default_next_role(target_role: str, roles_topo: Sequence[str]) -> Optional[str]:
    t = _canonical_role(target_role, roles_topo)
    idx = {r: i for i, r in enumerate(roles_topo)}.get(t)
    if idx is None:
        return None
    j = idx + 1
    return roles_topo[j] if 0 <= j < len(roles_topo) else None


# -----------------------------------------------------------------------------
# Subcommand: build-buckets
# -----------------------------------------------------------------------------

def _cmd_build_buckets(args: argparse.Namespace) -> None:
    # method is paper-metadata; keep it always defined to avoid downstream None surprises.
    if not getattr(args, "method", None):
        args.method = "unknown"
        _eprint("[analysis][warn] --method missing; defaulting to 'unknown'.")

    replay_mod, buckets_mod = _import_analysis_modules()

    analysis_cfg = _try_load_yaml(Path(args.analysis_yaml)) if args.analysis_yaml else {}
    defaults_section = (
        ("credit" if args.target_role.lower() == "actor" else "influence")
        if args.defaults_section == "auto"
        else args.defaults_section
    )
    defaults = analysis_cfg.get(defaults_section, {})
    if not isinstance(defaults, dict):
        defaults = {}

    num_instances = args.limit if args.limit is not None else int(_cfg_get(defaults, ["num_instances"], 200))
    num_candidates = args.num_candidates if args.num_candidates is not None else int(_cfg_get(defaults, ["num_candidates"], 8))
    num_completions = args.num_completions if args.num_completions is not None else int(_cfg_get(defaults, ["num_completions"], 1))

    decoding: Dict[str, Any] = {}
    y_dec = _cfg_get(defaults, ["decoding"], {})
    if isinstance(y_dec, dict):
        decoding.update(y_dec)
    if args.decoding_json:
        try:
            decoding.update(json.loads(args.decoding_json))
        except Exception as e:
            _die(f"--decoding_json must be valid JSON object: {e}")

    prefix_decoding: Dict[str, Any] = {}
    y_pdec = _cfg_get(defaults, ["prefix_decoding"], {})
    if isinstance(y_pdec, dict):
        prefix_decoding.update(y_pdec)
    if args.prefix_decoding_json:
        try:
            prefix_decoding.update(json.loads(args.prefix_decoding_json))
        except Exception as e:
            _die(f"--prefix_decoding_json must be valid JSON object: {e}")

    extra_meta: Dict[str, Any] = {}
    if getattr(args, "meta_json", None):
        try:
            parsed_meta = json.loads(args.meta_json)
        except Exception as e:
            _die(f"--meta_json must be valid JSON object: {e}")
        if not isinstance(parsed_meta, dict):
            _die(f"--meta_json must be a JSON object, got {type(parsed_meta).__name__}.")
        extra_meta = parsed_meta

    # E3a null arm. The injected text is handed to the runner as a forced
    # action, which puts it at j=0 ahead of every sampled alternative.
    inject_text = getattr(args, "inject_literal_candidate", None)
    null_form = str(getattr(args, "null_form", "empty") or "empty")
    if null_form not in NULL_ARM_FORMS:
        _die(f"--null_form must be one of {list(NULL_ARM_FORMS)}, got {null_form!r}.")

    forced_actions: list[str] | None = None
    null_meta: Dict[str, Any] = {}
    if inject_text is not None:
        forced_actions = [str(inject_text)]
        null_meta = {
            "null_arm": 0,
            "null_form": null_form,
            "null_text": str(inject_text),
            "null_form_note": NULL_FORM_NOTE,
        }

    inc_real_cli = _as_bool_tri(args.include_real_as_j0)
    include_real_as_j0 = (
        bool(inc_real_cli) if inc_real_cli is not None else bool(_cfg_get(defaults, ["fidelity", "include_real_as_j0"], False))
    )

    num_extra_v_samples = (
        int(args.num_extra_v_samples)
        if args.num_extra_v_samples is not None
        else int(_cfg_get(defaults, ["fidelity", "num_extra_samples_for_V"], 0))
    )
    num_extra_v_samples = max(int(num_extra_v_samples), 0)

    if forced_actions is not None and include_real_as_j0:
        _die(
            "--inject_literal_candidate puts the null action at j=0, so it cannot be combined with "
            "include_real_as_j0=true, which records j=0 as the real action. Pass --include_real_as_j0 false."
        )

    # The null action takes j=0 without spending an alternative slot, so
    # --num_candidates keeps meaning the number of sampled alternatives.
    total_candidates = int(num_candidates) + (1 if forced_actions is not None else 0)

    # E1b second continuation seed: replay the alternatives of an earlier run
    # instead of drawing new ones, so that element j of the two advantage
    # vectors stands for the same action in both runs.
    reuse = None
    reuse_errors: Tuple[type, ...] = ()
    reuse_path = getattr(args, "reuse_candidates_from", None)
    if reuse_path:
        if inject_text is not None:
            _die(
                "--reuse_candidates_from replays the alternatives an earlier run recorded, so it cannot be "
                "combined with --inject_literal_candidate, which claims j=0 for a new one. E3a does not reuse "
                "alternatives."
            )

        load_candidate_reuse = getattr(replay_mod, "load_candidate_reuse", None)
        if not callable(load_candidate_reuse):
            _die("replay.py must define load_candidate_reuse(path, source_label=...) for --reuse_candidates_from.")

        error_cls = getattr(replay_mod, "CandidateReuseError", None)
        if isinstance(error_cls, type):
            reuse_errors = (error_cls,)

        source = Path(str(reuse_path))
        if not source.exists():
            _die(f"Reuse source not found: {str(source)!r}")
        try:
            reuse = load_candidate_reuse(str(source), source_label=source_path(str(source)))
        except Exception as e:
            _die(f"Cannot read alternatives from {str(source)!r}: {e}")

        # The per bucket check lives in replay.py and is the gate. This one is
        # the same rule applied early, where it can refuse before the run has
        # spent an engine on a single prefix.
        wanted = int(total_candidates) + int(num_extra_v_samples)
        source_total = reuse.requested_total()
        if source_total is not None and int(source_total) != wanted:
            _die(
                f"--num_candidates={num_candidates} (plus {num_extra_v_samples} V-extra) asks for {wanted} "
                f"alternatives per bucket, the reuse source asks for {int(source_total)}. Reuse needs the two "
                f"runs to agree on the number of alternatives."
            )

        _eprint(
            f"[analysis] Reusing alternatives from {reuse.source} ({len(reuse)} decision points); "
            f"only the replays are redrawn, under seed={args.seed}."
        )

    runner = _make_runner(args, replay_mod, decode_defaults=prefix_decoding)

    try:
        ReplayConfig = getattr(replay_mod, "ReplayConfig", None)
        if ReplayConfig is None:
            _die("replay.py must define ReplayConfig.")

        restart_states = _iter_restart_states(
            runner,
            num_instances=num_instances,
            seed=args.seed,
            split=args.split,
            task=args.task,
            target_role=args.target_role,
            prefix_decoding=prefix_decoding or None,
            # with reused alternatives, each decision point starts from the prefix the source recorded
            prefixes=reuse.prefixes if reuse is not None else None,
        )

        out_jsonl = Path(args.out)
        _ensure_parent_dir(out_jsonl)

        write_buckets_jsonl = getattr(buckets_mod, "write_buckets_jsonl", None)
        if write_buckets_jsonl is None:
            _die("buckets.py must define write_buckets_jsonl(path, buckets_iter, overwrite=...).")

        run_bucket = getattr(runner, "run_bucket", None)
        if not callable(run_bucket):
            _die("ReplayRunner must define run_bucket(restart_state, cfg, forced_actions=None).")

        # A runner that does not take `reuse` is refused: it would sample fresh
        # alternatives while the run reported reuse.
        reuse_kwargs: Dict[str, Any] = {}
        if reuse is not None:
            reuse_kwargs["reuse"] = reuse
            try:
                takes_reuse = "reuse" in inspect.signature(run_bucket).parameters
            except (TypeError, ValueError):
                takes_reuse = True  # unreadable signature: let the call itself decide
            if not takes_reuse:
                _die(
                    "The runner's run_bucket does not accept reuse=..., so --reuse_candidates_from would be "
                    "silently ignored. Update the runner (or its --runner_factory) before reusing alternatives."
                )

        next_role_cli = args.next_role
        record_next_teammate_cli = args.record_next_teammate

        n_written = 0

        def _roles_topo_of(rs: Any) -> Sequence[str]:
            roles_topo = getattr(rs, "roles_topo", None)
            if not isinstance(roles_topo, list) or not roles_topo:
                _die("RestartState missing roles_topo; cannot canonicalize roles.")
            return roles_topo

        def _make_cfg(roles_topo: Sequence[str]) -> Any:
            canonical_target = _canonical_role(args.target_role, roles_topo)
            canonical_next = _canonical_role(next_role_cli, roles_topo) if next_role_cli else _default_next_role(canonical_target, roles_topo)

            if record_next_teammate_cli is None:
                record_next = bool(_cfg_get(defaults, ["record_next_teammate"], canonical_target.lower() == "reasoner"))
            else:
                record_next = bool(record_next_teammate_cli)

            if record_next and not canonical_next:
                _die("record_next_teammate=True but next_role cannot be inferred; pass --next_role explicitly.")

            return ReplayConfig(
                target_role=canonical_target,
                num_candidates=int(total_candidates),
                num_completions_per_candidate=int(num_completions),
                decoding=dict(decoding),
                record_next_teammate=bool(record_next),
                next_role=canonical_next,
                include_real_as_j0=bool(include_real_as_j0),
                num_extra_v_samples=int(num_extra_v_samples),
                prefix_decoding=dict(prefix_decoding),
            )

        def _gen() -> Iterator[Dict[str, Any]]:
            nonlocal n_written
            cfg_obj = None
            n = 0

            for rs in restart_states:
                roles_topo = _roles_topo_of(rs)

                if cfg_obj is None:
                    cfg_obj = _make_cfg(roles_topo)

                bucket_obj = run_bucket(rs, cfg_obj, forced_actions=forced_actions, **reuse_kwargs)
                n_written += 1
                yield _apply_null_arm_meta(_merge_extra_meta(_as_dict(bucket_obj), extra_meta), null_meta)

                n += 1
                if n >= num_instances:
                    break

        def _build_batched() -> list[Dict[str, Any]]:
            """Run the whole cell with every generation stage batched across buckets.

            The buckets are finished before the writer opens the file, so a
            failure anywhere in the cell leaves no partial output behind.
            """
            states: list[Any] = []
            for rs in restart_states:
                _roles_topo_of(rs)
                states.append(rs)
                if len(states) >= num_instances:
                    break
            if not states:
                return []

            try:
                batched_mod = importlib.import_module("c3.analysis.replay_batched")
            except Exception as e:
                _die(f"Cannot import c3.analysis.replay_batched. Import error: {e}")

            cfg_obj = _make_cfg(_roles_topo_of(states[0]))
            buckets = batched_mod.run_buckets_batched(
                runner,
                states,
                cfg_obj,
                target_role=cfg_obj.target_role,
                next_role=cfg_obj.next_role,
                batch_prompts=int(getattr(args, "batch_prompts", 4096)),
                forced_actions=forced_actions,
                reuse=reuse,
            )
            return [
                _apply_null_arm_meta(_merge_extra_meta(_as_dict(b), extra_meta), null_meta) for b in buckets
            ]

        try:
            if bool(getattr(args, "batched", False)):
                rows = _build_batched()
                n_written = len(rows)
                write_buckets_jsonl(str(out_jsonl), rows, overwrite=bool(args.overwrite))
            else:
                write_buckets_jsonl(str(out_jsonl), _gen(), overwrite=bool(args.overwrite))
        except reuse_errors as e:
            # A decision point the source does not cover, or a disagreement on how
            # many alternatives a bucket holds. Both are refusals, not warnings.
            _die(str(e))

        if n_written == 0:
            _die(
                f"No buckets were written. Check task/split mismatch or dataset availability. "
                f"(task={args.task}, split={args.split}, target_role={args.target_role})"
            )

        _eprint(
            f"[analysis] Wrote buckets: {out_jsonl} "
            f"(method={args.method}, target_role={args.target_role}, limit={num_instances}, "
            f"candidates={num_candidates}, completions={num_completions}, "
            f"include_real_as_j0={include_real_as_j0}, num_extra_v_samples={num_extra_v_samples})"
        )
        if forced_actions is not None:
            _eprint(
                f"[analysis] Null arm at j=0 (null_form={null_form}, {len(forced_actions[0])} chars); "
                f"{total_candidates} alternatives per bucket = {num_candidates} sampled + 1 injected."
            )

    finally:
        close = getattr(runner, "close", None)
        if callable(close):
            close()


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m c3.analysis.analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # build-buckets
    pb = sub.add_parser("build-buckets", help="Generate buckets.jsonl via replay.")

    # aliases to keep bash scripts stable across refactors
    pb.add_argument("--task", "--task_yaml", dest="task", required=True, help="Task name or task YAML path.")
    pb.add_argument("--split", "--suite", dest="split", required=True, help="Eval suite / split name (case-insensitive).")
    pb.add_argument("--policy_ckpt", "--policy", dest="policy_ckpt", required=True, help="Policy checkpoint path/ID.")
    pb.add_argument("--method", "--algo", dest="method", default=None, help="Method label written into bucket.meta['method'] (optional).")

    pb.add_argument("--target_role", "--target", dest="target_role", required=True, help="Target role (case-insensitive), e.g., actor/reasoner.")
    pb.add_argument("--next_role", "--next", dest="next_role", default=None, help="Next role for Influence; default is topo successor of target_role.")

    pb.add_argument(
        "--record_next_teammate",
        "--record-next-teammate",
        dest="record_next_teammate",
        default=None,
        action="store_true",
        help="If set, record next teammate actions. If omitted, derived from YAML/defaults.",
    )

    # sizes
    pb.add_argument("--limit", type=int, default=None, help="Number of contexts (buckets) to generate.")
    pb.add_argument("--num_candidates", type=int, default=None, help="Credit candidates per bucket (excluding V-extra).")
    pb.add_argument("--num_completions", type=int, default=None, help="Completions per candidate.")
    pb.add_argument("--seed", type=int, default=0, help="Sampling seed.")

    # fidelity knobs
    pb.add_argument(
        "--include_real_as_j0",
        default="auto",
        choices=["auto", "true", "false"],
        help="Whether to include one reference action at j=0 (writes meta['real_j']=0).",
    )
    pb.add_argument(
        "--num_extra_v_samples",
        type=int,
        default=None,
        help="Extra actions used only for V(h) estimation (ignored by credit_var/influence).",
    )

    # decoding defaults / overrides
    pb.add_argument("--analysis_yaml", "--analysis-yaml", dest="analysis_yaml", default=None, help="Optional analysis.yaml for defaults.")
    pb.add_argument(
        "--defaults_section",
        default="auto",
        choices=["auto", "credit", "influence"],
        help="Which analysis.yaml section to use for defaults.",
    )
    pb.add_argument("--decoding_json", default=None, help="JSON dict overriding rollout decoding params.")
    pb.add_argument("--prefix_decoding_json", default=None, help="JSON dict overriding prefix decoding params.")
    pb.add_argument(
        "--meta_json",
        default=None,
        help="JSON dict of experiment-level keys added to every bucket meta (existing keys are kept).",
    )

    # E3a null arm (default off: without it the output is unchanged)
    pb.add_argument(
        "--inject_literal_candidate",
        "--inject-literal-candidate",
        dest="inject_literal_candidate",
        default=None,
        help=(
            "Literal text injected as alternative j=0 (an empty string is allowed). "
            "--num_candidates keeps counting sampled alternatives, so the bucket holds one more."
        ),
    )
    pb.add_argument(
        "--null_form",
        "--null-form",
        dest="null_form",
        default="empty",
        choices=list(NULL_ARM_FORMS),
        help="Which realisation of the null action the injected text stands for (writes meta['null_form']).",
    )

    # E1b second continuation seed (default off: without it the output is unchanged)
    pb.add_argument(
        "--reuse_candidates_from",
        "--reuse-candidates-from",
        dest="reuse_candidates_from",
        default=None,
        help=(
            "Path to the buckets.jsonl of an earlier run whose alternatives this run replays instead of "
            "sampling its own. This is how the second continuation seed of E1b is run: the two runs of a cell "
            "must share the alternatives and differ only in the replays, otherwise the paired difference of "
            "the two advantage vectors also carries the difference between two different actions. Decision "
            "points are matched on question_id and ctx_hash; one the source does not cover is an error, not a "
            "skipped bucket. --num_candidates must equal what the source asked for, and the flag cannot be "
            "combined with --inject_literal_candidate."
        ),
    )

    pb.add_argument(
        "--batched",
        action="store_true",
        help=(
            "Hand the whole cell to the engine at once instead of one bucket at a time. The prompts and the "
            "seeds are the same either way; only the number of prompts per engine call changes."
        ),
    )
    pb.add_argument(
        "--batch_prompts",
        type=int,
        default=4096,  # keep in step with replay_batched.DEFAULT_BATCH_PROMPTS
        help="Prompts per engine call when --batched is set.",
    )

    # runner controls
    pb.add_argument("--device", default=None, help="Device for policy load (if supported).")
    pb.add_argument("--engine", "--inference_engine", dest="engine", default="auto", choices=["auto", "hf", "vllm"], help="Policy engine (if supported).")
    pb.add_argument("--cache_dir", default=None, help="Dataset cache dir (if supported).")
    pb.add_argument("--tensor_parallel_size", "--tp", dest="tensor_parallel_size", type=int, default=None, help="vLLM tensor parallel size.")

    pb.add_argument("--out", "--out_jsonl", dest="out", required=True, help="Output buckets.jsonl path.")
    pb.add_argument("--overwrite", action="store_true", help="Overwrite existing output file.")
    pb.add_argument("--runner_factory", default=None, help="Optional factory: 'pkg.mod:make_runner'.")
    pb.set_defaults(func=_cmd_build_buckets)

    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
