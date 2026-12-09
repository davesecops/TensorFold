"""Matrix configuration, verbatim prompt archetypes, rotating arm schedules, and canonical token hashing."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

from .qualification import (
    DEFAULT_MAX_CONTEXT,
    FULL_MIN_REPEATS,
    FULL_MIN_SAMPLED_SEEDS,
    PROFILE_BASE_MAX_TOKENS,
    WORKER_GREEDY_TEMP_F32,
    check_cell_prompt_cap_consistency,
    conf_truncation_enabled,
    evaluate_full_scope_qualification,
    is_greedy_temperature,
    min_p_enabled,
    reconcile_effective_budgets,
    recover_context_limits,
    to_worker_f32,
    top_p_truncation_enabled,
)

ARM_ORDER: Tuple[str, ...] = ("target-only", "fork-argmax", "fork-crn", "upstream-6322")
FORK_ARMS: Tuple[str, ...] = ("target-only", "fork-argmax", "fork-crn")
BUILTIN_PROMPT_IDS: Tuple[str, ...] = ("dijkstra_code", "roofline_prose", "prose_seeded", "reasoning_think")
DEFAULT_SEEDS: Tuple[int, ...] = (42, 1337, 9001)
DEFAULT_CONF_THRESH: float = 0.5
SEED_MIN: int = 0
SEED_MAX: int = (1 << 64) - 1
RECEIPT_PROMPTS_PATH = Path(__file__).resolve().parents[2] / "receipt_prompts.json"


def validate_seed(value: object) -> int:
    """Validate that a sampling seed is an integer within the unsigned 64-bit wire range [0, 2^64-1]."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"seed must be an integer in [{SEED_MIN}, {SEED_MAX}], got {value!r}")
    if value < SEED_MIN or value > SEED_MAX:
        raise ValueError(f"seed {value} is outside representable u64 wire range [{SEED_MIN}, {SEED_MAX}]")
    return int(value)

DIJKSTRA_PROMPT = (
    "Write a clean, self-contained Python implementation of Dijkstra's shortest path algorithm using heapq, "
    "returning both shortest distances and predecessor links for path reconstruction."
)
ROOFLINE_PROMPT = (
    "Explain the roofline model for GPU memory bandwidth versus compute intensity in clear technical terms, "
    "including how arithmetic intensity determines whether decode or prefill is memory-bound."
)
REASONING_PROMPT = (
    "A batched speculative decoder proposes 8 draft tokens per round and accepts an average of 5.2 drafts. "
    "Target verification takes 18.4 ms, drafting takes 4.1 ms, and KV ingest takes 0.9 ms per round. "
    "Compute tokens per round, net tok/s, and the break-even acceptance count against a 22.0 ms target-only step."
)
FALLBACK_PROSE_SEEDED = "Describe a lighthouse during a winter storm in four vivid sentences."


@dataclass(frozen=True)
class PromptSpec:
    """Single prompt archetype with verbatim text, chat/think flags, and token cap."""

    prompt_id: str
    archetype: str
    text: str
    max_tokens: int
    use_chat: bool = True
    think: bool = False
    source: str = "builtin"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SweepCell:
    """Single (prompt, temperature, sampling, confidence-threshold) evaluation cell."""

    cell_id: str
    prompt_id: str
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    conf_thresh: float
    max_tokens: int
    seeds: Tuple[int, ...]
    label: str
    control_seed_pair: Optional[Tuple[int, int]] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        d["control_seed_pair"] = list(self.control_seed_pair) if self.control_seed_pair else None
        return d


@dataclass(frozen=True)
class MatrixSpec:
    """Complete 4-arm temperature-sweep matrix specification."""

    profile: str
    arms: Tuple[str, ...]
    prompts: Tuple[PromptSpec, ...]
    cells: Tuple[SweepCell, ...]
    repeats: int
    warmup_tokens: int
    rotation_granularity: str

    def to_dict(self) -> dict:
        return {
            "profile": self.profile,
            "arms": list(self.arms),
            "prompts": [p.to_dict() for p in self.prompts],
            "cells": [c.to_dict() for c in self.cells],
            "repeats": self.repeats,
            "warmup_tokens": self.warmup_tokens,
            "rotation_granularity": self.rotation_granularity,
        }


def token_sha256(token_ids: Sequence[int]) -> str:
    """Compute canonical SHA-256 of comma-separated decimal token IDs matching native engine contract."""
    payload = ",".join(str(int(t)) for t in token_ids).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def rotated_arms(round_idx: int, arms: Sequence[str] = ARM_ORDER) -> Tuple[str, ...]:
    """Return arms cyclically rotated by round index to balance thermal and page-cache order effects."""
    n = len(arms)
    if n == 0:
        return ()
    shift = round_idx % n
    return tuple(arms[shift:]) + tuple(arms[:shift])


def load_receipt_prose_seeded(pack_path: Path = RECEIPT_PROMPTS_PATH) -> Tuple[str, int, int, int]:
    """Load verbatim prose_seeded prompt, max_tokens, seed, and control_seed from tools/receipt_prompts.json."""
    if not pack_path.is_file():
        return FALLBACK_PROSE_SEEDED, 64, 424242, 989898
    data = json.loads(pack_path.read_text(encoding="utf-8"))
    for item in data.get("prompts", []):
        if item.get("id") == "prose_seeded":
            msgs = item.get("messages") or []
            text = str(msgs[0].get("content", FALLBACK_PROSE_SEEDED)) if msgs else FALLBACK_PROSE_SEEDED
            return (
                text,
                int(item.get("max_tokens", 64)),
                int(item.get("seed", 424242)),
                int(item.get("control_seed", 989898)),
            )
    return FALLBACK_PROSE_SEEDED, 64, 424242, 989898


def _temperature_regimes(conf_thresh: float, selected_temps: Optional[Iterable[float]]) -> Tuple[dict, ...]:
    """Build the canonical temperature regimes, including T=1.0 without and with confidence-head truncation."""
    all_regimes = (
        {
            "key": "t0.0",
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "conf_thresh": 0.0,
            "label": "T=0.0 greedy",
        },
        {
            "key": "t0.2",
            "temperature": 0.2,
            "top_p": 0.95,
            "top_k": 0,
            "min_p": 0.0,
            "conf_thresh": 0.0,
            "label": "T=0.2 top_p=0.95",
        },
        {
            "key": "t0.6",
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 0,
            "min_p": 0.0,
            "conf_thresh": 0.0,
            "label": "T=0.6 top_p=0.95",
        },
        {
            "key": "t0.8",
            "temperature": 0.8,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.0,
            "conf_thresh": 0.0,
            "label": "T=0.8 top_p=0.95 top_k=40",
        },
        {
            "key": "t1.0_noconf",
            "temperature": 1.0,
            "top_p": 0.99,
            "top_k": 0,
            "min_p": 0.0,
            "conf_thresh": 0.0,
            "label": "T=1.0 top_p=0.99 min_p=0 conf=off",
        },
        {
            "key": "t1.0_conf",
            "temperature": 1.0,
            "top_p": 0.99,
            "top_k": 0,
            "min_p": 0.0,
            "conf_thresh": float(conf_thresh),
            "label": f"T=1.0 top_p=0.99 min_p=0 conf={conf_thresh:.2f}",
        },
    )
    if selected_temps is None:
        return all_regimes
    wanted = {round(float(t), 4) for t in selected_temps}
    return tuple(r for r in all_regimes if round(float(r["temperature"]), 4) in wanted)


def build_matrix_spec(
    *,
    profile: str = "full",
    arms: Sequence[str] = ARM_ORDER,
    temperatures: Optional[Sequence[float]] = None,
    prompt_filter: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    repeats: Optional[int] = None,
    max_tokens: Optional[int] = None,
    conf_thresh: float = DEFAULT_CONF_THRESH,
    long_reasoning_tokens: int = 0,
    rotation_granularity: str = "round",
    receipt_pack_path: Path = RECEIPT_PROMPTS_PATH,
) -> MatrixSpec:
    """Construct a validated, configurable 4-arm temperature-sweep matrix specification."""
    if profile not in ("full", "smoke"):
        raise ValueError(f"unsupported profile: {profile!r}")
    if rotation_granularity not in ("round", "cell"):
        raise ValueError(f"unsupported rotation_granularity: {rotation_granularity!r}")
    if conf_truncation_enabled(conf_thresh) is not True:
        raise ValueError(
            f"conf_thresh must be a positive worker-f32 value in (0.0, 1.0] (got {conf_thresh!r}; "
            f"effective f32={to_worker_f32(conf_thresh)!r})"
        )

    base_max_tokens = int(max_tokens) if max_tokens is not None else PROFILE_BASE_MAX_TOKENS[profile]
    if base_max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    n_repeats = int(repeats) if repeats is not None else 3
    if n_repeats < 1:
        raise ValueError("repeats must be >= 1")
    raw_seeds = [validate_seed(s) for s in (seeds if seeds is not None else DEFAULT_SEEDS)]
    sampled_seeds = tuple(dict.fromkeys(raw_seeds))
    if len(sampled_seeds) < 2:
        raise ValueError("sampled seeds must include at least 2 distinct values")

    prose_text, receipt_max_tokens, receipt_seed, receipt_ctrl_seed = load_receipt_prose_seeded(receipt_pack_path)
    prose_max = min(base_max_tokens, receipt_max_tokens) if profile == "smoke" else base_max_tokens

    prompt_list = [
        PromptSpec("dijkstra_code", "low_entropy_code", DIJKSTRA_PROMPT, base_max_tokens, True, False, "builtin"),
        PromptSpec("roofline_prose", "technical_prose", ROOFLINE_PROMPT, base_max_tokens, True, False, "builtin"),
        PromptSpec("prose_seeded", "creative_prose", prose_text, prose_max, True, False, "tf-receipt-v1"),
        PromptSpec("reasoning_think", "reasoning_think", REASONING_PROMPT, base_max_tokens, True, True, "builtin"),
    ]
    if long_reasoning_tokens > 0:
        prompt_list.append(
            PromptSpec(
                "reasoning_think_long",
                "reasoning_think_long",
                REASONING_PROMPT,
                int(long_reasoning_tokens),
                True,
                True,
                "builtin",
            )
        )

    if prompt_filter:
        allowed = set(prompt_filter)
        prompt_list = [p for p in prompt_list if p.prompt_id in allowed]
    if not prompt_list:
        raise ValueError("prompt selection produced zero prompts")

    regimes = _temperature_regimes(conf_thresh, temperatures)
    if not regimes:
        raise ValueError("temperature selection produced zero regimes")

    def _prose_t08_seeds() -> Tuple[int, ...]:
        extra = [s for s in sampled_seeds if s not in (receipt_seed, receipt_ctrl_seed)]
        return (receipt_seed, receipt_ctrl_seed, *(extra[: max(1, len(sampled_seeds) - 2)]))

    cells = []
    for prompt in prompt_list:
        for reg in regimes:
            temp = float(reg["temperature"])
            if temp <= 0.0:
                cell_seeds = (sampled_seeds[0],)
                ctrl_pair = None
            elif prompt.prompt_id == "prose_seeded" and round(temp, 4) == 0.8:
                cell_seeds = _prose_t08_seeds()
                ctrl_pair = (receipt_seed, receipt_ctrl_seed)
            else:
                cell_seeds = sampled_seeds
                ctrl_pair = None
            cells.append(
                SweepCell(
                    cell_id=f"{prompt.prompt_id}__{reg['key']}",
                    prompt_id=prompt.prompt_id,
                    temperature=temp,
                    top_p=float(reg["top_p"]),
                    top_k=int(reg["top_k"]),
                    min_p=float(reg["min_p"]),
                    conf_thresh=float(reg["conf_thresh"]),
                    max_tokens=prompt.max_tokens,
                    seeds=tuple(cell_seeds),
                    label=reg["label"],
                    control_seed_pair=ctrl_pair,
                )
            )
        # Also include the exact tf-receipt-v1 prose_seeded cell (T=0.8, top_p=1.0, top_k=0) when T=0.8 is active.
        if prompt.prompt_id == "prose_seeded" and any(round(float(r["temperature"]), 4) == 0.8 for r in regimes):
            receipt_tok_cap = min(base_max_tokens, receipt_max_tokens) if (profile == "smoke" or max_tokens is not None) else receipt_max_tokens
            cells.append(
                SweepCell(
                    cell_id="prose_seeded__t0.8_receipt",
                    prompt_id=prompt.prompt_id,
                    temperature=0.8,
                    top_p=1.0,
                    top_k=0,
                    min_p=0.0,
                    conf_thresh=0.0,
                    max_tokens=receipt_tok_cap,
                    seeds=_prose_t08_seeds(),
                    label="T=0.8 tf-receipt-v1 prose_seeded",
                    control_seed_pair=(receipt_seed, receipt_ctrl_seed),
                )
            )

    return MatrixSpec(
        profile=profile,
        arms=tuple(arms),
        prompts=tuple(prompt_list),
        cells=tuple(cells),
        repeats=n_repeats,
        warmup_tokens=min(8, base_max_tokens),
        rotation_granularity=rotation_granularity,
    )
