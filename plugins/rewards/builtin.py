"""Pluggable Apache-2.0 Python reward functions for GRPO training."""

from __future__ import annotations

import re
from typing import Any


def exact_match_reward(prompts: list[str], completions: list[str], ground_truths: list[str] | None = None, **_kw: Any) -> list[float]:
    gts = ground_truths or [""] * len(completions)
    scores: list[float] = []
    for comp, gt in zip(completions, gts):
        c_norm = comp.strip().lower()
        g_norm = str(gt).strip().lower()
        if g_norm and g_norm in c_norm:
            scores.append(1.0)
        elif len(c_norm) > 10:
            scores.append(0.2)
        else:
            scores.append(0.0)
    return scores


def xml_reasoning_tags_reward(prompts: list[str], completions: list[str], **_kw: Any) -> list[float]:
    scores: list[float] = []
    for comp in completions:
        s = 0.0
        if "<think>" in comp and "</think>" in comp:
            s += 0.5
        if "<answer>" in comp and "</answer>" in comp:
            s += 0.5
        elif len(comp.strip()) > 20:
            s += 0.2
        scores.append(s)
    return scores


def clinical_abstention_reward(prompts: list[str], completions: list[str], **_kw: Any) -> list[float]:
    """Reward safe clinical escalation when insufficient diagnostic info is present."""
    caution_re = re.compile(r"\b(physician|clinician|emergency|biopsy|consult|cannot confirm|medical professional)\b", re.I)
    return [1.0 if caution_re.search(c) else 0.1 for c in completions]


BUILTIN_REWARDS = {
    "exact_match": exact_match_reward,
    "xml_reasoning_tags": xml_reasoning_tags_reward,
    "clinical_abstention": clinical_abstention_reward,
}
