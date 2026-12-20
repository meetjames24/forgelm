"""Phase 6 Blind A/B Chat Arena with persistent Elo rating updates."""

from __future__ import annotations

import random
from typing import Any, Optional

from sqlmodel import col, select

from lab.db import session_scope
from lab.models import ArenaMatch, ModelVersion, utcnow
from lab.training import generate_from_version


def update_elo(rating_a: float, rating_b: float, outcome_a: float, k: float = 32.0) -> tuple[float, float]:
    """Compute standard Elo ratings given outcome_a in {1.0 (win), 0.5 (tie), 0.0 (loss)}."""
    exp_a = 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))
    exp_b = 1.0 - exp_a
    outcome_b = 1.0 - outcome_a
    new_a = round(rating_a + k * (outcome_a - exp_a), 2)
    new_b = round(rating_b + k * (outcome_b - exp_b), 2)
    return new_a, new_b


def create_blind_battle(
    prompt: str,
    version_a_id: Optional[str] = None,
    version_b_id: Optional[str] = None,
    max_tokens: int = 96,
    randomize_sides: bool = True,
) -> dict[str, Any]:
    with session_scope() as session:
        all_mvs = [
            mv
            for mv in session.exec(select(ModelVersion)).all()
            if mv.local_path
        ]
        if len(all_mvs) < 2:
            raise ValueError("Need at least 2 local ModelVersions for a blind Arena match")

        if version_a_id and version_b_id:
            ids = [version_a_id, version_b_id]
        else:
            picked = random.sample(all_mvs, 2)
            ids = [picked[0].id, picked[1].id]

    if randomize_sides and random.random() < 0.5:
        ids.reverse()

    gen_a = generate_from_version(ids[0], prompt=prompt, max_tokens=max_tokens)
    gen_b = generate_from_version(ids[1], prompt=prompt, max_tokens=max_tokens)

    with session_scope() as session:
        match = ArenaMatch(
            prompt=prompt,
            version_a_id=ids[0],
            version_b_id=ids[1],
            response_a=gen_a["response"],
            response_b=gen_b["response"],
            latency_a_ms=gen_a["latency_ms"],
            latency_b_ms=gen_b["latency_ms"],
            winner="pending",
        )
        session.add(match)
        session.commit()
        session.refresh(match)

    # Return BLIND payload (model IDs intentionally omitted until vote is cast!)
    return {
        "match_id": match.id,
        "prompt": match.prompt,
        "response_a": match.response_a,
        "response_b": match.response_b,
        "latency_a_ms": match.latency_a_ms,
        "latency_b_ms": match.latency_b_ms,
        "winner": "pending",
    }


def record_arena_vote(match_id: str, winner: str) -> dict[str, Any]:
    if winner not in ("a", "b", "tie"):
        raise ValueError("winner must be 'a', 'b', or 'tie'")

    outcome_a = 1.0 if winner == "a" else (0.0 if winner == "b" else 0.5)

    with session_scope() as session:
        match = session.get(ArenaMatch, match_id)
        if not match:
            raise ValueError(f"ArenaMatch {match_id} not found")
        if match.winner != "pending":
            raise ValueError(f"ArenaMatch {match_id} already voted ({match.winner})")

        mv_a = session.get(ModelVersion, match.version_a_id)
        mv_b = session.get(ModelVersion, match.version_b_id)
        if not mv_a or not mv_b:
            raise ValueError("ArenaMatch references missing ModelVersion")

        old_a, old_b = mv_a.elo_rating, mv_b.elo_rating
        new_a, new_b = update_elo(old_a, old_b, outcome_a)

        mv_a.elo_rating = new_a
        mv_b.elo_rating = new_b
        if winner == "a":
            mv_a.arena_wins += 1
            mv_b.arena_losses += 1
        elif winner == "b":
            mv_b.arena_wins += 1
            mv_a.arena_losses += 1
        else:
            mv_a.arena_ties += 1
            mv_b.arena_ties += 1

        match.winner = winner
        match.elo_delta_a = round(new_a - old_a, 2)
        match.elo_delta_b = round(new_b - old_b, 2)
        match.voted_at = utcnow()

        session.add(mv_a)
        session.add(mv_b)
        session.add(match)
        session.commit()

        return {
            "match_id": match.id,
            "winner": winner,
            "model_a": {
                "id": mv_a.id,
                "name": mv_a.name,
                "elo_rating": new_a,
                "elo_delta": match.elo_delta_a,
            },
            "model_b": {
                "id": mv_b.id,
                "name": mv_b.name,
                "elo_rating": new_b,
                "elo_delta": match.elo_delta_b,
            },
        }


def elo_standings() -> list[dict[str, Any]]:
    with session_scope() as session:
        rows = list(
            session.exec(select(ModelVersion).order_by(col(ModelVersion.elo_rating).desc())).all()
        )
    return [
        {
            "id": r.id,
            "name": r.name,
            "stage": r.stage,
            "quant_format": r.quant_format,
            "elo_rating": round(r.elo_rating, 1),
            "wins": r.arena_wins,
            "losses": r.arena_losses,
            "ties": r.arena_ties,
        }
        for r in rows
    ]
