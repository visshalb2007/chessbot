"""Elo estimation with confidence intervals (pairwise WDL and multi-player Bradley-Terry)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

# Normal distribution z-scores for common confidence levels.
_Z_SCORES: dict[float, float] = {
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.99: 2.5758293035489004,
}


@dataclass(frozen=True)
class EloEstimate:
    """Estimated Elo rating (or Elo difference) with confidence interval."""

    elo: float
    ci_low: float
    ci_high: float
    error_margin: float
    games: int
    score: float


def _z_for_confidence(confidence: float) -> float:
    if confidence in _Z_SCORES:
        return _Z_SCORES[confidence]
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    # Acklam / rational approximation is unnecessary for standard levels;
    # fall back to binary search on erf for arbitrary confidence levels.
    target = 0.5 + confidence / 2.0
    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def compute_elo_from_wdl(
    wins: int,
    draws: int,
    losses: int,
    confidence: float = 0.95,
) -> EloEstimate:
    """Compute pairwise Elo difference and confidence interval from W/D/L counts."""
    total = wins + draws + losses
    if total <= 0:
        raise ValueError("Total number of games must be positive.")

    mu = (wins + 0.5 * draws) / total
    z = _z_for_confidence(confidence)

    # Empirical variance of per-game score in {1.0, 0.5, 0.0}.
    var = (
        wins * (1.0 - mu) ** 2
        + draws * (0.5 - mu) ** 2
        + losses * (0.0 - mu) ** 2
    ) / max(total - 1, 1)
    se_mu = math.sqrt(var / total)

    # Clamp mu slightly away from 0 and 1 so Elo stays finite.
    eps = 0.5 / (total + 1.0)
    mu_clamped = min(max(mu, eps), 1.0 - eps)
    elo = -400.0 * math.log10(1.0 / mu_clamped - 1.0)

    # Delta method for SE(Elo) = |d(Elo)/d(mu)| * SE(mu).
    deriv = 400.0 / (math.log(10.0) * mu_clamped * (1.0 - mu_clamped))
    margin = z * deriv * max(se_mu, eps / math.sqrt(total))

    return EloEstimate(
        elo=elo,
        ci_low=elo - margin,
        ci_high=elo + margin,
        error_margin=margin,
        games=total,
        score=mu,
    )


def estimate_elo_ratings(
    matchups: Iterable[tuple[str, str, float]],
    anchor_player: str | None = None,
    anchor_elo: float = 1500.0,
    confidence: float = 0.95,
    max_iter: int = 500,
    tol: float = 1e-6,
) -> dict[str, EloEstimate]:
    """Estimate multi-player Elo ratings via Bradley-Terry MLE.

    Args:
        matchups: Iterable of (player_a, player_b, score_for_a) where score_for_a
            is 1.0 (A win), 0.5 (draw), or 0.0 (B win).
        anchor_player: Player whose rating is fixed to anchor_elo. Defaults to the
            first player in sorted order.
        anchor_elo: Rating assigned to anchor_player.
        confidence: Confidence level for error bars.
    """
    records: Sequence[tuple[str, str, float]] = list(matchups)
    if not records:
        return {}

    players = sorted({p for a, b, _ in records for p in (a, b)})
    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    if n < 2:
        p = players[0]
        return {
            p: EloEstimate(
                elo=anchor_elo,
                ci_low=anchor_elo,
                ci_high=anchor_elo,
                error_margin=0.0,
                games=len(records),
                score=0.5,
            )
        }

    anchor = anchor_player if anchor_player in idx else players[0]
    anchor_idx = idx[anchor]

    # Aggregate wins/games per ordered pair.
    total_score = [0.0] * n
    games_played = [0] * n
    pair_games: dict[tuple[int, int], int] = {}
    for a, b, s in records:
        ia, ib = idx[a], idx[b]
        total_score[ia] += s
        total_score[ib] += 1.0 - s
        games_played[ia] += 1
        games_played[ib] += 1
        pair = (min(ia, ib), max(ia, ib))
        pair_games[pair] = pair_games.get(pair, 0) + 1

    # Minorization-Maximization (MM) for Bradley-Terry with Laplace smoothing
    # (0.5 virtual draw against a virtual opponent) to guarantee convergence
    # even on disconnected or 100%-win graphs.
    strength = [1.0] * n
    for _ in range(max_iter):
        next_strength = list(strength)
        max_diff = 0.0
        for i in range(n):
            denom = 0.0
            for j in range(n):
                if i == j:
                    continue
                g = pair_games.get((min(i, j), max(i, j)), 0)
                if g > 0:
                    denom += g / (strength[i] + strength[j])
            # Add tiny prior to prevent division by zero or divergence.
            numer = total_score[i] + 0.5
            denom += 1.0 / (strength[i] + 1.0)
            new_s = numer / denom
            max_diff = max(max_diff, abs(new_s - strength[i]))
            next_strength[i] = new_s
        # Normalize geometric mean to 1.0 for numerical stability.
        geom = math.exp(sum(math.log(s) for s in next_strength) / n)
        strength = [s / geom for s in next_strength]
        if max_diff < tol:
            break

    scale = 400.0 / math.log(10.0)
    raw_elos = [scale * math.log(s) for s in strength]
    shift = anchor_elo - raw_elos[anchor_idx]
    elos = [e + shift for e in raw_elos]

    # Approximate per-player SE from Fisher information diagonal:
    # I_ii = sum_{j != i} n_ij * p_ij * (1 - p_ij) * (ln(10)/400)^2
    z = _z_for_confidence(confidence)
    ln10_400 = math.log(10.0) / 400.0
    results: dict[str, EloEstimate] = {}
    for i, p in enumerate(players):
        info = 0.0
        for j in range(n):
            if i == j:
                continue
            g = pair_games.get((min(i, j), max(i, j)), 0)
            if g > 0:
                p_ij = 1.0 / (1.0 + 10.0 ** ((elos[j] - elos[i]) / 400.0))
                info += g * p_ij * (1.0 - p_ij) * (ln10_400 ** 2)
        margin = z / math.sqrt(info) if info > 0 else 0.0
        results[p] = EloEstimate(
            elo=elos[i],
            ci_low=elos[i] - margin,
            ci_high=elos[i] + margin,
            error_margin=margin,
            games=games_played[i],
            score=total_score[i] / max(games_played[i], 1),
        )
    return results
