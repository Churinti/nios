"""Leaderboard helpers for benchmark results."""

from __future__ import annotations

from nios.benchmark.harness import LeaderboardEntry


def format_leaderboard(entries: list[LeaderboardEntry]) -> str:
    """Format leaderboard entries as a text table."""
    lines = ["Rank  Decoder            Dataset          Accuracy  Kappa  p-value"]
    for e in entries:
        lines.append(
            f"{e.rank:>4}  {e.decoder_name:<18} {e.dataset_id:<16} "
            f"{e.accuracy:>8.4f}  {e.kappa:>5.4f}  {e.p_value:>7.4f}"
        )
    return "\n".join(lines)