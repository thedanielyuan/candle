"""Join the two hourly experiments at their common price close for the front page."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from . import fmt


def explain_move(market: Mapping) -> str:
    """Price and initiated volume are observations, never proof of a news catalyst."""
    hour, four = market.get("change_1h"), market.get("change_4h")
    buyers = market.get("buyer_share_4h")
    parts = []
    if four is not None:
        if abs(four) < 0.0001:
            parts.append("Bitcoin was flat over four hours.")
        else:
            verb = "rose" if four > 0 else "fell"
            move = f"Bitcoin {verb} {fmt.pct(abs(four), 2)} in 4h"
            if hour is not None and hour * four < 0 and abs(hour) >= 0.0001:
                move += f" but {'rose' if hour > 0 else 'fell'} {fmt.pct(abs(hour), 2)} in the last hour"
            parts.append(move + ".")
    elif hour is not None:
        parts.append(f"Bitcoin moved {fmt.signed_pct(hour, 2)} in the last hour.")
    if buyers is not None:
        if abs(buyers - .5) < .005:
            parts.append("Buying and selling pressure were evenly split over 4h.")
        else:
            side = "Buyers" if buyers > .5 else "Sellers"
            parts.append(f"{side} initiated {fmt.pct(max(buyers, 1 - buyers))} of 4h volume.")
    elif (volume := market.get("volume_ratio")) is not None:
        parts.append(f"24h volume was {fmt.number(volume, 2)}× its monthly median.")
    return " ".join(parts) or "Recent market data is incomplete."


def explain_outlook(market: Mapping, estimate: Mapping | None) -> str:
    """Explain the observable move separately from how the model uses it."""
    if not estimate or estimate.get("method") not in {"Logit and reversal", "Symmetric reversal"}:
        return explain_move(market)
    hours = estimate["hours"]
    move = market.get(f"change_{hours}h")
    if move is None or abs(move) < .0001:
        return explain_move(market)
    p = estimate["prob_up"]
    side = "rose" if move > 0 else "fell"
    action = "a pullback" if move > 0 else "a rebound"
    if hours == 4 and (buyers := market.get("buyer_share_4h")) is not None:
        who = "buyers" if buyers >= .5 else "sellers"
        share = fmt.pct(max(buyers, 1 - buyers))
        context = f"Bitcoin {side} {fmt.pct(abs(move), 2)} in 4h with {who} initiating {share} of volume."
    else:
        context = f"Bitcoin {side} {fmt.pct(abs(move), 2)} in {hours}h."
    if abs(p - .5) < .005:
        return f"{context} The model sees little edge either way."
    if (move > 0) == (p < .5):
        old = estimate.get("previous_prob_up")
        if hours == 4 and old is not None:
            # v2 is an equal-weight blend. Recover the reversal component from the two saved odds.
            reversal = 2 * p - old
            chance = reversal if move < 0 else 1 - reversal
            other = old if move < 0 else 1 - old
            if min(chance, other) > .5:
                return f"{context} Both models lean toward {action}."
            if chance > .5:
                return f"{context} The reversal model tips the odds toward {action}."
        if hours == 24:
            return f"{context} The model favors a reversal of the last day’s move."
        return f"{context} The price and volume model favors {action}."
    return f"{context} The model leans toward a continuation."


def hourly_view(market: Mapping, direction: Mapping | None, intraday: Mapping | None, now: datetime) -> dict:
    """Keep each probability paired with its own target, including if only one model ran."""
    estimates = {h["hours"]: h for h in (direction or {}).get("horizons", [])}
    moves = {h["hours"]: h for h in (intraday or {}).get("horizons", [])}
    windows = []
    for hours in sorted(estimates.keys() | moves.keys()):
        estimate, watch = estimates.get(hours), moves.get(hours)
        target = (estimate or watch)["target_time"]
        if estimate and watch and target != watch["target_time"]:
            raise ValueError("Hourly direction and warning targets disagree")
        p = estimate["prob_up"] if estimate else None
        label = "Direction unavailable"
        if p is not None:
            if p >= .60 or p <= .40:
                label = "Upward signal" if p > .5 else "Downward signal"
            elif abs(p - .5) < .005:
                label = "Nearly even odds"
            else:
                label = "Slight upward lean" if p > .5 else "Slight downward lean"
        if estimate:
            label = estimate.get("verdict", label)
        active = [side for side in ("pump", "dump") if watch and watch.get("warn_" + side)]
        windows.append({
            "hours": hours, "end": target, "expired": datetime.fromisoformat(target) <= now,
            "reason": explain_outlook(market, estimate), "direction": estimate, "watch": watch, "label": label, "alerts": active,
        })
    # Prefer a time-sensitive active warning, otherwise the four-hour model with the best hit rate.
    selected = min(windows, key=lambda w: (w["expired"], not w["alerts"],
                   w["hours"] if w["alerts"] else abs(w["hours"] - 4)), default=None)
    return {"windows": windows, "selected": selected["hours"] if selected else None, "why": explain_move(market)}
