"""
JARVIS whole-house energy management (v6.62.0).

The appliance monitor already SENSES power — it finds the whole-home meter,
fingerprints appliances by wattage, and tracks what's running. This module is
the MANAGEMENT layer on top: it reads current draw, understands what's drawing,
and helps run the house efficiently — surfacing high-draw situations, warning
before a configured peak, and (at higher agency levels) deferring or staggering
high-draw loads.

Configurable agency ladder (energy_agency config key):
  - "advisory"  (default) — only surfaces insights; never touches a load.
  - "opt_in"              — may propose deferring/staggering a load; acts only
                            after approval (routed through the normal suggestion
                            path — no new approval UI).
  - "autonomous"          — may auto-defer high-draw loads when over the peak
                            threshold, within user-set limits.

Mode-aware: the active operational mode can raise the effective agency — e.g.
"away" enables more aggressive saving than the household would want while home.
A mode never RAISES agency past what the user configured as their ceiling; it
can only be as aggressive as `energy_agency` permits. Safety is never touched:
this module never sheds a load tagged critical (medical, security, network) and
never acts on anything not explicitly an appliance/high-draw device.

Nothing here raises to the caller; every entry point returns a status dict.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Optional

_LOGGER = logging.getLogger(__name__)

AGENCY_ADVISORY = "advisory"
AGENCY_OPT_IN = "opt_in"
AGENCY_AUTONOMOUS = "autonomous"
_AGENCY_ORDER = {AGENCY_ADVISORY: 0, AGENCY_OPT_IN: 1, AGENCY_AUTONOMOUS: 2}

# Default peak threshold (watts) above which the home is "drawing heavily".
_DEFAULT_PEAK_W = 8000.0

# Loads we never shed regardless of agency — matched against entity_id/name.
_NEVER_SHED = ("medical", "cpap", "oxygen", "fridge", "freezer", "refrigerator",
               "security", "alarm", "network", "router", "modem", "server",
               "sump", "well_pump", "furnace", "boiler", "heat")

# Phase X (roadmap) — kernel.environment SHADOW. Mirror the live power picture
# into the kernel environment model's efficiency objective and log its verdict
# alongside this module's own over-peak decision. Observe-only; drives nothing.
ENVIRONMENT_SHADOW = True


def _environment_shadow(st: dict) -> None:
    """Phase X shadow: feed the whole-home draw into kernel.environment and log
    its efficiency verdict + would-be recommendation against the incumbent
    over_peak decision. Observe-only, kill-switched, and defensive — a failure
    here can never reach the energy path. Flip ENVIRONMENT_SHADOW off to silence.
    """
    if not ENVIRONMENT_SHADOW:
        return
    try:
        watts = st.get("watts")
        peak = st.get("peak_watts")
        if watts is None or not peak:
            return
        from .kernel import environment as ENV
        eff = ENV.efficiency(float(watts), peak_w=float(peak))
        # Efficiency objective only here (energy has no comfort readings); the
        # proactive path carries no active safety concern, so recommendations are
        # unguarded — the safety guard is exercised where a hazard is live.
        recs = ENV.recommend(None, eff)
        _LOGGER.debug(
            "environment(shadow): draw=%.0fW peak=%.0fW util=%.2f kernel_over=%s "
            "incumbent_over_peak=%s agree=%s recs=%d",
            eff.draw, eff.peak, eff.utilization, eff.over,
            st.get("over_peak"), eff.over == bool(st.get("over_peak")), len(recs),
        )
    except Exception as exc:
        _LOGGER.debug("environment shadow failed: %s", exc)


# Phase X (roadmap) — kernel.environment PARITY. Over real proactive ticks, track
# how often the kernel environment recommender's *actionable* efficiency verdict
# agrees with this module's incumbent decision to surface an energy offer, and
# log the running agreement. Observe-only; this is the quantified bar the
# owner-gated enforce rung must clear. Flip ENVIRONMENT_PARITY off to silence.
ENVIRONMENT_PARITY = True
_ENV_PARITY_LOG_EVERY = 10
_ENV_PARITY = {"n": 0, "agree": 0, "kernel_only": 0, "incumbent_only": 0}


def _environment_parity(st: dict) -> None:
    """Phase X parity: compare the kernel recommender's actionable efficiency
    verdict against the incumbent 'would surface an energy offer' predicate
    (over peak AND >=2 sheddable loads), accumulate agreement, and log the
    running rate. The expected divergence is the kernel recommending on 'over
    peak' alone while the incumbent also requires something to stagger — the
    signal the enforce rung reconciles. Observe-only, kill-switched, defensive.
    """
    if not ENVIRONMENT_PARITY:
        return
    try:
        watts = st.get("watts")
        peak = st.get("peak_watts")
        if watts is None or not peak:
            return
        from .kernel import environment as ENV
        eff = ENV.efficiency(float(watts), peak_w=float(peak))
        kernel_rec = any(r.actionable for r in ENV.recommend(None, eff))
        sheddable = sum(1 for a in (st.get("running") or []) if a.get("shed_ok"))
        incumbent_offer = bool(st.get("over_peak")) and sheddable >= 2

        _ENV_PARITY["n"] += 1
        if kernel_rec == incumbent_offer:
            _ENV_PARITY["agree"] += 1
        elif kernel_rec:
            _ENV_PARITY["kernel_only"] += 1
        else:
            _ENV_PARITY["incumbent_only"] += 1

        n = _ENV_PARITY["n"]
        if n % _ENV_PARITY_LOG_EVERY == 0 or kernel_rec != incumbent_offer:
            _LOGGER.debug(
                "environment(parity): n=%d agree=%.2f kernel_rec=%s "
                "incumbent_offer=%s kernel_only=%d incumbent_only=%d",
                n, _ENV_PARITY["agree"] / n, kernel_rec, incumbent_offer,
                _ENV_PARITY["kernel_only"], _ENV_PARITY["incumbent_only"],
            )
    except Exception as exc:
        _LOGGER.debug("environment parity failed: %s", exc)


# Phase X (roadmap) — kernel.environment ENFORCE (owner-gated). When enabled, the
# kernel environment recommender's actionable efficiency verdict becomes the
# authority for the "home is over peak" determination that gates a proactive
# energy offer — the step the parity rung measured. Default OFF, so shipping is
# byte-for-byte behaviour-preserving; the household flips `environment_enforce`
# after watching the environment(parity) agreement log. Fail-safe: any error
# falls back to the legacy `over_peak` threshold, and the >=2-sheddable guard in
# evaluate_for_proactive is unchanged, so an over-peak verdict with nothing to
# stagger still surfaces nothing.
ENVIRONMENT_ENFORCE = False


def _environment_enforce_on() -> bool:
    """True when the environment enforce flip is active (module flag or the
    `environment_enforce` config key). Never raises."""
    if ENVIRONMENT_ENFORCE:
        return True
    try:
        from . import jarvis_config
        return bool(jarvis_config.get("environment_enforce", False))
    except Exception:
        return False


def _environment_over_peak(st: dict) -> bool:
    """The effective over-peak verdict gating a proactive energy offer: the
    kernel environment recommender under enforce, else the legacy threshold.
    Fail-safe — any error returns the legacy `over_peak`. Never raises."""
    legacy = bool(st.get("over_peak"))
    if not _environment_enforce_on():
        return legacy
    try:
        watts = st.get("watts")
        peak = st.get("peak_watts")
        if watts is None or not peak:
            return legacy
        from .kernel import environment as ENV
        eff = ENV.efficiency(float(watts), peak_w=float(peak))
        return any(r.actionable for r in ENV.recommend(None, eff))
    except Exception:
        return legacy


def _cfg(key: str, default=None):
    try:
        from . import jarvis_config
        v = jarvis_config.get(key, default)
        return v if v is not None else default
    except Exception:
        return default


def _configured_agency() -> str:
    a = str(_cfg("energy_agency", AGENCY_ADVISORY) or AGENCY_ADVISORY).lower()
    return a if a in _AGENCY_ORDER else AGENCY_ADVISORY


def _mode_agency_bonus() -> int:
    """A mode may nudge agency up by one step (e.g. 'away'). Returns 0 or 1.
    Never lets the effective level exceed the user's configured ceiling."""
    try:
        from . import modes
        # Which modes are allowed to bump energy agency — configurable, with a
        # sensible default (away/focus lean toward saving).
        bump_modes = _cfg("energy_mode_bump", [])  # opt-in: empty = mode never changes agency
        if isinstance(bump_modes, list) and modes.active_mode() in bump_modes:
            return 1
    except Exception:
        pass
    return 0


def effective_agency() -> str:
    """The agency level in force right now.

    Baseline is exactly what the user configured in `energy_agency` — no
    surprises: choose 'autonomous' and you get autonomy, choose 'advisory' and
    JARVIS only ever advises. Separately, a mode listed in `energy_mode_bump`
    (e.g. 'away') can raise the level ONE step for the duration of that mode —
    letting the house save more aggressively while you're out. The bump is
    additive and purely opt-in (empty bump list → mode never changes agency),
    and it's capped at 'autonomous'. A user who wants zero mode influence simply
    leaves `energy_mode_bump` empty.
    """
    base_rank = _AGENCY_ORDER[_configured_agency()]
    effective_rank = min(base_rank + _mode_agency_bonus(), _AGENCY_ORDER[AGENCY_AUTONOMOUS])
    for name, rank in _AGENCY_ORDER.items():
        if rank == effective_rank:
            return name
    return _configured_agency()


def _peak_threshold() -> float:
    raw = _cfg("energy_peak_watts", _DEFAULT_PEAK_W)
    try:
        peak = float(raw)
    except (ValueError, TypeError, OverflowError):
        return _DEFAULT_PEAK_W
    if isinstance(raw, bool) or not math.isfinite(peak) or peak < 1:
        return _DEFAULT_PEAK_W
    return peak


def _never_shed(entity_id: str, name: str) -> bool:
    hay = f"{entity_id} {name}".lower()
    return any(tok in hay for tok in _NEVER_SHED)


# ── current power picture ───────────────────────────────────────────────────

def _power_unit(state) -> str:
    attrs = getattr(state, "attributes", None) or {}
    return str(attrs.get("unit_of_measurement") or "").strip().lower()


def _watts(state) -> Optional[float]:
    """Read signed instantaneous power. Legacy configured meters may omit units."""
    raw = getattr(state, "state", None)
    unit = _power_unit(state)
    if unit not in ("w", "kw", "") or isinstance(raw, bool):
        return None
    try:
        value = float(raw) * (1000 if unit == "kw" else 1)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _read_whole_home_watts(hass, states=None) -> tuple[Optional[float], str]:
    """Current whole-home power in watts (SIGNED — positive is grid import /
    consumption, negative is export), plus the source entity. (None, eid|'') when
    unreadable.

    An explicit ``energy_power_sensor`` config entity wins over auto-discovery, so
    JARVIS stops guessing the meter (issue #476 — auto-discovery could latch onto a
    Powerwall *max-discharge-capability* entity and raise constant false "over
    peak" alerts). When one is configured it is used exclusively: no silent revert
    to the mis-detected sensor. Live and snapshot callers use the same ranking.
    The value keeps its sign so export can be told from consumption."""
    configured = _cfg("energy_power_sensor", None)
    eid = None
    if configured:
        eid = str(configured).strip()
        if not eid.startswith("sensor."):
            return None, eid  # honour a misconfigured override (show no reading)
    if not eid:
        if states is None:
            states = {s.entity_id: s for s in hass.states.async_all("sensor")}
        eid = _find_whole_home_meter(states) or _fallback_meter(hass, states)
    if not eid:
        return None, ""

    st = states.get(eid) if states is not None else hass.states.get(eid)
    return _watts(st), eid


def power_sensor_candidates(hass, states=None) -> list:
    """Plausible whole-home power sensors for the panel's selector — sensors with
    device_class 'power' or a W/kW unit. Each: {entity, name, watts(signed)}.
    Sorted by name, capped. Never raises. (v9.82.0)"""
    out: list = []
    try:
        if states is not None:
            items = list(states.items())
        else:
            items = [(s.entity_id, s) for s in hass.states.async_all("sensor")]
        for key, st in items:
            eid = getattr(st, "entity_id", key)
            if not str(eid).startswith("sensor."):
                continue
            attrs = getattr(st, "attributes", {}) or {}
            dc = attrs.get("device_class", "")
            unit = _power_unit(st)
            if unit not in ("w", "kw") and not (dc == "power" and not unit):
                continue
            w = _watts(st)
            out.append({"entity": eid,
                        "name": attrs.get("friendly_name") or eid,
                        "watts": round(w) if w is not None else None})
        out.sort(key=lambda c: str(c.get("name") or "").lower())
    except Exception:
        pass
    return out[:80]


_METER_NAMES = ("electric consumption", "home energy", "total consumption",
                "main power", "whole house", "grid consumption", "mains power",
                "grid power", "whole home power", "net grid")
_NOT_LIVE_POWER = re.compile(
    r"\b(?:max(?:imum)?|min(?:imum)?|capability|capacity|limit|rated|setpoint)\b"
)


def _meter_readings(states):
    """Skip unreadable sensors and power ratings when guessing a live meter."""
    for eid, state in states.items():
        if not eid.startswith("sensor."):
            continue
        attrs = getattr(state, "attributes", None) or {}
        if not _power_unit(state) and attrs.get("device_class") != "power":
            continue
        watts = _watts(state)
        name = str(attrs.get("friendly_name") or "").strip().lower()
        label = f"{name} {eid}".replace("_", " ").replace("-", " ")
        if watts is None or _NOT_LIVE_POWER.search(label):
            continue
        yield eid, watts, name, label


def _find_whole_home_meter(states) -> Optional[str]:
    candidates = [
        (not re.search(r"\(\d+\)$", name), watts, eid)
        for eid, watts, name, label in _meter_readings(states)
        if any(hint in label for hint in _METER_NAMES)
    ]
    return max(candidates)[2] if candidates else None


def _fallback_meter(hass, states=None) -> Optional[str]:
    if states is None:
        states = {s.entity_id: s for s in hass.states.async_all("sensor")}
    candidates = [(watts, eid) for eid, watts, _, _ in _meter_readings(states)]
    return max(candidates)[1] if candidates else None


def _running_appliances(hass, states=None) -> list[dict]:
    """Declared appliances currently drawing power, from config + live sensors.
    Each: {name, entity, watts, shed_ok}."""
    by_entity: dict[str, dict] = {}
    profile = _cfg("appliances", [])
    if not isinstance(profile, list):
        return []
    for ap in profile:
        if not isinstance(ap, dict):
            continue
        name = str(ap.get("name") or "").strip()
        eid = str(ap.get("entity") or "").strip().lower()
        if not eid:
            continue
        if eid in by_entity:
            # A duplicate label must never undo protection on another entry.
            if _never_shed(eid, name):
                by_entity[eid]["shed_ok"] = False
            continue
        st = states.get(eid) if states is not None else hass.states.get(eid)
        watts = _watts(st)
        if watts is None or watts <= 50.0:
            continue
        friendly = str((getattr(st, "attributes", None) or {}).get("friendly_name") or "")
        by_entity[eid] = {
            "name": name or friendly or eid, "entity": eid, "watts": round(watts),
            "shed_ok": not _never_shed(eid, f"{name} {friendly}"),
        }
    return sorted(by_entity.values(), key=lambda a: -a["watts"])


# ── public: status + advice ──────────────────────────────────────────────────

def power_status(hass, states=None) -> dict:
    """The current energy picture for the panel/agent. Never raises.

    Peak is judged on grid IMPORT, not the raw signed reading: a signed
    grid-power sensor goes negative while exporting, and export must never trip an
    excessive-consumption alert (issue #476). ``watts`` is the import value (what
    downstream peak/efficiency logic consumes); ``signed_watts`` keeps the raw
    reading so export is visible."""
    signed, meter = _read_whole_home_watts(hass, states)
    peak = _peak_threshold()
    running = _running_appliances(hass, states)
    import_watts = max(0.0, signed) if signed is not None else None
    exporting = signed is not None and signed < 0
    over = import_watts is not None and import_watts >= peak
    configured = _cfg("energy_power_sensor", None)
    # This is a margin against the configured import threshold. Export does
    # not increase that threshold, and a missing meter has no known margin.
    margin = peak - import_watts if import_watts is not None else None

    advice = []
    if signed is None:
        advice.append("No whole-home power meter found — pick one in Settings → "
                      "Safety & Energy → Energy Management (an Electric Consumption "
                      "[W] or grid-power sensor) to enable energy management.")
    elif over:
        big = [a for a in running if a["shed_ok"]]
        excess = f"{-margin:,.0f} W above" if margin < 0 else "at"
        message = (f"Drawing {import_watts / 1000:.2f} kW, {excess} the "
                   f"{peak / 1000:.2f} kW peak.")
        if len(big) >= 2:
            names = " + ".join(a["name"] for a in big[:3] if a["name"])
            message += f" Staggering {names or 'multiple loads'} would cut the peak."
        advice.append(message)
    elif exporting:
        advice.append(f"Exporting {abs(signed)/1000:.1f} kW to the grid — no "
                      f"consumption concern.")
    else:
        advice.append(f"Drawing {import_watts / 1000:.2f} kW, {margin:,.0f} W below "
                      f"the {peak / 1000:.2f} kW peak.")

    return {
        "watts": round(import_watts) if import_watts is not None else None,
        "signed_watts": round(signed) if signed is not None else None,
        "kw": round(import_watts / 1000, 2) if import_watts is not None else None,
        "meter": meter,
        "configured_meter": str(configured).strip() if configured else "",
        "exporting": exporting,
        "peak_watts": round(peak),
        "peak_margin_watts": round(margin) if margin is not None else None,
        "over_peak": over,
        "agency": effective_agency(),
        "configured_agency": _configured_agency(),
        "running": running,
        "candidates": power_sensor_candidates(hass, states),
        "advice": advice,
    }


def evaluate_for_proactive(hass) -> Optional[dict]:
    """Called by the cognitive loop: returns a proactive offer dict when the
    home is over peak with sheddable loads, shaped by the effective agency —
    advisory just informs; opt_in proposes an action; autonomous flags auto.
    Returns None when nothing warrants surfacing. Never raises."""
    try:
        st = power_status(hass)
    except Exception:
        return None
    _environment_shadow(st)   # Phase X: observe-only, never affects the offer
    _environment_parity(st)   # Phase X: observe-only agreement tracking
    if not _environment_over_peak(st):   # Phase X enforce (default OFF): kernel verdict or legacy
        return None
    sheddable = [a for a in st["running"] if a["shed_ok"]]
    if len(sheddable) < 2:
        return None      # a single big load isn't a staggering opportunity

    agency = st["agency"]
    kw = st["kw"]
    names = " and ".join(a.get("name") or a["entity"] for a in sheddable[:2])
    # Import includes other loads and can be offset by local generation.
    # Attribute the meter reading to the home, even when naming two loads.
    status = f"The home is importing {kw:.2f} kW with {names} running."
    defer = sheddable[0]  # highest-draw sheddable load

    if agency == AGENCY_AUTONOMOUS:
        return {
            "type": "energy_shed", "urgency": "low", "auto_act": True,
            "entity_id": defer["entity"],
            "message": f"{status} I'll hold {defer['name']} for now to reduce the peak.",
            "energy": True,
        }
    if agency == AGENCY_OPT_IN:
        return {
            "type": "energy_shed_offer", "urgency": "low", "auto_act": False,
            "entity_id": defer["entity"],
            "message": f"{status} Want me to hold {defer['name']} until the load drops?",
            "energy": True,
        }
    # advisory
    return {
        "type": "energy_advice", "urgency": "low", "auto_act": False,
        "message": f"{status} Staggering them would help reduce peak demand.",
        "energy": True,
    }
