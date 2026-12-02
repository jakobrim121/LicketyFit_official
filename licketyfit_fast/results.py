"""Export compact, versioned batch results in the requested event order."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import indent

from licketyfit.io.json_output import json_values

ESTIMATES = ("x0", "y0", "z0", "cx", "cy", "cz", "t0", "initial_momentum_mev_c", "initial_kinetic_energy_mev")
UNITS = dict(position="mm", length="mm", time="ns", momentum="MeV/c", energy="MeV")
COSMIC_FIELDS = ("start_hypothesis", "water_entry", "water_exit", "interfaces")

def input_event_ids(archive, count, *, strict=False):
    """Read optional original IDs without making them inputs to the fit."""
    for name in ("source_event_id", "event_id"):
        if name in archive.files:
            values = archive[name]
            if values.shape == (count, ) and values.dtype.kind in "iu":
                return values
            if strict:
                raise ValueError(f"{name} must contain one integer per digit event")
    return None

def _quality(fit):
    score, scope = fit.get("posterior_nll"), fit.get("score_scope")
    optimizer = fit.get("optimizer")
    wall = fit.get("wall_refinement", {})
    if wall.get("status") == "refined":
        score = wall["joint_nll"]
        optimizer = dict(method="bounded_update", iterations=len(wall["trace"]))
    elif "prompt_fit" in fit:
        # The analytic delayed-stop correction has no final global score.
        optimizer = dict(method="analytic_stop_update")
    elif "bounded_search" in fit or "count_support_attempts" in fit:
        trace = fit.get("bounded_search", fit)["trace"]
        optimizer = dict(method="bounded_update", iterations=len(trace))
    elif "proposal" in fit and "trace" in fit["proposal"]:
        optimizer = dict(method="native_search", iterations=len(fit["proposal"]["trace"]))
    quality = dict(posterior_nll=score, score_scope=scope)
    if optimizer is not None:
        quality["optimizer"] = optimizer
    return quality

def _mcs(fit, estimates, *, enabled):
    if not enabled:
        return dict(status="disabled")
    from licketyfit.trajectory.transverse_frame import stable_frame

    # The IWCD correlated state stores its 24 bends immediately after the seven track coordinates.
    coefficients = fit["coefficients_mean"] if "coefficients_mean" in fit else fit["state"][7:31]
    if not coefficients:
        return dict(status="unavailable")
    _, e1, e2 = stable_frame([estimates[name] for name in ("cx", "cy", "cz")])
    modes = len(coefficients) // 2
    record = dict(
        status="fitted", basis="fermi_eyges_kl", transverse_axes=[e1.tolist(), e2.tolist()],
        coefficients=[coefficients[:modes], coefficients[modes:]]
    )
    if "backward_energy_mode" in estimates:
        record["energy_loss_coordinate"] = estimates["backward_energy_mode"]
    return record

def event_record(row, *, source_event_id=None, uncertainty=False, mcs=False, mcs_enabled=True, truth=None):
    """Select public quantities from a staged reconstruction record."""
    record = dict(index=row["index"])
    source_id = row.get("source_event_id", source_event_id)
    if source_id is not None:
        record["source_event_id"] = int(source_id)
    if row.get("root_entry_index", -1) >= 0:
        record["root_entry_index"] = row["root_entry_index"]
    record["status"] = row["status"]
    if "error" in row:
        record["error"] = row.get("error_message") or row["error"].rstrip().splitlines()[-1]
    if "fit" in row:
        fit = row["fit"]
        estimates = fit["estimates"]
        track = dict(
            visible_length_mm=estimates["visible_length"], full_range_mm=estimates["full_range"],
            topology=estimates["track_topology"], energy_reference=estimates["energy_reference"]
        )
        if "absorption_length_mm" in estimates:
            track["absorption_length_mm"] = estimates["absorption_length_mm"]
        public = dict(estimates={key: estimates[key] for key in ESTIMATES}, track=track, quality=_quality(fit))
        if uncertainty:
            public["uncertainty"] = fit.get("uncertainty", dict(status="unavailable"))
        if mcs:
            public["mcs"] = _mcs(fit, estimates, enabled=mcs_enabled)
        if "cosmic" in fit:
            cosmic = fit["cosmic"]
            public["cosmic"] = {key: cosmic[key] for key in COSMIC_FIELDS if key in cosmic}
        record["fit"] = public
    if truth is not None:
        record["truth"] = truth
    return record

def write_results(path, run, summary, events):
    """Write a single JSON document while holding only one fit record at a time."""
    header = dict(schema_version=1, run=run, summary=summary)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".results-", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            # Open the events array before closing the outer object.
            stream.write(json.dumps(json_values(header), indent=2, allow_nan=False)[:-2])
            stream.write(',\n  "events": [')
            for number, event in enumerate(events):
                stream.write(",\n" if number else "\n")
                stream.write(indent(json.dumps(json_values(event), indent=2, allow_nan=False), "    "))
            stream.write("\n  ]\n}\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
