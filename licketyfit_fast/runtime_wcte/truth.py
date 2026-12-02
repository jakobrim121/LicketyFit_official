"""Attach primary-track truth from a companion WCSim per-step ROOT tree."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from licketyfit.detectors.wcte.segments import ActiveWaterSegments

from ..paths import CORE
from ..results import input_event_ids

POSITION = tuple(f"{axis}_cm" for axis in "xyz")
DIRECTION = tuple(f"dir_{axis}" for axis in "xyz")
KINEMATICS = (*POSITION, "t_ns", "ke_MeV")
REQUIRED = ("evt", "parent", "trk", *KINEMATICS, *("post_" + name for name in KINEMATICS))
OPTIONAL = ("pdg", "particle", "step", *DIRECTION, *("post_" + name for name in DIRECTION))
SPECIES = {13: "muon", 211: "pion", 321: "kaon", 2212: "proton"}

@dataclass(frozen=True)
class TruthSource:
    root: Path
    tree: str
    event_id_offset: int
    position_offset_mm: tuple
    primary_track_id: int | None

    def open(self):
        try:
            import uproot
        except ImportError as error:
            raise ValueError("Install uproot to enable WCSim truth reporting") from error
        return uproot.open(self.root)

    def schema(self, root):
        if self.tree not in root:
            raise ValueError(f"Truth tree {self.tree!r} is missing from {self.root}")
        tree = root[self.tree]
        if not hasattr(tree, "iterate"):
            raise ValueError(f"Truth object {self.tree!r} must be a per-step ROOT tree")
        available = {name.casefold(): name for name in tree.keys()}
        missing = [name for name in REQUIRED if name.casefold() not in available]
        if missing:
            raise ValueError(f"Truth tree {self.tree!r} is missing branches {', '.join(missing)}")
        branches = {name: available[name.casefold()] for name in (*REQUIRED, *OPTIONAL) if name.casefold() in available}
        if "pdg" in branches:
            branches.pop("particle", None)
        return tree, branches

def selected_ranges(tree, event_branch, wanted):
    """Scan only event IDs, then merge adjacent selected ranges for step reads."""
    ranges, event_ends = [], {}
    offset = 0
    for chunk in tree.iterate([event_branch], step_size="16 MB", library="np"):
        events = chunk[event_branch]
        if len(events) == 0:
            continue
        cuts = np.r_[0, np.flatnonzero(events[1:] != events[:-1]) + 1, len(events)]
        selected = np.flatnonzero(np.isin(events[cuts[:-1]], wanted))
        for i in selected:
            start, stop = offset + int(cuts[i]), offset + int(cuts[i + 1])
            event_ends[int(events[cuts[i]])] = stop
            if ranges and ranges[-1][1] == start:
                ranges[-1] = (ranges[-1][0], stop)
            else:
                ranges.append((start, stop))
        offset += len(events)
    return ranges, event_ends

def primary_steps(tree, branches, ranges, event_ends):
    """Release each event's primary rows after its last recorded step is read."""
    grouped = defaultdict(list)
    pending = iter(sorted(event_ends.items(), key=lambda item: item[1]))
    last = next(pending, None)
    for start, stop in ranges:
        cursor = start
        for chunk in tree.iterate(
            list(branches.values()), entry_start=start, entry_stop=stop, step_size="16 MB", library="np"
        ):
            event_ids = chunk[branches["evt"]]
            rows = np.flatnonzero(chunk[branches["parent"]] == 0)
            events = event_ids[rows]
            for event in np.unique(events):
                indices = rows[events == event]
                grouped[int(event)].append({name: chunk[branch][indices] for name, branch in branches.items()})
            cursor += len(event_ids)
            while last is not None and last[1] <= cursor:
                yield last[0], grouped.pop(last[0], None)
                last = next(pending, None)

def directions(steps, prefix):
    keys = [prefix + name for name in DIRECTION]
    return np.column_stack([steps[key] for key in keys]).astype(float) if all(key in steps for key in keys) else None

@lru_cache(maxsize=len(SPECIES))
def mass_mev(pdg):
    species = SPECIES.get(abs(pdg)) if pdg is not None else None
    if species is None:
        return None
    file = CORE / "data" / "physics" / f"seed_{species}.json"
    return float(json.loads(file.read_text())["particle_mass_mev"])

def track_truth(parts, water, source):
    """Reconstruct a chronological primary path and interpolate its water crossings."""
    if not parts:
        return dict(status="no_primary", entry=None, exit=None)
    steps = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    ids = np.unique(steps["trk"])
    track_id = source.primary_track_id
    if track_id is None and len(ids) != 1:
        return dict(status="ambiguous_primary", primary_track_ids=ids.tolist(), entry=None, exit=None)
    track_id = int(ids[0]) if track_id is None else track_id
    selected = np.flatnonzero(steps["trk"] == track_id)
    if not len(selected):
        return dict(status="requested_primary_missing", track_id=track_id, entry=None, exit=None)
    order_key = "step" if "step" in steps else "t_ns"
    ordered = selected[np.argsort(steps[order_key][selected], kind="stable")]
    steps = {name: values[ordered] for name, values in steps.items()}
    pre = 10.0 * np.column_stack([steps[name] for name in POSITION]).astype(float) + source.position_offset_mm
    post = 10.0 * np.column_stack([steps["post_" + name]
                                   for name in POSITION]).astype(float) + source.position_offset_mm
    invalid = (
        not np.isfinite(pre).all() or not np.isfinite(post).all()
        or any(not np.isfinite(steps[name]).all() for name in ("t_ns", "post_t_ns", "ke_MeV", "post_ke_MeV"))
    )
    if invalid:
        return dict(status="invalid_primary_steps", track_id=track_id, entry=None, exit=None)
    if (
        "step" in steps and (steps["step"][0] not in (0, 1) or np.any(np.diff(steps["step"]) != 1))
        or np.any(np.linalg.norm(pre[1:] - post[:-1], axis=1) > 0.01)
    ):
        return dict(status="incomplete_primary_steps", track_id=track_id, entry=None, exit=None)

    before, after = directions(steps, ""), directions(steps, "post_")
    pdg = int(steps["pdg"][0]) if "pdg" in steps else None
    mass = mass_mev(pdg)

    def point(boundary):
        if boundary is None:
            return None
        i, fraction = boundary
        chord = post[i] - pre[i]
        time_ns = (1 - fraction) * float(steps["t_ns"][i]) + fraction * float(steps["post_t_ns"][i])
        energy = (1 - fraction) * float(steps["ke_MeV"][i]) + fraction * float(steps["post_ke_MeV"][i])
        if fraction == 0 and before is not None:
            vector, direction_source = before[i], "stored_step_direction"
        elif fraction == 1 and after is not None:
            vector, direction_source = after[i], "stored_step_direction"
        elif before is not None and after is not None:
            vector, direction_source = (1 - fraction) * before[i] + fraction * after[i], "interpolated_step_direction"
        else:
            vector, direction_source = chord, "step_chord"
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            vector, direction_source = chord, "step_chord"
            norm = np.linalg.norm(chord)
        return dict(
            position_mm=(pre[i] + fraction * chord).tolist(), time_ns=time_ns, kinetic_energy_mev=energy,
            momentum_mev_c=float(np.sqrt(energy * (energy + 2 * mass))) if mass is not None and energy >= 0 else None,
            direction=(vector / norm).tolist() if norm > 0 else None,
            direction_source=direction_source if norm > 0 else None,
            step=int(steps["step"][i]) if "step" in steps else None, step_fraction=fraction
        )

    passage = water.first_passage(pre, post)
    particle = SPECIES.get(abs(pdg)) if pdg is not None else None
    if "particle" in steps:
        name = steps["particle"][0]
        particle = name.decode() if isinstance(name, bytes) else str(name)
    record = dict(
        track_id=track_id, pdg=pdg, particle=particle, primary_start=point((0, 0.0)),
        primary_end=point((len(pre) - 1, 1.0))
    )
    if passage is None:
        return dict(record, status="no_active_water", entry=None, exit=None, active_water_length_mm=0.0)
    entry, exit_boundary, length = passage
    return dict(record, status="ok", entry=point(entry), exit=point(exit_boundary), active_water_length_mm=length)

def source_event_ids(input_path, indices):
    """Keep identities when the digit archive has been filtered or reordered."""
    with np.load(input_path, allow_pickle=True) as data:
        if "root_file" in data:
            files = data["root_file"]
            if files.ndim and len(np.unique(files[indices])) > 1:
                raise ValueError("Select digit events from one WCSim ROOT source for a truth join")
        ids = input_event_ids(data, len(data["digi_hit_pmt"]), strict=True)
        if ids is not None:
            return [int(ids[i]) for i in indices]
    return indices

def read_truth(input_path, indices, *, source, layout):
    """Read primary-track truth keyed by the original digit row index."""
    source_ids = source_event_ids(input_path, indices)
    root_ids = [event + source.event_id_offset for event in source_ids]
    active_water = ActiveWaterSegments(layout.water)
    with source.open() as root:
        tree, branches = source.schema(root)
        ranges, event_ends = selected_ranges(tree, branches["evt"], sorted(set(root_ids)))
        tracks = primary_steps(tree, branches, ranges, event_ends)
        truth = {event: track_truth(parts, active_water, source) for event, parts in tracks}
    missing = dict(status="event_missing", entry=None, exit=None)
    return {
        index: dict(truth.get(root_id, missing), source_event_id=source_id, root_event_id=root_id)
        for index, source_id, root_id in zip(indices, source_ids, root_ids)
    }
