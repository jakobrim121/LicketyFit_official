"""Read collaboration ROOT windows and apply run-calibrated WCTE beam PID."""

from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np

from ..paths import ROOT

PRODUCTION_ROOT = (
    "/eos/experiment/wcte/data/2025_commissioning/processed_offline_data/"
    "production_v1_0/{run}/WCTE_merged_production_R{run}.root"
)
PID_BRANCH = {
    "act_eveto": "vme_act_eveto",
    "act_tagger": "vme_act_tagger",
    "tof": "vme_tof_corr",
    "mu_tag_total": "vme_mu_tag_total",
    "act_0_charge": "vme_act0_l_charge"
}
ACT = {
    "electron": (("act_eveto", ">"), ),
    "muon": (("act_eveto", "<"), ("act_tagger", ">")),
    "pion": (("act_eveto", "<"), ("act_tagger", "<"))
}
BOUNDARIES = {
    "electron_muon": ("tof_cut_electron_muon", "electron_muon_tof_cut", "muon_tof_cut"),
    "muon_pion": ("tof_cut_muon_pion", "muon_pion_tof_cut", "pion_tof_cut"),
}

def collaboration_tools(path):
    """Load the two analysis_tools components without importing unrelated detector scripts."""
    checkout = Path(path) if path else ROOT / "analysis_tools"
    paths = [checkout / "analysis_tools", checkout]
    if not path:
        package = find_spec("analysis_tools")
        if package:
            paths.extend(map(Path, package.submodule_search_locations or ()))
    root = next((p for p in paths if (p / "data_loader.py").is_file() and (p / "beam_selection.py").is_file()), None)
    if root is None:
        raise ValueError(
            "Initialize the analysis_tools submodule with git submodule update --init analysis_tools, "
            "or set ANALYSIS_TOOLS_PATH to an existing checkout"
        )

    def component(name, symbol):
        spec = spec_from_file_location(f"_wcte_{name}", root / f"{name}.py")
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return getattr(module, symbol)

    return component("data_loader", "DataLoader"), component("beam_selection", "BeamSelection")

def scalar(record, *names):
    for name in names:
        try:
            value = float(record[name])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if np.isfinite(value):
            return value
    return None

def boundary(record, pair):
    """Use an explicit calibrated cut or the Gaussian crossing between fitted peaks."""
    from scipy.optimize import brentq

    explicit = scalar(record, *BOUNDARIES[pair])
    if explicit is not None and explicit > 0:
        return explicit
    left, right = pair.split("_")
    mu1, mu2 = [scalar(record, f"tof_mean_{p}", f"{p}_tof_mean") for p in (left, right)]
    s1, s2 = [scalar(record, f"tof_std_{p}", f"{p}_tof_std") for p in (left, right)]
    if None in (mu1, mu2, s1, s2) or not (mu1 < mu2 and s1 > 0 and s2 > 0):
        return None

    def contrast(x):
        return np.log(s2 / s1) - 0.5 * ((x - mu1) / s1)**2 + 0.5 * ((x - mu2) / s2)**2

    return float(brentq(contrast, mu1, mu2)) if contrast(mu1) * contrast(mu2) <= 0 else None

def pid_cuts(record, particle, mode, pid, custom):
    """Return BeamSelection cuts and the names of any missing TOF boundaries."""
    if mode == "custom":
        if not isinstance(custom, list) or not custom or any(not isinstance(c, list) or len(c) != 3 for c in custom):
            raise ValueError("Custom PID requires CUSTOM_SELECTION_CUTS as JSON [[branch, operator, value], ...]")
        return [[PID_BRANCH.get(field, field), op, value] for field, op, value in custom], []
    if particle not in (*ACT, "proton"):
        raise ValueError(f"{particle} selection requires SELECTION_MODE=custom and explicit cuts")
    slow = scalar(record, "proton_tof_cut")
    slow = slow if slow is not None and slow > 0 else None
    if particle == "proton":
        if slow is None:
            raise ValueError("Nominal proton PID requires a positive proton TOF cut")
        return [[PID_BRANCH["tof"], "between", [slow, slow + 10.0]]], []

    cuts, missing = [], []
    if pid != "tof":
        for name, op in ACT[particle]:
            threshold = scalar(record, f"{name}_cut")
            if threshold is None:
                raise ValueError(f"Nominal {particle} PID requires the run's {name}_cut")
            cuts.append([PID_BRANCH[name], op, threshold])
    if pid == "act":
        return cuts + ([[PID_BRANCH["tof"], "<", slow]] if slow is not None else []), missing

    low_name, high_name = {
        "electron": (None, "electron_muon"),
        "muon": ("electron_muon", "muon_pion"),
        "pion": ("muon_pion", "proton")
    }[particle]
    thresholds = {"proton": slow, None: None}
    for name in (low_name, high_name):
        if name not in thresholds:
            thresholds[name] = boundary(record, name)
        if name is not None and thresholds[name] is None:
            missing.append(name)
    if pid == "tof" and missing:
        raise ValueError(f"TOF-only {particle} PID requires calibrated boundaries: {', '.join(missing)}")
    low, high = thresholds[low_name], thresholds[high_name]
    if low is not None and high is not None and low >= high:
        if pid == "tof":
            raise ValueError("Run TOF PID bounds are out of order")
        # Disordered fast-particle cuts cannot identify a band. Keep the ACT
        # policy and any independent calibrated proton veto that still applies.
        if particle == "muon":
            missing.append(high_name)
            high = slow
            if high is not None and low >= high:
                missing.append(low_name)
                low = None
        else:
            missing.append(low_name)
            low = None
    if high is None and pid == "act_tof" and particle != "pion":
        high = slow
    if low is not None and high is not None and low >= high and pid == "act_tof":
        missing.append(low_name)
        low = None
    if low is not None and high is not None:
        if low >= high:
            raise ValueError("Run TOF PID bounds are out of order")
        cuts.append([PID_BRANCH["tof"], "between", [low, high]])
    elif low is not None or high is not None:
        cuts.append([PID_BRANCH["tof"], ">" if low is not None else "<", low if low is not None else high])
    return cuts, missing

def root_good_pmts(configuration):
    """Read packed PMT IDs or the explicit slot and position payloads."""
    import awkward as ak

    def vector(payload):
        return ak.to_numpy(ak.flatten(payload, axis=None))

    if "good_wcte_pmts" in configuration:
        payload = configuration["good_wcte_pmts"].array(entry_stop=1)
        if ak.fields(payload):
            ids = pack_good_pmts(vector(payload["first"]), vector(payload["second"]))
        else:
            ids = vector(payload)
    else:
        slots, positions = (
            vector(configuration[f"good_wcte_pmts_{field}"].array(entry_stop=1)) for field in ("slot", "position")
        )
        ids = pack_good_pmts(slots, positions)
    if not ids.size or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids % 100 > 18):
        raise ValueError("Configuration/good_wcte_pmts must contain valid WCTE geometry IDs")
    return np.unique(ids).astype(np.int64)

def pack_good_pmts(slots, positions):
    if (
        slots.shape != positions.shape or slots.dtype.kind not in "iu" or positions.dtype.kind not in "iu"
        or np.any(slots < 0) or np.any((positions < 0) | (positions > 18))
    ):
        raise ValueError("Invalid slot or local PMT number in Configuration/good_wcte_pmts")
    return slots.astype(np.int64) * 100 + positions

def selected_events(root, *, run, particle, mode, pid, custom, root_entries, needed, geometry_id, tools_path):
    """Return hits and original ROOT identities in selection order."""
    import awkward as ak

    DataLoader, BeamSelection = collaboration_tools(tools_path)
    branches = [
        "event_number", "hit_mpmt_slot_ids", "hit_pmt_position_ids", "hit_pmt_charges", "hit_pmt_calibrated_times"
    ]
    events, identities = [], []
    scanned = 0
    with DataLoader(root, branches_to_load=branches) as loader:
        active = root_good_pmts(loader.file["Configuration"])
        if geometry_id is not None and not np.array_equal(active, np.unique(geometry_id)):
            raise ValueError("ROOT good-PMT mask differs from the chosen survey calibration")
        record = loader.get_vme_analysis_scalar_results() if mode == "nominal" else None
        cuts, fallback = pid_cuts(record, particle, mode, pid, custom)
        selection = BeamSelection.selection(particle, *cuts)
        loader.apply_mPMT_data_quality_cuts()
        loader.apply_vme_event_quality_cuts()
        loader.apply_t5_event_quality_cuts()
        tree = loader.file["WCTEReadoutWindows"]
        fields = list(
            dict.fromkeys([*branches, *(c.variable for c in selection.cuts), *(["run_id"] if "run_id" in tree else [])])
        )
        for batch in tree.iterate(fields, entry_stop=root_entries, step_size="16 MB"):
            # Supply raw entry IDs before DataLoader applies its window and hit masks.
            batch = ak.with_field(batch, np.arange(scanned, scanned + len(batch)), "__entry")
            scanned += len(batch)
            if "run_id" in batch.fields and np.any(ak.to_numpy(batch["run_id"]) != run):
                raise ValueError("ROOT run_id differs from RUN")
            good = loader._apply_all_data_quality_cuts(batch)
            for item in good[selection.mask(good)]:
                geometry = 100 * np.asarray(item["hit_mpmt_slot_ids"]) + np.asarray(item["hit_pmt_position_ids"])
                events.append(
                    np.column_stack(
                        (geometry, np.asarray(item["hit_pmt_charges"]), np.asarray(item["hit_pmt_calibrated_times"]))
                    )
                )
                identities.append((int(item["__entry"]), int(item["event_number"])))
                if needed is not None and len(events) >= needed:
                    break
            if needed is not None and len(events) >= needed:
                break
    return events, identities, dict(
        cuts=cuts, tof_fallback=fallback, raw_entries_read=scanned, good_pmts=active.tolist()
    )
