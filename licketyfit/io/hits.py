"""Digitized hits, active-channel mapping, and prompt-event preparation.

Only measured tube IDs, charge, and time enter this module. Truth tracks, photon ancestry, and generator labels belong
to validation, not reconstruction. Distances are mm, times ns, and charges use the detector's reported PE units.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

@dataclass(frozen=True)
class DigitizedHits:
    """One event's digits in acquisition order; a PMT can occur more than once."""

    pmt_id: np.ndarray
    charge_pe: np.ndarray
    time_ns: np.ndarray

    def __post_init__(self):
        identifiers = np.asarray(self.pmt_id, dtype=np.int64)
        charge = np.asarray(self.charge_pe, dtype=np.float64)
        time = np.asarray(self.time_ns, dtype=np.float64)
        if (identifiers.ndim != 1 or charge.shape != identifiers.shape or time.shape != identifiers.shape):
            raise ValueError("PMT IDs, charge, and time must be matching vectors")
        object.__setattr__(self, "pmt_id", identifiers)
        object.__setattr__(self, "charge_pe", charge)
        object.__setattr__(self, "time_ns", time)

@dataclass(frozen=True)
class PromptSelection:
    """Primary-prompt timing gate, with an optional detector transit allowance.

    The seed-finding histogram is fixed at 1 ns bins over [0, 100] ns. WCTE retains the five-bin upper margin. IWCD adds
    the detector diagonal light transit time before that margin. Both bounds are strict, as in the supplied fitter. This
    suppresses delayed Michel-electron and capture light; it does not inspect ancestry or guarantee removal of every
    such photon.
    """

    detector_diagonal_mm: float | None = None

    def bounds(self, times):
        if len(times) == 0:
            return 0.0, 17.0
        counts, edges = np.histogram(times, bins=np.arange(0.0, 101.0, 1.0))
        if not np.any(counts):
            raise ValueError("No digit in the primary prompt search window")
        peak = int(np.argmax(counts))
        if self.detector_diagonal_mm is None:
            upper = float(edges[min(peak + 5, len(edges) - 1)])
        else:
            transit_ns = float(self.detector_diagonal_mm) / (299.792458 / 1.40)
            upper = float(edges[peak] + transit_ns + 5.0)
        return 0.0, upper

@dataclass(frozen=True)
class ChannelMapping:
    """Map raw IDs to the active geometry's fixed array order.

    Geometry IDs use 100*module_slot + zero-based PMT-within-module. Mapping files contain raw ID, module slot, and
    *one-based* PMT-within-module. Inactive or unrecognized channels are ignored, as in the original loader.
    """

    raw_to_channel: dict[int, int]
    active_geometry_ids: tuple[int, ...]
    id_offset: int = 0

    @classmethod
    def from_wcsim_file(cls, path: str | Path, active_geometry_ids, *, id_offset=0):
        rows = np.atleast_2d(np.loadtxt(path))
        if rows.shape[1] < 3:
            raise ValueError("WCSim mapping needs at least three columns")
        geometry_to_index = {int(value): index for index, value in enumerate(active_geometry_ids)}
        result = {}
        for raw_id, slot, one_based_pmt in rows[:, :3]:
            geometry_id = int(slot * 100 + one_based_pmt - 1)
            if geometry_id in geometry_to_index:
                result[int(raw_id)] = geometry_to_index[geometry_id]
        return cls(result, tuple(int(x) for x in active_geometry_ids), int(id_offset))

    @classmethod
    def from_geometry_ids(cls, active_geometry_ids):
        """Real WCTE inputs already use module/PMT IDs after calibration."""
        ids = tuple(int(x) for x in active_geometry_ids)
        return cls({identifier: index for index, identifier in enumerate(ids)}, ids)

    def combine(self, hits: DigitizedHits, *, prompt_min_ns, prompt_max_ns):
        """Sum selected charge and retain its charge-weighted mean time.

        Preserve both digit order and NumPy's per-channel sum order. Replacing these reductions with scatter-add changes
        floating-point rounding and can change the optimizer's route near a likelihood tie.
        """
        channel_count = len(self.active_geometry_ids)
        grouped = {}
        keep = (np.isfinite(hits.time_ns) & (hits.time_ns > prompt_min_ns) & (hits.time_ns < prompt_max_ns))
        for identifier, charge, time in zip(hits.pmt_id[keep], hits.charge_pe[keep], hits.time_ns[keep]):
            channel = self.raw_to_channel.get(int(identifier) + self.id_offset)
            if channel is not None:
                # Group only observed channels, preserving their digit order.
                charges, times = grouped.setdefault(channel, ([], []))
                charges.append(float(charge))
                times.append(float(time))
        observed_charge, observed_time = np.zeros(channel_count), np.full(channel_count, np.nan)
        for channel, (charges, times) in grouped.items():
            charge = np.asarray(charges, dtype=np.float64)
            total = float(np.sum(charge))
            if total > 0.0:
                time = np.asarray(times, dtype=np.float64)
                observed_charge[channel] = total
                observed_time[channel] = float(np.sum(charge * time) / total)
        return observed_charge, observed_time

WCSIM_DIGIT_FIELDS = ("digi_hit_pmt", "digi_hit_charge", "digi_hit_time")
IWCD_DATA_DIGIT_FIELDS = ("hit_pmt_id", "hit_charge_pe", "hit_time_ns")

def load_observations(path: str | Path, *, fields=WCSIM_DIGIT_FIELDS):
    """Read the three observed arrays from a trusted NPZ event file.

    Existing archives use object arrays for variable digit counts. Such NPZ files use Python pickle, so this reader is
    for trusted collaboration data. No other fields, including truth, are returned or passed to the fitter.
    """
    with np.load(path, allow_pickle=True) as archive:
        missing = set(fields) - set(archive.files)
        if missing:
            raise ValueError(f"Missing observed fields: {sorted(missing)}")
        arrays = [archive[key] for key in fields]
    count = len(arrays[0])
    if any(len(array) != count for array in arrays):
        raise ValueError("Observed arrays have different event counts")
    return [DigitizedHits(*(array[index] for array in arrays)) for index in range(count)]

def load_wcsim_observations(path: str | Path):
    """Retain the existing WCSim reader interface."""
    return load_observations(path)
