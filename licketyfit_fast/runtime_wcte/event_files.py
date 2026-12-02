"""Bridge trusted preselected hit containers to the measured WCTE input arrays."""

from collections.abc import Mapping
import pickle

import numpy as np

from ..real_data import prepare_event

PREPARED_FIELDS = {"charge", "times", "bounds", "geometry_id"}

def payload(container, keys, key):
    if not key and len(keys) == 1:
        key = next(iter(keys))
    if not key:
        usual = set(keys) & {"events", "data", "arr_0"}
        if len(usual) == 1:
            key = usual.pop()
    if not key or key not in keys:
        raise ValueError(f"Set USER_EVENT_KEY to one of {', '.join(map(str, keys))}")
    return container[key]

def event_tables(path, key):
    """Read either a prepared NPZ or ordered 3–5-column calibrated ADC hit tables."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as data:
            if not key and PREPARED_FIELDS <= set(data.files):
                return None, None  # The batch worker reads prepared arrays directly.
            array = payload(data, data.files, key)
    elif suffix == ".npy":
        if key:
            raise ValueError("USER_EVENT_KEY applies to NPZs and mapping-like pickles")
        array = np.load(path, allow_pickle=True)
    elif suffix in {".pkl", ".pickle"}:
        with path.open("rb") as stream:
            array = pickle.load(stream)
        if isinstance(array, Mapping):
            array = payload(array, array.keys(), key)
        elif key:
            raise ValueError("USER_EVENT_KEY requires a mapping-like pickle")
    else:
        raise ValueError("USER_EVENT_FILE must be an NPY, NPZ, PKL or PICKLE")

    if isinstance(array,
                  (list, tuple)) or (isinstance(array, np.ndarray) and array.dtype == object and array.ndim == 1):
        events = list(array)
    else:
        array = np.asarray(array, dtype=float)
        if array.ndim == 3:
            events = list(array)
        elif array.ndim == 2 and array.shape[1] >= 4:
            # A flat table uses its fourth column as the event identity, in first-seen order.
            grouped = {}
            for row in array:
                grouped.setdefault(integer(row[3]), []).append(row)
            events = list(grouped.values())
        elif array.ndim == 2:
            events = [array]
        else:
            raise ValueError("Expected one hit table or a sequence of event hit tables")
    events = [np.asarray(event, dtype=float) for event in events]
    identities = []
    for i, event in enumerate(events):
        if event.ndim != 2 or event.shape[1] < 3:
            raise ValueError(f"Event {i} needs columns [geometry_id, ADC charge, calibrated ns]")
        indices = (identity(event, 3, -1), identity(event, 4, identity(event, 3, i)))
        identities.append(indices)
    return events, identities

def integer(value):
    if not np.isfinite(value) or int(value) != value:
        raise ValueError("Event identities must be finite integers")
    return int(value)

def identity(table, column, default):
    if table.shape[1] <= column or not len(table):
        return default
    first = integer(table[0, column])
    if not np.all(table[:, column] == first):
        raise ValueError("Event identity must be constant within each hit table")
    return first

def write_observations(path, events, identities, layout, calibration):
    """Apply the same measured prompt preparation to ROOT and preselected hits."""
    if not events:
        raise ValueError("The selected event slice is empty")
    shape = (len(events), len(layout.geometry_id))
    charge, times = np.zeros(shape), np.full(shape, np.nan)
    bounds, errors = np.tile([0.0, 1.0], (len(events), 1)), []
    for i, event in enumerate(events):
        try:
            ids = event[:, 0]
            if np.any(~np.isfinite(ids)) or np.any(ids != np.trunc(ids)) or np.any(ids < 0) or np.any(ids % 100 > 18):
                raise ValueError("PMT IDs must be WCTE geometry IDs (100 × slot + position)")
            charge[i], times[i], bounds[i] = prepare_event(*event[:, :3].T, layout, calibration=calibration)
            errors.append("")
        except ValueError as error:
            # Keep the selected entry and its ID even when it has no usable prompt hit.
            errors.append(str(error))
    entries, numbers = np.array(identities, dtype=np.int64).T
    np.savez(
        path, geometry_id=layout.geometry_id, charge=charge, times=times, bounds=bounds, root_entry_index=entries,
        source_event_id=numbers, preparation_error=np.asarray(errors, dtype=str)
    )
