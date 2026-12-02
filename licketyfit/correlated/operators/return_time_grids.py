"""Arrival-time compression used by both correlated detector workflows.

Primary return light uses 0.5 ns groups; electron return light uses 1 ns groups. Each operator retains its positive
within-group moments and reverse mapping.
"""
from contextlib import contextmanager
from .continuous_return_timing import installed as continuous
from .primary_return_time_grid import installed as fixed_primary

@contextmanager
def installed(fitter):
    with continuous(fitter, 1.0), fixed_primary(fitter, 0.5):
        yield
