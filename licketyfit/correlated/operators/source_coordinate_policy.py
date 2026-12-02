"""The released candidate fixes six source-shape coordinates at zero."""

from contextlib import contextmanager
import numpy as np
from licketyfit.correlated.operators.fixed_source_model import installed as source_controls
from licketyfit.correlated.operators.fine_receiver_pose import installed as fine_pose

@contextmanager
def source_model(fitter, parent):
    with source_controls(parent) as objective, fine_pose():
        yield objective

def projected(state, source):
    state = np.asarray(state, dtype=float).copy()
    if source != "fitted":
        state[32:38] = 0.0
    return state
