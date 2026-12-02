"""Explicit initialization settings of the accepted WCTE correlated engine.

The original launcher supplied these environment values. Defining them here prevents a copied batch template from
silently changing initialization.
"""

import os

SETTINGS = dict(
    LF_NATIVE_SELECTED="1", LF_INITIAL_UPDATES="4", LF_FIXED_SEED_POSE="1", LF_INITIAL_READOUT="integer",
    LF_SEED_COUNT="2", LF_SEED_SWEEPS="3", LF_WEAK_SOURCE_OWNER="1"
)

def configure():
    os.environ.update(SETTINGS)
    return dict(SETTINGS)
