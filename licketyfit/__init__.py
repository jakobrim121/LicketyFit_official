"""Charged-particle track reconstruction. Import Fitter from licketyfit.fitter.

Keeping package import light lets the CLI set its one-core arithmetic policy before NumPy or Numba initializes.
"""

# The initializer worker uses the same physics with its qualified numerics.
import os

NATIVE_INITIALIZER = os.environ.get("LICKETYFIT_NUMERICS", "correlated") == "initializer"
