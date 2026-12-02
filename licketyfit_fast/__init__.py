"""Accepted fast analytic WCTE and IWCD reconstruction.

Use :class:`WCTEFitter` for a sequential WCTE batch, and ``python -m licketyfit_fast`` for either detector. IWCD's
initializer and correlated stage run in separate processes to isolate their numerical engines.
"""

__version__ = "2026.10.31"

def __getattr__(name):
    if name == "WCTEFitter":
        from .wcte import WCTEFitter

        return WCTEFitter
    raise AttributeError(name)
