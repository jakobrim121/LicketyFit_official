# WCTE collaboration submodules

The LicketyFit repository records specific revisions of two WCTE collaboration projects.

| Checkout | Use |
| --- | --- |
| `analysis_tools/` | Supplies `DataLoader` and `BeamSelection` to the measured WCTE ROOT runner. |
| `Geometry/` | Provides the collaboration geometry sources, including the WCTE survey file at `Geometry/examples/wcte_bldg157.geo`. The default fits load the packaged detector layouts and matching response tables. |

From the LicketyFit repository root, initialize the two top-level submodules.

```bash
git submodule update --init analysis_tools Geometry
git submodule status analysis_tools Geometry
```

The two paths in the command are sufficient for LF. Install the Python dependencies from [requirements.txt](requirements.txt). The measured WCTE runner discovers the pinned `analysis_tools/` checkout automatically. An explicit `--analysis-tools-path` selects a different checkout.

```bash
python run_real_wcte.py --root /path/to/run2079.root --run 2079 \
    --limit 3 --output fits_run2079
```

For WCTE simulation, select `--cds` or `--no-cds` to match your WCSim production. Pass its WCSim geometry export to `--wcsim-geofile` to verify tube numbering. The example exports and standalone WCTE display are in [event_display/](event_display/). The [source guide](docs/fitter-guide.md) explains the distinction between tube maps, survey geometry, and fit calibration.
