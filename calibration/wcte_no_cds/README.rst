WCTE simulation with CDS off
============================

The tube map comes from ``event_display/geofile_WCTE_noCDS.txt`` at GitHub
revision ``d4a9562ea23a67154c923db0f18cc2bb79527472``. It includes all 106
module slots. The flat layout and analytic receiver atlas use the full
detector design positions. The 97 shared modules match the CDS-on layout.
The track boundary uses the dome centres and axes already present in the
photon boundary for all 106 slots.

The primary receiver centres for the added modules come from the WCSim export
in cm, translated to the fitter frame by +424.76300305 mm in y. Shared modules
retain their qualified receiver centres and axes. The layout manifest records
the source geometry and atlas fingerprints.
