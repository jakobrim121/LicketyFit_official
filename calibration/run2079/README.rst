Run-2079 measured-data adapter
=============================

The NPZ files provide the run-2079 survey layout, receiver atlas and
primary photocathode centres and axes. The source survey is Geometry's
examples/wcte_bldg157.geo. It contains 1,843 PMTs; the accepted run-2079 mask
retains 1,579. Physical module slots remain complete when PMTs are inactive.
The SHA-256 of the source survey file is
b1399d1643da4d9482214110318af5807fac276ea395a370d8dca47907871b64.

The hit preparation uses calibrated time and ADC hits, 143 ADC/PE, and the
strict [-20,+5] ns window around the prompt peak. It derives the event time
origin from 0.5 ns bins after a photon time-of-flight correction referenced
to [0,0,-1350] mm. The vertex coordinates are fitted independently.

The charge response is censored Gaussian SPE with mean 1 PE, width 0.3 PE,
threshold 0.2 PE and digitizer output factor 1. The measured fitter profiles
brightness per event. Use a matching calibration and upstream VME and beam
selection for another run.
