"""Native adaptive wall-grid reverse, reusing exact prepared moments."""
from licketyfit.readout.wall_pullback import make_wall_pullback

receiver_vjp, wall_vjp = make_wall_pullback(reuse_forward=True)
