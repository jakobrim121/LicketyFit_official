"""Build the same WCTE detector and source model used in the validated fits."""

from dataclasses import replace
from pathlib import Path
import os
import numpy as np

from .initializer import FastWCTE, compact_source
from licketyfit.physics.reflections.module_return import ModuleReturnReflection
from licketyfit.detectors.profiles import WCTE_SIMULATION
from licketyfit.physics.cherenkov.emission_units import EmissionUnits
from licketyfit.physics.secondary_electrons.electron_backend import ElectronYieldTable

DATA = Path(__file__).resolve().parents[2] / "data/detectors"

def build(
    *, absolute_yield, cache_directory=None, geometry_file=None, real_data_directory=None,
    simulation_data_directory=None, options=None
):
    """Bind WCTE-only receiver geometry, digit preparation, and transport calibration."""
    cache = Path(cache_directory or Path.home() / ".cache/licketyfit-correlated")
    os.environ["LF_RESEARCH_CACHE"] = str(cache)
    profile = replace(
        WCTE_SIMULATION, prompt_charge_selection=True,
        charge_normalization="global_scale" if absolute_yield else "event_mean", digitizer_integration_window_ns=144.0
    )
    fitter_type = FastWCTE
    hypothesis = {}
    if options is not None:
        from licketyfit.fitter import Fitter

        fitter_type = Fitter
        hypothesis = dict(particle=options.particle, interaction_mode=options.interaction, mean_loss_only=True)
        profile = replace(
            profile, prompt_charge_selection=False, processes=options.processes, reflection_in_charge=absolute_yield
        )
    if real_data_directory is None:
        if simulation_data_directory is not None:
            profile = replace(profile, primary_receiver_reference="layout")
        fitter = fitter_type(
            "WCTE", geometry="design", profile=profile, cache_directory=cache, data_directory=simulation_data_directory,
            **hypothesis
        )
    else:
        if absolute_yield or geometry_file is not None or simulation_data_directory is not None:
            raise ValueError("Real-data adapter is survey geometry, yield OFF only.")
        from licketyfit.detectors.layout import DetectorLayout
        from licketyfit.io.hits import ChannelMapping
        from licketyfit.readout.event_response import ResponseSettings

        layout = DetectorLayout.load(Path(real_data_directory) / "detectors/wcte_est_simulation.npz", detector="WCTE")
        profile = replace(
            profile, input_pmt_id_offset=0, primary_receiver_reference="layout",
            response=ResponseSettings("gaussian_censored", "wcte_r14374", digitizer_output_factor=1.0)
        )
        fitter = fitter_type(
            "WCTE", geometry="est", profile=profile, layout=layout, data_directory=real_data_directory,
            cache_directory=cache, **hypothesis
        )
        fitter.channels = ChannelMapping.from_geometry_ids(layout.geometry_id)

    # These are WCSim receiver centres and axes, indexed by its geometry IDs.
    detectors = fitter.optics.data_directory / "detectors"
    receiver_file = (
        Path(real_data_directory) / "detectors/real_primary_geometry.npz"
        if real_data_directory is not None else geometry_file or detectors / "wcte_wcsim_receivers.npz"
    )
    with np.load(receiver_file) as geometry:
        if not np.array_equal(geometry["geometry_id"], fitter.layout.geometry_id):
            raise ValueError("Receiver geometry IDs do not match the WCTE layout.")
        if fitter.optics.wcte_primary_receiver is None:
            from licketyfit.detectors.wcte.photocathode import WCTEPrimaryReceiver

            fitter.optics.wcte_primary_receiver = object.__new__(WCTEPrimaryReceiver)
        receiver = fitter.optics.wcte_primary_receiver
        receiver.center = np.ascontiguousarray(geometry["sphere_center_mm"])
        receiver.normal = np.ascontiguousarray(geometry["inward_axis"])
    if options is not None:
        from licketyfit.physics.rayleigh.molecular_nodes import InteractionQuadrature

        reference = fitter.optics.reference[True]
        reference.quadrature = InteractionQuadrature(3, 24, 4)
        if reference.molecular is not None:
            reference.molecular.timing_bins = 32
            reference.molecular.two_node_timing = True
        return fitter

    compact_source(fitter)
    # Put electron and primary photons in the same physical emission units.
    units = EmissionUnits(fitter.optics.seed_material.primary_normalization, fitter.profile.aperture_mm)
    electrons = fitter.optics.reference[True].electrons
    factor = units.electron_kernel_scale(electrons.settings.reference_radius_mm)
    electrons.settings = replace(electrons.settings, yield_scale=electrons.settings.yield_scale * factor)
    electrons.table = ElectronYieldTable(*fitter.source_statistics.polar.unconditional_optical_table())
    fitter.optics.emission_units = units
    fitter.optics.complete_molecular_pose = True
    response_path = DATA / "wcte_calibrated_dome_return.json"
    fitter.curved_reflection = ModuleReturnReflection(fitter.optics, response_path=response_path)

    settings = dict(
        eager_window_cache=True, fast_return_timing=True, fast_wall_pullback=True, consistent_navigation=True,
        response_timing_bins=16, amplitude_nodes=8, amplitude_proposal_steps=1, final_updates=4,
        skip_initializer_restart=True, electron_primary_cells=4
    )
    for name, value in settings.items():
        setattr(fitter, name, value)
    return fitter
