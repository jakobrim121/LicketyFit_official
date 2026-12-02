"""Reuse the prompt navigation metric for the observed delayed-stop estimate."""

from functools import lru_cache
from pathlib import Path
import time

import numpy as np

from .fusion import update_endpoint
from .measurement import LateBurst
from .stop_law import StopBoundary

@lru_cache(maxsize=1)
def measurement_tools():
    assets = Path(__file__).resolve().parents[2] / 'data'
    return make_measurement_tools(assets)

def make_measurement_tools(assets, *, quantum_efficiency=None, photon_scattering=True, **readout):
    from .cascade_wavefront import CascadeWavefront
    from .electron_fit import ElectronFit

    source = assets / "physics/native_qe_coefficients.npz"
    measurement = LateBurst(assets, assets / "detectors/iwcd_delayed_aperture.json", source, **readout)
    wavefront = CascadeWavefront(source, slowness=measurement.slowness)
    electron = ElectronFit(
        measurement, wavefront, assets / "physics", quantum_efficiency=quantum_efficiency,
        photon_scattering=photon_scattering
    )
    return measurement, wavefront, electron

@lru_cache(maxsize=1)
def cascade_covariance(measurement):
    from .shower_covariance import ShowerCovariance
    return ShowerCovariance(measurement)

def measurement_tools_for(fitter):
    explicit = getattr(fitter, "explicit_iwcd_configuration", False)
    scatter = fitter.profile.processes.photon_scattering
    if not explicit and scatter:
        return measurement_tools()
    if not hasattr(fitter, "delayed_measurement_tools"):
        slowness = fitter.profile.reflection_optics.group_index / 299.792458
        readout = (
            dict(
                layout=fitter.layout, channel_mapping=fitter.channels, response_settings=fitter.profile.response,
                quantum_efficiency=fitter.profile.quantum_efficiency, slowness=slowness
            ) if explicit else {}
        )
        fitter.delayed_measurement_tools = make_measurement_tools(
            fitter.optics.data_directory, photon_scattering=scatter, **readout
        )
    return fitter.delayed_measurement_tools

def updater(fitter, hits):
    """Measure a delayed stop and apply it with the prompt fit's covariance."""
    enabled = fitter.profile.processes.michel_electrons
    if enabled:
        measurement, wavefront, electron = measurement_tools_for(fitter)
    if not hasattr(fitter, "delayed_tail"):
        fitter.delayed_tail = StopBoundary(
            fitter.optics.layout, fitter.optics.material.threshold_mev, mcs_enabled=fitter.profile.processes.mcs
        )
    tail = fitter.delayed_tail

    def finish(objective, state, prompt, root, *, information=None):
        from licketyfit.inference.final_fit import path_estimates

        started = time.process_time()
        if prompt["exits_detector"]:
            return dict(status="prompt_exits", cpu_s=time.process_time() - started)
        method, signal, wall_observation = "containment", None, None
        prompt_clock = prompt["t0"]
        if enabled:
            seed = np.array([prompt["endpoint_" + axis] for axis in "xyz"])
            seed += tail.tail_length * np.array([prompt["c" + axis] for axis in "xyz"])
            delayed_digits = hits.pmt_id, hits.charge_pe, hits.time_ns - prompt_clock
            signal = measurement.estimate(seed, *delayed_digits, wavefront=wavefront)
            if signal is not None:
                method = "wave_point" if "wave_point" in signal else "corrected"
                covariance = "wave_covariance" if method == "wave_point" else "corrected_covariance"
                # The near-wall fallback uses the original optical covariance.
                wall_observation = dict(point=signal[method], covariance=signal[covariance])
                if method == "wave_point":
                    signal["wave_covariance"], _ = cascade_covariance(measurement).evaluate(signal)
                selected = measurement.cluster(seed, *delayed_digits)
                joint = None if selected is None else electron.estimate(seed, selected, signal)
                if joint is not None:
                    signal.update(joint)
                    method = "joint_point"
                    wall_observation = dict(point=joint[method], covariance=joint["joint_covariance"])
        result = update_endpoint(
            objective, state, prompt, tail, signal, root, report=path_estimates, variants=(method, ), contained=True
        )
        published = dict(
            status=result["status"], method=method, n_delayed_channels=signal["n_channels"] if signal else 0,
            delayed_clock_ns=signal["t_ns"] + prompt_clock if signal else None, cpu_s=time.process_time() - started,
            _wall_stop_observation=wall_observation
        )
        if method in result["fits"]:
            published.update(result["fits"][method])
            if information is not None:
                from ...inference.uncertainty import from_correlated
                from .fusion import STOP_COVARIANCE_KEYS, stop_information

                def local_stop(candidate):
                    key = STOP_COVARIANCE_KEYS[method]
                    observed = None if key is None else dict(point=signal[method], covariance=signal[key])
                    return stop_information(objective.evaluator, candidate, tail, observed, clearance_limit=160.)

                published["uncertainty"] = from_correlated(
                    objective, published["state"], published["estimates"], information, stop_information=local_stop,
                    analog=True
                )
        return published

    return finish
