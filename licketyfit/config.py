"""Build the reusable detector model before fitting any events.

Data and native kernels are loaded once. Event observations enter later, through Fitter.prepare and Fitter.fit_arrays.
"""

from licketyfit import NATIVE_INITIALIZER

from pathlib import Path
from dataclasses import replace
import numpy as np
from .detectors.layout import DetectorLayout
from .detectors.profiles import IWCD_SIMULATION, WCTE_SIMULATION
from .io.hits import ChannelMapping, PromptSelection
from .numerics.native.compiler import NativeCompiler
from .numerics.arithmetic import ReferenceArithmetic
from .optics.services import OpticalServices
from .readout.derivative_backend import DerivativeBackend
from .seeding.iwcd.network import IWCDNetwork
from .physics.secondary_electrons.statistics import SourceStatistics
from .physics.secondary_electrons.fields import SourceFields
from .physics.secondary_electrons.local_response import LocalResponse
from .physics.reflections.curved_reflection import CurvedReflection
from .readout.amplitude import AmplitudeKernels
from .detectors.iwcd.medium import configure as configure_iwcd_medium
from .physics.secondary_electrons.configuration import configure as configure_native_source

def initialize(
    fitter, detector="IWCD", *, data_directory=None, cache_directory=None, profile=None, layout=None, mapping_file=None,
    time_limits=None, geometry=None, particle="muon", interaction_mode="full_length", exact_source=False,
    mean_loss_only=False
):
    name = str(detector).upper()
    profiles = {"IWCD": IWCD_SIMULATION, "WCTE": WCTE_SIMULATION}
    if name not in profiles:
        raise ValueError("Detector must be IWCD or WCTE")
    fitter.profile = profiles[name] if profile is None else profile
    if particle not in {"muon", "pion", "kaon", "proton"}:
        raise ValueError("Particle must be muon, pion, kaon or proton")
    if interaction_mode not in {"full_length", "absorption"}:
        raise ValueError("Interaction mode must be full_length or absorption")
    fitter.exact_source = bool(exact_source)
    fitter.particle, fitter.interaction_mode = particle, interaction_mode
    joint_muon = particle == "muon" and interaction_mode == "full_length"
    fitter.joint_muon_model = joint_muon and not mean_loss_only
    if not joint_muon:
        fitter.profile = replace(fitter.profile, curve_modes_per_plane=12)
    if fitter.profile.name != name:
        raise ValueError("Detector profile and requested detector differ")
    if name == "IWCD" and not fitter.profile.processes.reflection:
        optics = replace(fitter.profile.reflection_optics, spectral_coefficient=0.0)
        fitter.profile = replace(fitter.profile, reflection_optics=optics)
    if geometry not in {None, "design", "est"} or (name != "WCTE" and geometry is not None):
        raise ValueError("Geometry design/est is a WCTE option")
    data = (Path(data_directory) if data_directory is not None else Path(__file__).resolve().parent / "data")
    fitter.physics_data = data.resolve() / "physics"
    layout_name = "wcte_est" if geometry == "est" else name.lower()
    fitter.layout = (
        DetectorLayout.load(data /
                            f"detectors/{layout_name}_simulation.npz", detector=name) if layout is None else layout
    )
    if fitter.layout.detector != name:
        raise ValueError("Detector geometry and requested detector differ")
    fitter.layout.validate()
    mapping_file = (data / f"detectors/{name.lower()}_mapping.txt" if mapping_file is None else Path(mapping_file))
    fitter.channels = ChannelMapping.from_wcsim_file(
        mapping_file, tuple(fitter.layout.geometry_id), id_offset=fitter.profile.input_pmt_id_offset
    )
    diagonal = (
        float(np.linalg.norm(fitter.layout.water.axis_hi - fitter.layout.water.axis_lo)) if name == "IWCD" else None
    )
    fitter.prompt = PromptSelection(diagonal)
    fitter._absolute_iwcd_time_limits = (
        tuple(map(float, time_limits)) if name == 'IWCD' and time_limits is not None else None
    )
    if time_limits is None:
        # The event can occur a detector crossing before the observed pulse.
        # Include both particle and photon flight plus response tails.
        time_limits = (-2. * diagonal * 1.40 / 299.792458 - 12., 12.) if name == 'IWCD' else (-10., 15.)
    fitter.time_limits = tuple(map(float, time_limits))
    if (
        len(fitter.time_limits) != 2 or not np.isfinite(fitter.time_limits).all()
        or fitter.time_limits[1] <= fitter.time_limits[0]
    ):
        raise ValueError("Event-time search limits must be finite and ordered")
    cache = (Path(cache_directory) if cache_directory is not None else Path.cwd() / ".licketyfit_cache")
    fitter.compiler = NativeCompiler(
        cache / "native", fused_arithmetic=((name == "IWCD" and fitter.joint_muon_model) if NATIVE_INITIALIZER else
                                            (fitter.joint_muon_model))
    )
    fitter.arithmetic = ReferenceArithmetic(fitter.compiler, physics=fitter.physics_data)
    # Loading the seed's fast-math library also sets x86 subnormal flags. Scope initialization as well as fitting so the
    # caller keeps theirs.
    with fitter.arithmetic():
        fitter.optics = OpticalServices(fitter.layout, fitter.profile, data, fitter.compiler, particle=particle)
    if not NATIVE_INITIALIZER:
        if name == "WCTE" and fitter.joint_muon_model:
            molecular = fitter.optics.reference[True].molecular
            molecular.timing_bins = 32
            molecular.two_node_timing = True
    fitter.derivatives = DerivativeBackend(fitter.compiler)
    # Keep source resolution explicit, independent of native compiler flags. Direct-source diagnostics use the original
    # angular expansion.
    compact_source = name == "IWCD" and not exact_source
    fitter.source_statistics = (
        SourceStatistics(
            fitter.compiler, degree=256 if compact_source else 1024, angular_bins=240 if compact_source else 480,
            data=fitter.physics_data
        ) if fitter.joint_muon_model else None
    )
    fitter.source_fields = (
        SourceFields(fitter.source_statistics, fitter.compiler) if fitter.joint_muon_model else None
    )
    fitter.curved_reflection = CurvedReflection(fitter.optics) if not mean_loss_only else None
    fitter.amplitude_kernels = AmplitudeKernels(fitter.compiler) if not mean_loss_only else None
    fitter.network = None
    if fitter.profile.use_iwcd_ml and particle == "muon":
        fitter.network = IWCDNetwork(
            data / "detectors/iwcd_ml_original.npz", data / "detectors/iwcd_ml_augmented.npz",
            data / "detectors/iwcd_ml_compatibility.json", data / "detectors/iwcd_receiver_atlas.npz"
        )

    fitter.source_response_type = LocalResponse
    fitter.research_configuration = None
    if name == "IWCD" and fitter.joint_muon_model:
        fitter.research_configuration = configure_iwcd_medium(fitter)
        configure_native_source(fitter)
