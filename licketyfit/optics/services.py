"""Construct reusable optical services from explicit detector and physics data.

Construction may load tables and compile numerical kernels. No fitted event or simulation truth is available here. All
event-dependent work enters through the muon and observed-PMT support passed to the prediction methods.
"""

from licketyfit import NATIVE_INITIALIZER

from pathlib import Path
import json
import numpy as np
from ..physics.energy_loss.material import MaterialCurve
from ..physics.energy_loss.seed_material import SeedMaterial
from ..physics.cherenkov.cone_scan import ConeScan
from ..trajectory.path_factory import PathFactory
from ..trajectory.particle import ParticleTrack
from ..detectors.path_boundary import PathBoundary
from ..detectors.receiver_geometry import ReceiverNeighbors
from ..detectors.photocathode import primary_receiver_positions, NegativeCapReference
from ..physics.secondary_electrons.electron_absorption import ElectronAbsorption
from ..physics.secondary_electrons.electron_backend import (
    ElectronBackend, ElectronReceivers, ElectronYieldTable, ElectronSettings
)
from ..physics.secondary_electrons.electron_field import ElectronField
from ..physics.secondary_electrons.electron_cells import make_cells, constrain_cells
from ..physics.rayleigh.molecular_spectrum import SpectralSettings, SpectralMomentTable, spectral_arrays
from ..physics.rayleigh.molecular_nodes import InteractionQuadrature
from ..physics.rayleigh.molecular_receiver import MolecularReceiver, ReceiverTables
from ..physics.rayleigh.molecular_transport import MolecularTransport
from .receiver_atlas import ReceiverAtlas
from ..physics.rayleigh.direct_survival import DirectSurvival
from ..physics.reflections.reflection_transfer import build_transfer
from ..physics.reflections.reflection_model import ReflectionModel
from .reference_light import ReferenceLightModel
from ..physics.cherenkov.primary_spectrum import PrimarySpectrum
from ..physics.cherenkov.primary_backend import PrimaryBackend, PrimarySettings
from ..physics.cherenkov.primary_field import PrimaryField

def electron_table(path):
    with np.load(path, allow_pickle=False) as data:
        energy, cosine, density = [
            np.ascontiguousarray(data[key], dtype=np.float64) for key in ("K_grid", "u_grid", "table")
        ]
    if (
        density.shape != (len(energy), len(cosine)) or np.any(np.diff(energy) <= 0.0) or np.any(np.diff(cosine) <= 0.0)
        or np.any(~np.isfinite(density)) or np.any(density < 0.0)
    ):
        raise ValueError("Invalid electron-production table")
    return ElectronYieldTable(energy, cosine, density)

class OpticalServices:
    def __init__(self, layout, profile, data_directory, compiler, *, particle="muon"):
        self.layout, self.profile, self.compiler = layout, profile, compiler
        processes = profile.processes
        iwcd = profile.name == "IWCD"
        data = self.data_directory = Path(data_directory)
        self.seed_material = SeedMaterial.read(data / f"physics/seed_{particle}.npz")
        self.material = MaterialCurve.read(data / f"physics/{particle}_water.npz")
        self.paths = PathFactory(
            modes_per_plane=profile.curve_modes_per_plane if iwcd or processes.mcs else 0,
            grid_points=profile.curve_grid_points, mcs_enabled=processes.mcs
        )
        self.wcte_primary_receiver = None
        if profile.primary_receiver_reference == "wcte_mpmt_2026":
            if profile.name != "WCTE" or profile.use_cap_centroid:
                raise ValueError("WCTE construction requires the WCTE detector profile")
            from ..detectors.wcte.photocathode import WCTEPrimaryReceiver

            self.wcte_primary_receiver = WCTEPrimaryReceiver(layout, data / "detectors/wcte_mpmt_2026_primary.npz")
        elif profile.primary_receiver_reference != "layout":
            raise ValueError("Unknown primary receiver reference")
        self.boundary = PathBoundary(layout.water)
        self.negative_cap = (
            NegativeCapReference(data / "detectors/iwcd_negative_cap.npz") if profile.use_cap_centroid else None
        )
        self.neighbors = ReceiverNeighbors(layout.position_mm)
        self.receivers = ElectronReceivers(
            layout.position_mm, layout.inward_normal, np.full(len(layout.position_mm), -1, dtype=np.int16),
            np.ones((1, 2))
        )
        settings = SpectralSettings()
        qe = profile.quantum_efficiency
        spectral_table = SpectralMomentTable.load(
            data / "physics/molecular_moments.npz", settings, response_name=profile.spectral_response_name
        )
        wavelength, weight, efficiency, _, _, rayleigh, raman, _ = spectral_arrays(settings, qe)
        optical_data = json.loads((data / "physics/wcsim_water_optics.json").read_text())
        # Turning scattering off removes both scattered arrivals and depletion of the direct beam.
        scattering = (rayleigh,
                      raman) if processes.photon_scattering else (np.zeros_like(rayleigh), np.zeros_like(raman))
        self.spectrum = PrimarySpectrum.from_quadrature(wavelength, weight, efficiency, *scattering, optical_data)
        absorption = ElectronAbsorption.from_quadrature(wavelength, weight, efficiency, optical_data)
        no_absorption = ElectronAbsorption(np.array([[0.0, 1.0], [20000.0, 1.0]]), np.array([[1.0, 0.0]]))
        survival = DirectSurvival(
            settings, qe, table=spectral_table, compiler=compiler, photon_scattering=processes.photon_scattering
        )
        molecular = None
        if iwcd or processes.photon_scattering:
            receiver_tables = ReceiverTables.create(profile.acceptance)
            receiver = MolecularReceiver(
                receiver_tables, aperture_mm=profile.aperture_mm, facing_width=0.02, compiler=compiler
            )
            atlas_name = (
                "wcte_est"
                if profile.name == "WCTE" and layout.metadata.get("placement") == "est" else profile.name.lower()
            )
            atlas = ReceiverAtlas.load(
                data / f"detectors/{atlas_name}_receiver_atlas.npz", layout.position_mm, layout.inward_normal,
                aperture_mm=profile.aperture_mm, facing_width=0.02, acceptance=profile.acceptance
            )
            molecular = MolecularTransport(layout.position_mm, layout.inward_normal, receiver, atlas, compiler=compiler)
        optics = profile.reflection_optics
        transfer = (
            build_transfer(
                layout.reflection_prism, layout.openings, layout.position_mm, layout.inward_normal, profile.acceptance,
                optics, blacksheet_bsrff=profile.blacksheet_bsrff, aperture_mm=profile.aperture_mm
            ) if iwcd or processes.reflection else None
        )
        backend = ElectronBackend(compiler, profile.acceptance) if iwcd or processes.delta_electrons else None
        cosine = np.linspace(0.0, 1.0, 4096)
        angular = profile.acceptance
        power = np.power(cosine, angular.exponent)
        acceptance_table = np.ascontiguousarray(
            (angular.low + (angular.high - angular.low) * (power /
                                                           (power + angular.half_power))) / angular.normalization
        )
        electron_settings = ElectronSettings(
            True, profile.aperture_mm, 1000.0, 2.0, float(processes.delta_electrons), 0.0, 100.0, 25.0, 18.0,
            1.384730463 / 299.792458, 0.0, True
        )
        common = (self.receivers, profile.acceptance)
        self.reference = {}
        for refined, material, absorbed, filename in ((False, self.seed_material, no_absorption, "electron_seed.npz"),
                                                      (True, self.material, absorption, "electron_refined.npz")):
            if particle != "muon":
                filename = f"electron_{particle}.npz"
            scan = ConeScan(material, None if refined else self.seed_material)
            table = electron_table(data / "physics" / filename) if backend is not None else None
            electrons = ElectronField(backend, self.receivers, table, electron_settings, absorbed, acceptance_table)
            reflection = (
                ReflectionModel(
                    transfer, scan, primary_normalization=self.seed_material.primary_normalization,
                    absorption_length_mm=optics.absorption_length_mm, double_precision=refined
                ) if transfer is not None else None
            )
            self.reference[refined] = ReferenceLightModel(
                *common, scan, electrons, molecular, reflection, survival, layout.photon_boundary,
                InteractionQuadrature(), settings, qe, spectral_table,
                primary_normalization=self.seed_material.primary_normalization,
                endpoint_aperture_mm=profile.aperture_mm, refined=refined,
                reflection_in_charge=profile.reflection_in_charge
            )
        self.primary_backend = None

    def track(self, track, *, refined, range_material=None):
        """Translate a resolved water chord into explicit material coordinates."""
        material = self.material if refined else self.seed_material
        coordinate_curve = material if range_material is None else range_material
        energy = float(coordinate_curve.range_mm_to_energy(track.full_range_mm))
        mean_range = float(material.energy_to_range_mm(energy))
        coordinate_scale = mean_range / track.full_range_mm if refined else 1.0
        direction = np.array(track.direction, dtype=np.float64, copy=True)
        if refined:
            direction /= max(float(np.linalg.norm(direction)), 1e-30)
        return ParticleTrack(
            track.start, direction, track.visible_length_mm, track.full_range_mm, energy, material,
            mean_range_mm=mean_range, range_coordinate_scale=coordinate_scale
        )

    def cells(self, track, *, refined, straight=False):
        """Keep the seed's abrupt endpoint and the final electron tail explicit."""
        length = track.energy_range_mm if refined else track.visible_length_mm
        tail = (self.material.metadata.get("subthreshold_tail_mm", 120.0) if refined else 0.0)
        if track.endpoint_mm is not None:
            length, tail = track.endpoint_mm, 0.0
        cells = ((make_cells(length, track.energy_at_distance, tail_length_mm=tail)) if NATIVE_INITIALIZER else (
            make_cells(
                length, track.energy_at_distance, tail_length_mm=tail,
                primary_cells=getattr(self, "electron_primary_cells", 4)
            )
        ))
        if refined and straight:
            direction = np.array(track.direction, dtype=np.float64, copy=True)
            direction /= np.linalg.norm(direction)
            path = dict(
                s=np.array([0.0, length]), position=np.array([track.start_mm, track.start_mm + length * direction]),
                tangent=np.array([direction, direction])
            )
            path = self.boundary.clip(path, length if track.endpoint_mm is not None else track.energy_range_mm)
            cells = constrain_cells(cells, path, self.boundary, track.energy_at_distance)
        return cells

    def primary(self, fixed):
        """Build the pose-specific receiver centroid once per global hypothesis."""
        if self.primary_backend is None:
            self.primary_backend = PrimaryBackend(self.compiler, self.profile.acceptance)
            if not NATIVE_INITIALIZER and self.profile.name == "IWCD":
                from ..detectors.iwcd.reflector_response import packed_acceptance
                self.primary_backend.acceptance = packed_acceptance(
                    self.profile.acceptance, normalization=(
                        self.seed_material.primary_normalization, self.profile.refined_light_scale,
                        self.spectrum.yield_weight.sum()
                    ), data_directory=self.data_directory
                )
        position = self.layout.position_mm
        if self.profile.use_cap_centroid:
            from ..detectors.iwcd.wavefront_centroid import positions

            original_receiver = getattr(self, "detailed_stop_native_receiver", False)
            select = primary_receiver_positions if original_receiver else positions
            position = (
                select(fixed, 1.344, position, self.layout.inward_normal, self.negative_cap)
                if original_receiver else select(
                    fixed, position, self.layout.inward_normal, self.negative_cap, data_directory=self.data_directory
                )
            )
        normal = self.layout.inward_normal
        if self.wcte_primary_receiver is not None:
            position = self.wcte_primary_receiver.positions(fixed)
            normal = self.wcte_primary_receiver.normal
        settings = PrimarySettings(
            self.profile.aperture_mm, self.seed_material.primary_normalization, 60.0, 18.0, 0.0,
            1.384730463 / 299.792458, 0.02, True, False, 1.0 - 1.0 / (1.344 * 1.344),
            chromatic_cosine_variance=getattr(self, "primary_band_variance", 0.0)
        )
        if hasattr(self, "near_pupil") and not getattr(self, "detailed_stop_native_receiver", False):
            from dataclasses import replace
            correction = self.near_pupil.receiving_correction(fixed, position)
            if NATIVE_INITIALIZER:
                position = np.ascontiguousarray(position + self.near_pupil.offset)
                return PrimaryField(
                    self.primary_backend, self.spectrum, settings, position, normal, self.receivers.module_type,
                    self.receivers.relative_efficiency
                )
            return PrimaryField(
                self.primary_backend, self.spectrum, replace(settings, apply_relative_efficiency=True),
                np.ascontiguousarray(position + self.near_pupil.offset), normal, self.near_pupil.geometry_codes,
                correction
            )
        return PrimaryField(
            self.primary_backend, self.spectrum, settings, position, normal, self.receivers.module_type,
            self.receivers.relative_efficiency
        )
