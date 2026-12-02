"""Detector-owned geometry, PMT response and absolute-light calibrations.

These settings describe geometry, phototubes, digit selection and seeding. The water physics and final inference are
shared by IWCD and WCTE.
"""

from dataclasses import dataclass
from .angular_acceptance import IWCD_ACCEPTANCE, WCTE_ACCEPTANCE
from .quantum_efficiency import relative_r14374_qe
from ..readout.event_response import ResponseSettings
from ..physics.reflections.reflection_transfer import ReflectionOptics
from ..physics.processes import Processes

@dataclass(frozen=True)
class DetectorProfile:
    name: str
    aperture_mm: float
    acceptance: object
    response: ResponseSettings
    seed_light_scale: float
    refined_light_scale: float
    use_iwcd_ml: bool
    use_cap_centroid: bool
    reflection_optics: ReflectionOptics
    quantum_efficiency: object = relative_r14374_qe
    spectral_response_name: str = "r14374_relative_qe"
    blacksheet_bsrff: float = 2.5  # WCSim scale factor, not reflectance probability.
    input_pmt_id_offset: int = 0
    charge_normalization: str = "global_scale"
    primary_receiver_reference: str = "layout"
    curve_modes_per_plane: int = 4
    curve_grid_points: int = 41
    analytic_seed_candidates: int = 2
    prompt_charge_selection: bool = False
    digitizer_integration_window_ns: float = 40.0
    iwcd_water_raman: bool = False
    processes: Processes = Processes()
    reflection_in_charge: bool = True

IWCD_SIMULATION = DetectorProfile(
    "IWCD", 40.0, IWCD_ACCEPTANCE, ResponseSettings("wcsim_r12199_ski", "iwcd_r12199", gain_pe=1.0044145527814279),
    0.0053918275897535655, 0.0056074266489843224, True, True,
    ReflectionOptics(88996.09802858661, 1.384730463081079, 0.12560474934849003,
                     2.5), digitizer_integration_window_ns=64.0, processes=Processes(michel_electrons=True)
)

WCTE_SIMULATION = DetectorProfile(
    "WCTE", 45.0, WCTE_ACCEPTANCE, ResponseSettings("wcsim_r14374_ski", "wcte_r14374"),
    0.0056447235183961775, 0.0056447235183961775, False, False,
    ReflectionOptics(88996.09802858661, 1.384730463081079, 0.12560474934849003,
                     2.5), input_pmt_id_offset=1, charge_normalization="global_scale",
    primary_receiver_reference="wcte_mpmt_2026", curve_modes_per_plane=4, curve_grid_points=81,
    analytic_seed_candidates=8, prompt_charge_selection=True, digitizer_integration_window_ns=144.0
)

# The inherited QE spectral shape and water-reflection constants are shared. Aperture, charge law, timing and geometry
# remain detector-owned. This WCTE profile uses its fixed refined light scale and 144 ns source-group limit. The
# selected likelihood also supports event-mean normalization when requested.
