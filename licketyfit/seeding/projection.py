"""Move proposed starts into active water without changing their energy."""

import numpy as np

def project_ml_vertex(vertex, detector, inset_mm=0.5):
    """Bisect the centre-to-vertex ray until a convex-IWCD start is contained."""
    vertex = np.asarray(vertex, dtype=float)
    if np.any(~np.isfinite(vertex)):
        raise ValueError("Nonfinite ML vertex")
    if detector.contains(vertex, extra_margin_mm=inset_mm):
        return vertex, False
    centre = np.asarray(detector.reference_center, dtype=float)
    if not detector.contains(centre, extra_margin_mm=inset_mm):
        raise ValueError("Detector reference centre is not an interior point")
    lower, upper = 0.0, 1.0
    for _ in range(50):
        middle = (lower + upper) / 2
        if detector.contains(centre + middle * (vertex - centre), extra_margin_mm=inset_mm):
            lower = middle
        else:
            upper = middle
    return centre + lower * (vertex - centre), True

def project_point_to_active_water(detector, point_mm, *, relative_inset=1e-3):
    """Use the detector's exact boundary to make a safe navigation reference.

    A point-source fit can lie outside water because a track is an extended source. Preserve that original estimate in
    diagnostics; use this projected point only to propose contained tracks. WCTE dome exclusions remain active.
    """
    point = np.asarray(point_mm, dtype=np.float64)
    if point.shape != (3, ) or not np.all(np.isfinite(point)):
        return None
    if detector.contains(point, tolerance_mm=1e-5):
        return np.ascontiguousarray(point, dtype=np.float64)
    centre = np.asarray(detector.reference_center, dtype=np.float64)
    if centre.shape != (3, ) or not detector.contains(centre, tolerance_mm=1e-5):
        return None
    displacement = point - centre
    if float(np.linalg.norm(displacement)) <= 0:
        return np.ascontiguousarray(centre, dtype=np.float64)
    try:
        boundary = detector.project_step(centre, displacement)
    except Exception:
        return None
    inset = min(max(float(relative_inset), 1e-9), 0.1)
    reference = centre + (1.0 - inset) * (boundary - centre)
    if not detector.contains(reference, tolerance_mm=1e-5):
        return None
    return np.ascontiguousarray(reference, dtype=np.float64)
