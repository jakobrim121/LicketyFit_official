"""Local cubic interpolation of event-independent physical source slopes.

The compact IWCD branch differentiates the same covariance interpolant used in the score. Without that grid, the older
slope table supplies range derivatives and the loss derivative is evaluated locally. Unsupported cases fall back to
implicit differentiation of the direct covariance solve.
"""

from licketyfit.physics.energy_loss.collision_process import physics_data
from functools import lru_cache
import numpy as np
from licketyfit.physics.secondary_electrons.implicit_response import ImplicitLocalResponse, derivative
from licketyfit.physics.secondary_electrons.local_response import pack, SCALES

def weights(nodes, x):
    return np.array([np.prod([(x - nodes[k]) / (nodes[j] - nodes[k]) for k in range(4) if k != j]) for j in range(4)])

def physical_table():
    return _physical_table(physics_data())

@lru_cache(maxsize=4)
def _physical_table(data):
    """Load the older derivative table, used outside the covariance-grid branch."""
    path = (data / "native_physical_slope_grid65_v1.npz")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}

class PhysicalSlopeResponse(ImplicitLocalResponse):
    def update(self, range_mm, loss):
        x = np.array([range_mm, loss], float)
        if self.calls and np.array_equal(x, self.x):
            return
        if self.statistics.physical_grid is not None:
            tabulated = self.statistics.physical_grid.response(*x)
            if tabulated is not None:
                self.center = self.statistics.parameters(*x)
                if not self.center.get("interpolated_physical_covariance", False):
                    return super().update(*x)
                self.jacobian = tabulated[1]
                self.x, self.value = x, pack(self.center)
                self.calls += 1
                self.implicit_detail = dict(physical_covariance_grid=True)
                return
        table = physical_table()
        rg = table["log_ranges"]
        lg = table["losses"]
        u = np.log(x[0])
        v = x[1]
        if not (rg[0] <= u <= rg[-1] and lg[0] <= v <= lg[-1]):
            return super().update(*x)
        i = int(np.clip(np.searchsorted(rg, u) - 2, 0, len(rg) - 4))
        j = int(np.clip(np.searchsorted(lg, v) - 2, 0, len(lg) - 4))
        if not np.all(table["valid"][i:i + 4, j:j + 4]):
            return super().update(*x)
        wr = weights(rg[i:i + 4], u)
        wl = weights(lg[j:j + 4], v)
        jacobian = np.einsum("i,j,ijab->ab", wr, wl, table["jacobian"][i:i + 4, j:j + 4])
        if not np.isfinite(jacobian).all():
            return super().update(*x)
        center = self.statistics.parameters(*x)
        # Loss slopes vary too rapidly for the coarse physical table. Differentiate that axis locally; retain the table
        # only for range.
        try:
            local, detail = derivative(self.statistics, x, center, axes=(1, ))
            jacobian[:, 1] = local[:, 1]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            h = 1e-5
            plus = x.copy()
            minus = x.copy()
            plus[1] += h
            minus[1] -= h
            jacobian[:, 1] = (pack(self.statistics.parameters(*plus)) -
                              pack(self.statistics.parameters(*minus))) / (2 * h / SCALES[1])
            detail = dict(fallback="exact central loss solves", reason=str(error))
        self.x, self.center, self.value, self.jacobian = (x, center, pack(center), jacobian)
        self.calls += 1
        self.implicit_detail = dict(
            physical_derivative_table=True, table_axes=[0], loss_derivative=detail, cell=[i, j],
            scored_law_changed=False
        )
