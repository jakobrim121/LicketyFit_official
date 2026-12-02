"""Match timing quadrature labels before taking a physical derivative.

A single Gauss node is stored in the left slot, even when it corresponds to an almost degenerate pair's right node.
Match by arrival time across that branch. Permuting two labels preserves the entire photon arrival measure; no mass,
time, likelihood, or physical source is approximated here.
"""

from numba import njit

@njit(cache=True)
def align(old_mass, old_time, new_mass, new_time):
    mass, time = new_mass.copy(), new_time.copy()
    bins, count = len(old_mass) // 2, 0
    for b in range(bins):
        for i in range(old_mass.shape[1]):
            old_left, old_right = old_mass[b, i] > 0.0, old_mass[b + bins, i] > 0.0
            new_left, new_right = new_mass[b, i] > 0.0, new_mass[b + bins, i] > 0.0
            swap = False
            if old_left != old_right and (new_left or new_right):
                old_row = b if old_left else b + bins
                if new_left and new_right:
                    closest_left = abs(new_time[b, i] -
                                       old_time[old_row, i]) <= abs(new_time[b + bins, i] - old_time[old_row, i])
                    swap = closest_left != old_left
                else:
                    swap = old_left != new_left
            elif old_left and old_right and new_left != new_right:
                new_row = b if new_left else b + bins
                closest_left = abs(old_time[b, i] -
                                   new_time[new_row, i]) <= abs(old_time[b + bins, i] - new_time[new_row, i])
                swap = closest_left != new_left
            if swap:
                mass[b, i], mass[b + bins, i] = new_mass[b + bins, i], new_mass[b, i]
                time[b, i], time[b + bins, i] = new_time[b + bins, i], new_time[b, i]
                count += 1
    return mass, time, count
