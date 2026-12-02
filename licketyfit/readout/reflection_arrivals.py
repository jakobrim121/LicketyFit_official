"""Exact discrete arrival measure for the model's reflected surface patches.

This removes a timing histogram approximation, not the optical approximation: the incident source and one-bounce surface
transfer are still those of the supplied fitter. Static detector transfer arrays retain float32 precision; dynamic
source charge and time, multiplication, and accumulation use float64.
"""

import math

import numpy as np
from numba import njit

@njit(cache=True)
def reflected_arrivals(
    incident_charge, incident_time, transfer, flight_time, observed_charge, observed_time, inverse_sigma
):
    """Return sorted masses, mass*time, and total mass for every active PMT.

    A stable insertion sort preserves the original patch order at equal times. Columns with no usable observed time
    contribute no timing likelihood and need no reflection workspace. Zero slots remain at the end of each row.
    """
    receiver_count = transfer.shape[0]
    patch_count = len(incident_charge)
    mass = np.zeros((receiver_count, patch_count))
    mass_time = np.zeros((receiver_count, patch_count))
    total = np.zeros(receiver_count)
    for receiver in range(receiver_count):
        if (
            observed_charge[receiver] <= 0 or not math.isfinite(observed_time[receiver]) or inverse_sigma[receiver] <= 0
        ):
            continue
        times = np.empty(patch_count)
        used = 0
        for patch in range(patch_count):
            intensity = float(incident_charge[patch]) * float(transfer[receiver, patch])
            time = float(incident_time[patch]) + float(flight_time[receiver, patch])
            if (intensity <= 0 or not math.isfinite(intensity) or not math.isfinite(time)):
                continue
            total[receiver] += intensity
            position = used
            while position > 0 and time < times[position - 1]:
                times[position] = times[position - 1]
                mass[receiver, position] = mass[receiver, position - 1]
                mass_time[receiver, position] = mass_time[receiver, position - 1]
                position -= 1
            times[position] = time
            mass[receiver, position] = intensity
            mass_time[receiver, position] = intensity * time
            used += 1
    return mass, mass_time, total
