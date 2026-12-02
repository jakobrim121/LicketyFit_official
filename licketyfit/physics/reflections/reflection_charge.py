"""Guarded, cache-efficient reflected charge and first time moment.

The tiled loop changes memory access across PMTs, preserving the original four-term charge grouping and fused
time-moment operations. Initialization checks compatibility with the scalar reduction on the current compiler/CPU. If
its lowering differs, the scalar path remains the numerical reference.
"""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir

@intrinsic
def fused_multiply_add(typingctx, a, b, c):
    signature = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, sig, args):
        typ = ir.DoubleType()
        fn = builder.module.declare_intrinsic("llvm.fma", [typ], ir.FunctionType(typ, [typ, typ, typ]))
        return builder.call(fn, args)

    return (signature, codegen)

@njit(cache=True, fastmath=True)
def scalar_accumulation(incident_charge, incident_time, transfer, distance_moment, time_per_mm):
    patch_count, receiver_count = transfer.shape
    charge = np.zeros(receiver_count, dtype=np.float64)
    time_moment = np.zeros(receiver_count, dtype=np.float64)
    for i in range(receiver_count):
        charge_sum = 0.0
        moment_sum = 0.0
        for p in range(patch_count):
            up = float(incident_charge[p])
            m = up * float(transfer[p, i])
            charge_sum += m
            moment_sum += float(incident_time[p]) * m + time_per_mm * up * float(distance_moment[p, i])
        charge[i] = charge_sum
        time_moment[i] = moment_sum
    return (charge, time_moment)

@njit(cache=True, fastmath=True)
def selected_accumulation(incident_charge, incident_time, transfer, distance_moment, time_per_mm, selected):
    patch_count = transfer.shape[0]
    selected_count = selected.size
    charge = np.zeros(selected_count, dtype=np.float64)
    time_moment = np.zeros(selected_count, dtype=np.float64)
    for j in range(selected_count):
        i = selected[j]
        charge_sum = 0.0
        moment_sum = 0.0
        for p in range(patch_count):
            up = float(incident_charge[p])
            m = up * float(transfer[p, i])
            charge_sum += m
            moment_sum += float(incident_time[p]) * m + time_per_mm * up * float(distance_moment[p, i])
        charge[j] = charge_sum
        time_moment[j] = moment_sum
    return (charge, time_moment)

@njit(cache=True)
def tiled_accumulation(incident_charge, incident_time, transfer, distance_moment, time_per_mm, receiver_count):
    nblocks, patch_count, width = transfer.shape
    charge = np.zeros(nblocks * width)
    time_moment = np.zeros(nblocks * width)
    for b in range(nblocks):
        for p in range(patch_count % 4):
            up = float(incident_charge[p])
            tp = float(incident_time[p])
            ngu = time_per_mm * up
            for i in range(width):
                idx = b * width + i
                m = up * float(transfer[b, p, i])
                charge[idx] += m
                moment_sum = fused_multiply_add(tp, m, time_moment[idx])
                time_moment[idx] = fused_multiply_add(ngu, float(distance_moment[b, p, i]), moment_sum)
        for p in range(patch_count % 4, patch_count, 4):
            u0 = incident_charge[p]
            u1 = incident_charge[p + 1]
            u2 = incident_charge[p + 2]
            u3 = incident_charge[p + 3]
            t0 = incident_time[p]
            t1 = incident_time[p + 1]
            t2 = incident_time[p + 2]
            t3 = incident_time[p + 3]
            g0 = time_per_mm * u0
            g1 = time_per_mm * u1
            g2 = time_per_mm * u2
            g3 = time_per_mm * u3
            for i in range(width):
                idx = b * width + i
                m0 = u0 * float(transfer[b, p, i])
                m1 = u1 * float(transfer[b, p + 1, i])
                m2 = u2 * float(transfer[b, p + 2, i])
                m3 = u3 * float(transfer[b, p + 3, i])
                charge[idx] = charge[idx] + m0 + (m1 + m2) + m3
                moment_sum = fused_multiply_add(t0, m0, time_moment[idx])
                moment_sum = fused_multiply_add(g0, float(distance_moment[b, p, i]), moment_sum)
                moment_sum = fused_multiply_add(t1, m1, moment_sum)
                moment_sum = fused_multiply_add(g1, float(distance_moment[b, p + 1, i]), moment_sum)
                moment_sum = fused_multiply_add(t2, m2, moment_sum)
                moment_sum = fused_multiply_add(g2, float(distance_moment[b, p + 2, i]), moment_sum)
                moment_sum = fused_multiply_add(t3, m3, moment_sum)
                time_moment[idx] = fused_multiply_add(g3, float(distance_moment[b, p + 3, i]), moment_sum)
    return (charge[:receiver_count], time_moment[:receiver_count])

def pack_receivers(a, width):
    n, m = a.shape
    out = np.zeros(((m + width - 1) // width, n, width), dtype=a.dtype)
    for b in range(out.shape[0]):
        start = b * width
        stop = min(start + width, m)
        out[b, :, :stop - start] = a[:, start:stop]
    return out

class ReflectionCharge:
    """Reuse one immutable detector transfer without rebuilding tiled copies."""
    def __init__(self, transfer):
        self.transfer = transfer
        self.tiled = None

    def __call__(self, incident_charge, incident_time, selected=None):
        transfer = self.transfer
        tr, distance = transfer.transfer, transfer.distance_moment
        time_per_mm = transfer.group_time_per_mm
        if selected is not None:
            return selected_accumulation(
                incident_charge, incident_time, tr, distance, time_per_mm,
                np.ascontiguousarray(selected, dtype=np.int64)
            )
        if (
            tr.dtype != np.float32 or distance.dtype != np.float32 or incident_charge.dtype != np.float64
            or incident_time.dtype != np.float64
            or not all(a.flags.c_contiguous for a in (tr, distance, incident_charge, incident_time))
        ):
            return scalar_accumulation(incident_charge, incident_time, tr, distance, time_per_mm)
        if self.tiled is None:
            packed, packed_distance = pack_receivers(tr, 32), pack_receivers(distance, 32)
            patches, receivers = tr.shape
            rng = np.random.default_rng(71049)
            probes = [(incident_charge, incident_time)]
            for exponent in (-8.0, 0.0, 8.0):
                charge = np.exp(rng.uniform(-12.0, 2.0, patches) + exponent)
                charge[rng.random(patches) < 0.4] = 0.0
                time = rng.uniform(-50.0, 150.0, patches)
                probes.append((charge, time))
            compatible = True
            for charge, time in probes:
                expected = scalar_accumulation(charge, time, tr, distance, time_per_mm)
                actual = tiled_accumulation(charge, time, packed, packed_distance, time_per_mm, receivers)
                if not all(np.array_equal(a, b, equal_nan=True) for a, b in zip(actual, expected)):
                    compatible = False
                    break
            self.tiled = (packed, packed_distance) if compatible else False
        if self.tiled is False:
            return scalar_accumulation(incident_charge, incident_time, tr, distance, time_per_mm)
        return tiled_accumulation(incident_charge, incident_time, *self.tiled, time_per_mm, tr.shape[1])
