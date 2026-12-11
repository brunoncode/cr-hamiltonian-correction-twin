"""
qiskit_dynamics_version.py -- the same forward model, written for Qiskit Dynamics.

Status note (checked Nov 2026): Qiskit Pulse was removed in Qiskit 2.0, and
pulse-level access to IBM hardware ended in early 2025. Qiskit Dynamics,
the pulse-level simulator, is still installable (v0.6.0), but its repository was
archived on 2025-10-31, so pin the version:

    pip install "qiskit-dynamics==0.6.0" numpy scipy matplotlib

This file was written against the Qiskit Dynamics Solver/Signal API but could
not be executed where it was drafted. Run it once: the last lines compare its
populations against cr_model.py (the tested numpy version), and they should
agree to a few parts in 1000.

Differences from cr_model.py:
  * Lab frame with the real cos(w t) carrier, like the paper's Eq. (1).
    The solver moves into a rotating frame and applies the RWA internally
    (rwa_cutoff_freq), which turns it back into the cr_model.py Hamiltonian.
  * The ODE is solved continuously instead of piecewise-constant.
"""
import numpy as np
from qiskit_dynamics import Solver, Signal

import cr_model as cr

p = dict(cr.DEFAULT_DEVICE)
aC, aT, NC, NT, ID = cr.AC, cr.AT, cr.NC, cr.NT, cr.ID

# --- Eq. (1) in the lab frame (units: GHz and ns, angular = 2*pi*f) --------
H0_lab = cr.TWO_PI * (p["fC"] * NC + p["fT"] * NT
                      + 0.5 * p["alphaC"] * NC @ (NC - ID)
                      + 0.5 * p["alphaT"] * NT @ (NT - ID)
                      + p["J"] * (aC.conj().T @ aT + aC @ aT.conj().T))
drive_C = cr.TWO_PI * p["omega_per_amp"] * (aC + aC.conj().T)  # x amplitude x s(t) cos(w t)
drive_T = cr.TWO_PI * p["omega_per_amp"] * (aT + aT.conj().T)

# Rotating frame at the drive (= target) frequency on both transmons.
frame = cr.TWO_PI * p["fT"] * (NC + NT)

solver = Solver(
    static_hamiltonian=H0_lab,
    hamiltonian_operators=[drive_C, drive_T],
    rotating_frame=frame,
    rwa_cutoff_freq=2.0 * p["fT"],  # keep slow terms, drop the ~2w ones
)


def gaussian_square(total_ns):
    """Envelope s(t) matching cr_model: lifted Gaussian rise/fall, flat top."""
    r = cr.RISE_DT * cr.DT
    sigma = r / 2
    g0 = np.exp(-0.5 * (r / sigma) ** 2)

    def s(t):
        t = np.asarray(t, dtype=float)
        rise = (np.exp(-0.5 * ((t - r) / sigma) ** 2) - g0) / (1 - g0)
        fall = (np.exp(-0.5 * ((t - (total_ns - r)) / sigma) ** 2) - g0) / (1 - g0)
        return np.where(t < r, rise, np.where(t > total_ns - r, fall, 1.0))
    return s


def run(amp_C, amp_T, total_ns, init=(0, 0)):
    env = gaussian_square(total_ns)
    signals = [
        Signal(envelope=lambda t: amp_C * env(t), carrier_freq=p["fT"]),
        Signal(envelope=lambda t: amp_T * env(t), carrier_freq=p["fT"]),
    ]
    psi0 = cr.basis_state(*init)
    sol = solver.solve(t_span=[0.0, total_ns], y0=psi0, signals=signals,
                       atol=1e-9, rtol=1e-9, method="DOP853")
    return cr.qubit_probs(np.asarray(sol.y[-1]))  # populations: frame-independent


if __name__ == "__main__":
    flat = 320 + 128 * np.arange(0, 20, 5)
    totals = cr.total_duration_ns(flat)
    ref = cr.simulate(p, 0.4, 0.0, flat, [(0, 0)])[0]
    for T, P_ref in zip(totals, ref):
        P_qd = run(0.4, 0.0, T)
        print(f"T = {T:6.1f} ns  Qiskit Dynamics {np.round(P_qd, 4)}  "
              f"numpy model {np.round(P_ref, 4)}  max diff {abs(P_qd - P_ref).max():.1e}")
