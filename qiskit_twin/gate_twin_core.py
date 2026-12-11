"""
gate_twin_core.py -- shared math for the gate-level twin experiment.

The cross-resonance (CR) pulse is reduced to its effective two-qubit
Hamiltonian (Magesan & Gambetta, arXiv:1804.04073):

    H_eff = IX*(I x X) + IY*(I x Y) + ZX*(Z x X) + ZY*(Z x Y) + ZZ*(Z x Z)

Coefficients are in MHz; time is in microseconds, so U = exp(-2*pi*i*H*t).

Qubit order follows Qiskit (little-endian): qubit 1 = control, qubit 0 =
target. A Pauli label like "ZX" means Z on the control and X on the target,
and basis index = 2*control + target. So the bitstring "10" in Qiskit counts
means control = 1, target = 0 -- the same |control, target> order used in the
report.

This file uses only numpy/scipy, so the fit and the gate check run anywhere.
qiskit_gate_twin.py uses Qiskit to build the operators, simulate the device
and decompose the gates.
"""
import numpy as np
from scipy.optimize import least_squares

PAULI_TERMS = ["IX", "IY", "ZX", "ZY", "ZZ"]
_P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
      "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}


def pauli_matrix(label):
    """Little-endian: first character acts on qubit 1 (control)."""
    return np.kron(_P[label[0]], _P[label[1]]).astype(complex)


PAULI_MATS = {k: pauli_matrix(k) for k in PAULI_TERMS}


def h_matrix(coeffs):
    """Hamiltonian in rad/us from a dict of Pauli coefficients in MHz."""
    H = np.zeros((4, 4), dtype=complex)
    for k, v in coeffs.items():
        H += v * PAULI_MATS[k]
    return 2 * np.pi * H


def unitary(coeffs, t_us):
    w, V = np.linalg.eigh(h_matrix(coeffs))
    return (V * np.exp(-1j * w * t_us)) @ V.conj().T


# Pre-measurement rotation on the target (qubit 0) for each basis.
_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
_SDG = np.diag([1, -1j])
BASIS_ROT = {"Z": np.eye(4),
             "X": np.kron(np.eye(2), _H),
             "Y": np.kron(np.eye(2), _H @ _SDG)}


def confusion_matrix(e01, e10):
    """Per-qubit readout error, P(read 1|0) = e01, P(read 0|1) = e10."""
    m = np.array([[1 - e01, e10], [e01, 1 - e10]])
    return np.kron(m, m)  # columns: true state, rows: reported state


def probabilities(coeffs, durations_us, controls, bases, M=None):
    """P[control state, duration, basis, outcome] with outcome index 2c + t."""
    out = np.zeros((len(controls), len(durations_us), len(bases), 4))
    w, V = np.linalg.eigh(h_matrix(coeffs))
    for i, c in enumerate(controls):
        psi0 = np.zeros(4, dtype=complex)
        psi0[2 * c] = 1.0  # target starts in |0>
        for j, t in enumerate(durations_us):
            psi = (V * np.exp(-1j * w * t)) @ (V.conj().T @ psi0)
            for k, b in enumerate(bases):
                out[i, j, k] = np.abs(BASIS_ROT[b] @ psi) ** 2
    return out if M is None else out @ M.T


def target_bloch(P):
    """Target <sigma> from outcome probabilities (any control outcome)."""
    return (P[..., 0] + P[..., 2]) - (P[..., 1] + P[..., 3])


def add(a, b):
    return {k: a.get(k, 0.0) + b.get(k, 0.0) for k in PAULI_TERMS}


def fit_correction(data, model, durations_us, train, controls, bases, M,
                   rng, n_starts=4, windows=(3, 5, 7, 10)):
    """Fit Pauli corrections (MHz) so that model + correction matches data.

    Like the paper, start from a zero correction. Two additions found to be
    necessary in the pulse-level twin: fit the shortest pulses first and widen
    the window (curriculum), and keep the best of a few random restarts.
    """
    def resid_for(cols):
        def resid(x):
            corr = dict(zip(PAULI_TERMS, x))
            P = probabilities(add(model, corr), durations_us[cols], controls,
                              bases, M)
            return (P - data[:, cols]).ravel()
        return resid

    best = None
    for s in range(n_starts):
        x = np.zeros(len(PAULI_TERMS)) if s == 0 else rng.normal(0, 0.5, len(PAULI_TERMS))
        for n in windows:
            sol = least_squares(resid_for(train[:n]), x)
            x = sol.x
        if best is None or sol.cost < best.cost:
            best = sol
    return dict(zip(PAULI_TERMS, best.x))


def l1_loss(P_model, P_data, cols):
    """The paper's Eq. (4): sum of |P - Ps| over durations and outcomes."""
    return float(np.abs(P_model[:, cols] - P_data[:, cols]).sum())


def sample(P, shots, rng):
    """Finite-shot estimate of each probability vector (multinomial)."""
    flat = P.reshape(-1, 4)
    flat = flat / flat.sum(1, keepdims=True)
    counts = np.array([rng.multinomial(shots, p) for p in flat])
    return (counts / shots).reshape(P.shape)


# --- is the gate equivalent to a CNOT? ------------------------------------
_MAGIC = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]]) / np.sqrt(2)


def makhlin(U):
    """Makhlin invariants (G1, G2); equal for gates equal up to 1-qubit gates.

    CNOT gives (0, 1); the identity gives (1, 3).
    """
    UB = _MAGIC.conj().T @ U @ _MAGIC
    m = UB.T @ UB
    d = np.linalg.det(U)
    return np.trace(m) ** 2 / (16 * d), (np.trace(m) ** 2 - np.trace(m @ m)) / (4 * d)


def cnot_distance(U):
    """0 exactly when U equals a CNOT up to single-qubit gates."""
    g1, g2 = makhlin(U)
    return float(abs(g1) + abs(g2 - 1))


def best_cnot_time(coeffs, t_grid_us, tol=0.02):
    """Shortest pulse length giving a CNOT-equivalent gate.

    CNOT equivalence recurs periodically, so take the FIRST local minimum of
    the distance that falls below tol; if none does, the overall minimum.
    """
    d = np.array([cnot_distance(unitary(coeffs, t)) for t in t_grid_us])
    for k in range(1, len(d) - 1):
        if d[k] <= d[k - 1] and d[k] <= d[k + 1] and d[k] < tol:
            return t_grid_us[k], d[k], d
    k = int(np.argmin(d))
    return t_grid_us[k], d[k], d
