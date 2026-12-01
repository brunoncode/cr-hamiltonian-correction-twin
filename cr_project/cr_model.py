"""
cr_model.py -- two driven transmons under cross-resonance (CR) drive.

Forward model for reproducing Francis & Shaji, "Data-driven Hamiltonian
correction for qubits for design of gates" (arXiv:2505.02679), Eq. (1) and (3),
written in the rotating frame of the drive with the rotating-wave approximation.

Pure numpy/scipy so it runs anywhere. The same Hamiltonian is written for
Qiskit Dynamics in qiskit_dynamics_version.py.

Units: time in ns, frequencies in GHz (cycles/ns). Angular = 2*pi*f.
Basis: |n_C n_T>, index = d*n_C + n_T, with C = control, T = target.
With d = 3 this puts |00>,|01>,|10>,|11> at indices 0,1,3,4 -- i.e. the
paper's (1,2) and (4,5) matrix elements in 1-indexed form.
"""
import numpy as np

TWO_PI = 2 * np.pi
D_LEVELS = 3
DT = 0.2222222222  # ns, IBM Eagle sample time used in the paper


# --- ladder operators (Set 5) -------------------------------------------
def ladder(d=D_LEVELS):
    a = np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)
    eye = np.eye(d)
    aC = np.kron(a, eye)  # acts on control (first slot)
    aT = np.kron(eye, a)  # acts on target (second slot)
    return aC, aT


AC, AT = ladder()
NC = AC.conj().T @ AC
NT = AT.conj().T @ AT
ID = np.eye(D_LEVELS**2)


def idx(nC, nT, d=D_LEVELS):
    return d * nC + nT


# --- device parameters ---------------------------------------------------
# Typical IBM Eagle-class numbers (the paper does not report its device's).
DEFAULT_DEVICE = dict(
    fC=4.95,          # control qubit frequency, GHz
    fT=4.85,          # target qubit frequency, GHz  (Delta/2pi = +100 MHz)
    alphaC=-0.330,    # anharmonicities, GHz
    alphaT=-0.330,
    J=0.0025,         # exchange coupling, GHz (2.5 MHz)
    omega_per_amp=0.100,  # Rabi rate per unit pulse amplitude, GHz (assumed)
    xtalk=0.0,        # classical crosstalk: fraction of control drive on target
    xtalk_phase=0.0,  # its phase, rad
)


def static_hamiltonian(p):
    """Eq. (1) without drives, in the frame rotating at the target frequency.

    Duffing oscillators (Set 5 ladder + anharmonic term, Set 6) coupled by the
    hopping term J(aC^dag aT + aC aT^dag) from Set 7.
    """
    fd = p["fT"]  # CR: drive at the TARGET's frequency
    H = ((p["fC"] - fd) * NC + (p["fT"] - fd) * NT
         + 0.5 * p["alphaC"] * NC @ (NC - ID)
         + 0.5 * p["alphaT"] * NT @ (NT - ID)
         + p["J"] * (AC.conj().T @ AT + AC @ AT.conj().T))
    return TWO_PI * H


def drive_operator(p, amp_C, amp_T=0.0):
    """Drive part of Eq. (1) after the RWA, per unit envelope s(t).

    Lab frame: Omega*s(t)*cos(w_d t)*(a + a^dag)  ->  (Omega/2)*s(t)*(a + a^dag).
    Control gets the CR tone; the target can get its own tone (amp_T).
    Optional classical crosstalk: a copy of the control drive leaks onto the
    target with relative size xtalk and phase xtalk_phase.
    """
    wC = TWO_PI * p["omega_per_amp"] * amp_C
    wT = TWO_PI * p["omega_per_amp"] * amp_T
    H = 0.5 * wC * (AC + AC.conj().T) + 0.5 * wT * (AT + AT.conj().T)
    if p.get("xtalk", 0.0):
        e = p["xtalk"] * np.exp(1j * p["xtalk_phase"])
        H = H + 0.5 * wC * (e * AT.conj().T + np.conj(e) * AT)
    return H


# --- Gaussian-square pulse, piecewise-constant propagation ---------------
RISE_DT = 32          # rise and fall, each, in samples (paper: 32 dt)
N_SUB = 16            # piecewise-constant sub-steps across each rise/fall


def _rise_envelope():
    """Lifted Gaussian rise, sampled at sub-step midpoints (0 -> 1)."""
    sigma = RISE_DT / 2
    tmid = (np.arange(N_SUB) + 0.5) * RISE_DT / N_SUB  # samples
    g = np.exp(-0.5 * ((tmid - RISE_DT) / sigma) ** 2)
    g0 = np.exp(-0.5 * (RISE_DT / sigma) ** 2)
    return (g - g0) / (1 - g0)


RISE_S = _rise_envelope()


def expm_herm(H, t):
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * w * t)) @ V.conj().T


def propagators(H0, Hd, D=None, flat_samples=None):
    """Unitaries U(T) for Gaussian-square pulses with the given flat lengths.

    Total Hamiltonian at envelope value s: H0 + s*(Hd + D).
    The rise/fall unitaries are shared by every duration; only the flat part
    changes, so all durations come from one diagonalization. All sub-step
    Hamiltonians are diagonalized in one batched call for speed.
    """
    Hs = Hd if D is None else Hd + D
    tau = RISE_DT * DT / N_SUB
    svals = np.concatenate([RISE_S, [1.0]])
    Hstack = H0[None] + svals[:, None, None] * Hs[None]
    w, V = np.linalg.eigh(Hstack)
    steps = (V * np.exp(-1j * w * tau)[:, None, :]) @ np.conj(np.swapaxes(V, 1, 2))
    U_rise = np.eye(H0.shape[0], dtype=complex)
    for k in range(N_SUB):
        U_rise = steps[k] @ U_rise
    U_fall = np.eye(H0.shape[0], dtype=complex)
    for k in reversed(range(N_SUB)):
        U_fall = steps[k] @ U_fall
    wf, Vf = w[-1], V[-1]
    out = []
    for n in flat_samples:
        U_flat = (Vf * np.exp(-1j * wf * n * DT)) @ Vf.conj().T
        out.append(U_fall @ U_flat @ U_rise)
    return out


def total_duration_ns(flat_samples):
    return (np.asarray(flat_samples) + 2 * RISE_DT) * DT


# --- measurement ---------------------------------------------------------
def qubit_probs(psi):
    """Populations of |00>,|01>,|10>,|11> as a 2-level discriminator reads them.

    Leaked |2> is read as |1> (a common approximation for IBM readout).
    This is the 'trace out the third level' step (Set 12 bonus).
    """
    pop = np.abs(psi) ** 2
    P = np.zeros(4)
    for nC in range(D_LEVELS):
        for nT in range(D_LEVELS):
            P[2 * min(nC, 1) + min(nT, 1)] += pop[idx(nC, nT)]
    return P


def basis_state(nC, nT):
    v = np.zeros(D_LEVELS**2, dtype=complex)
    v[idx(nC, nT)] = 1.0
    return v


def confusion_matrix(e01, e10):
    """Two-qubit readout matrix from per-qubit error rates (Set 12, 2b).

    e01 = P(read 1 | prepared 0), e10 = P(read 0 | prepared 1).
    """
    m = np.array([[1 - e01, e10], [e01, 1 - e10]])
    return np.kron(m, m)  # columns: true state, rows: reported state


def simulate(p, amp_C, amp_T, flat_samples, init_states, D=None, M=None):
    """Probability vectors P[state, duration, outcome] for the given pulses.

    D: drive correction (multiplies the envelope), M: static correction --
    the D-hat and M-hat of the paper's Eq. (3).
    """
    H0 = static_hamiltonian(p) if M is None else static_hamiltonian(p) + M
    Hd = drive_operator(p, amp_C, amp_T)
    Us = propagators(H0, Hd, D, flat_samples)
    out = np.zeros((len(init_states), len(flat_samples), 4))
    for i, (nC, nT) in enumerate(init_states):
        psi0 = basis_state(nC, nT)
        for j, U in enumerate(Us):
            out[i, j] = qubit_probs(U @ psi0)
    return out


# --- effective CR Hamiltonian (Pauli coefficients) ------------------------
def effective_cr_rates(p, amp_C):
    """First-order-in-drive target drive rates, from dressed states.

    r_c = <c,0~| H_drive |c,1~> for control in |c>, where |~> are eigenstates
    of the undriven Hamiltonian (the j/Delta dressing of Set 7 and Set 9).
    Returns (IX, ZX) with H_eff = IX * (I x X) + ZX * (Z x X), in GHz.
    """
    H0 = static_hamiltonian(p)
    Hd = drive_operator(p, amp_C, 0.0)
    w, V = np.linalg.eigh(H0)
    # match each eigenvector to the bare state it overlaps most
    dressed = {}
    for nC in range(2):
        for nT in range(2):
            k = np.argmax(np.abs(V[idx(nC, nT), :]))
            vec = V[:, k]
            dressed[(nC, nT)] = vec * np.exp(-1j * np.angle(vec[idx(nC, nT)]))
    r = []
    for c in range(2):
        r.append(dressed[(c, 0)].conj() @ Hd @ dressed[(c, 1)] / TWO_PI)
    r0, r1 = (x.real for x in r)
    return 0.5 * (r0 + r1), 0.5 * (r0 - r1)


def conditional_rates(H0, Hd):
    """Complex target-drive rates r_c = <c,0~|Hd|c,1~> (GHz), c = 0, 1.

    |r_c| is how fast the target rotates when the control is in |c>; this is
    what population data can pin down. The phase of r_c (X vs Y axis) is not.
    """
    w, V = np.linalg.eigh(H0)
    dressed = {}
    for nC in range(2):
        for nT in range(2):
            k = np.argmax(np.abs(V[idx(nC, nT), :]))
            vec = V[:, k]
            dressed[(nC, nT)] = vec * np.exp(-1j * np.angle(vec[idx(nC, nT)]))
    return np.array([dressed[(c, 0)].conj() @ Hd @ dressed[(c, 1)] / TWO_PI
                     for c in range(2)])


def static_zz(H0):
    """ZZ shift E11 - E10 - E01 + E00 of the undriven dressed levels (GHz)."""
    w, V = np.linalg.eigh(H0)
    E = {}
    for nC in range(2):
        for nT in range(2):
            E[(nC, nT)] = w[np.argmax(np.abs(V[idx(nC, nT), :]))]
    return (E[(1, 1)] - E[(1, 0)] - E[(0, 1)] + E[(0, 0)]) / TWO_PI


# --- measuring the target in the X or Y basis (Set 6 / Set 12 tomography) --
_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
_SDG = np.diag([1, -1j])
PRE_ROT = {"Z": np.eye(2), "X": _H, "Y": _H @ _SDG}


def target_rotation(basis):
    """Ideal pre-measurement rotation on the target's 0/1 block (|2> untouched)."""
    R3 = np.eye(D_LEVELS, dtype=complex)
    R3[:2, :2] = PRE_ROT[basis]
    return np.kron(np.eye(D_LEVELS), R3)


def simulate_tomo(p, amp_C, amp_T, flat_samples, init_states, D=None, M=None,
                  bases=("Z", "X", "Y")):
    """Like simulate(), but returns P[state, duration, basis, outcome]."""
    H0 = static_hamiltonian(p) if M is None else static_hamiltonian(p) + M
    Hd = drive_operator(p, amp_C, amp_T)
    Us = propagators(H0, Hd, D, flat_samples)
    R = [target_rotation(b) for b in bases]
    out = np.zeros((len(init_states), len(flat_samples), len(bases), 4))
    for i, (nC, nT) in enumerate(init_states):
        psi0 = basis_state(nC, nT)
        for j, U in enumerate(Us):
            psi = U @ psi0
            for k, Rk in enumerate(R):
                out[i, j, k] = qubit_probs(Rk @ psi)
    return out
