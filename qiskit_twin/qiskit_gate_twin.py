"""
qiskit_gate_twin.py -- the twin experiment at the gate level, with Qiskit.

What it does
  1. Takes the cross-resonance Pauli rates (IX, IY, ZX, ZY, ZZ) for two cases:
     the textbook transmon model, and a hidden "true device" that adds 5% drive
     crosstalk and a 15% larger coupling J. Both come from ../cr_model.py.
  2. Simulates the device in Qiskit: one circuit per (initial control state,
     pulse duration, target measurement basis), with the CR pulse as a
     two-qubit unitary. Qiskit Aer runs them with readout error and 4000 shots.
  3. Fits Pauli corrections to the model, as the paper fits its correction
     matrices: once from Z-basis populations only (what the paper measured),
     and once with target X/Y measurements added (the proposed follow-up).
  4. Asks the gate-design question the paper doesn't answer: at what pulse
     length does each model predict a CNOT-equivalent gate, and is that right?

Run
    pip install qiskit qiskit-aer numpy scipy matplotlib
    python qiskit_gate_twin.py                 # device = Qiskit Aer
    python qiskit_gate_twin.py --device numpy  # same experiment without Qiskit

Outputs: results_<device>.txt and figures/ next to this file.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # for cr_model.py
import cr_model as cr  # noqa: E402
import gate_twin_core as core  # noqa: E402

# ------------------------------------------------------------------ settings
TRUE_DEVICE = dict(cr.DEFAULT_DEVICE, J=1.15 * cr.DEFAULT_DEVICE["J"],
                   xtalk=0.05, xtalk_phase=0.6)
MODEL_DEVICE = dict(cr.DEFAULT_DEVICE)
READOUT = dict(e01=0.012, e10=0.030)
SHOTS = 4000
FLAT = 320 + 128 * np.arange(20)                 # the paper's pulse grid
DUR_US = cr.total_duration_ns(FLAT) / 1000       # 0.085 ... 0.626 us
TRAIN, VALID = np.arange(10), np.arange(10, 20)
CONTROLS = [0, 1]                                # |00> and |10>
BASES = ["Z", "X", "Y"]

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_UNC, C_ZONLY, C_TOMO, C_TRUE = "#f47230", "#00b894", "#257de0", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.dpi": 150})


def pauli_rates(params, amp_C):
    """Effective CR Pauli coefficients in MHz from the 3-level transmon model."""
    H0 = cr.static_hamiltonian(params)
    r0, r1 = cr.conditional_rates(H0, cr.drive_operator(params, amp_C)) * 1e3
    s, d = (r0 + r1) / 2, (r0 - r1) / 2
    return dict(IX=s.real, IY=-s.imag, ZX=d.real, ZY=-d.imag,
                ZZ=cr.static_zz(H0) * 1e3 / 4)  # (zeta/4) Z x Z gives shift zeta


# ------------------------------------------------------------------ device
def run_device_aer(truth, seed):
    """The simulated device, in Qiskit: build circuits, run on Aer with noise."""
    from scipy.linalg import expm
    from qiskit import QuantumCircuit, transpile
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError

    H = SparsePauliOp.from_list([(k, v) for k, v in truth.items()])
    Hm = H.to_matrix()
    # Guard against a qubit-order mix-up between Qiskit and gate_twin_core.
    assert np.allclose(2 * np.pi * Hm, core.h_matrix(truth)), "qubit order mismatch"

    circuits, keys = [], []
    for c in CONTROLS:
        for j, t in enumerate(DUR_US):
            U = expm(-2j * np.pi * Hm * t)
            for b in BASES:
                qc = QuantumCircuit(2, name=f"c{c}_t{j}_{b}")
                if c == 1:
                    qc.x(1)                      # control = qubit 1
                qc.unitary(U, [0, 1], label="CR")
                if b == "X":
                    qc.h(0)                      # target = qubit 0
                elif b == "Y":
                    qc.sdg(0)
                    qc.h(0)
                qc.measure_all()
                circuits.append(qc)
                keys.append((c, j, b))

    noise = NoiseModel()
    noise.add_all_qubit_readout_error(ReadoutError(
        [[1 - READOUT["e01"], READOUT["e01"]], [READOUT["e10"], 1 - READOUT["e10"]]]))
    sim = AerSimulator(noise_model=noise, seed_simulator=seed)
    result = sim.run(transpile(circuits, sim), shots=SHOTS).result()

    data = np.zeros((len(CONTROLS), len(DUR_US), len(BASES), 4))
    for n, (c, j, b) in enumerate(keys):
        counts = result.get_counts(n)
        for bits, k in counts.items():         # bits = "q1 q0" = control, target
            data[c, j, BASES.index(b), int(bits.replace(" ", ""), 2)] = k / SHOTS
    return data, circuits[BASES.index("X")]   # one example circuit to draw


def run_device_numpy(truth, rng):
    M = core.confusion_matrix(**READOUT)
    return core.sample(core.probabilities(truth, DUR_US, CONTROLS, BASES, M), SHOTS, rng), None


def weyl_coordinates(coeffs, t_us):
    """Weyl-chamber coordinates (a, b, c) from Qiskit; CNOT is (pi/4, 0, 0)."""
    try:
        from qiskit.synthesis import TwoQubitWeylDecomposition
        d = TwoQubitWeylDecomposition(core.unitary(coeffs, t_us))
        return d.a, d.b, d.c
    except Exception:  # no Qiskit (--device numpy) or an API change
        return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["aer", "numpy"], default="aer")
    ap.add_argument("--amp", type=float, default=0.4, help="control amplitude")
    ap.add_argument("--seed", type=int, default=2505)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    outdir = os.path.join(HERE, "figures")
    os.makedirs(outdir, exist_ok=True)

    truth = pauli_rates(TRUE_DEVICE, args.amp)
    model = pauli_rates(MODEL_DEVICE, args.amp)
    M = core.confusion_matrix(**READOUT)

    if args.device == "aer":
        data, example = run_device_aer(truth, args.seed)
    else:
        data, example = run_device_numpy(truth, rng)

    zero = {k: 0.0 for k in core.PAULI_TERMS}
    corr_z = core.fit_correction(data[:, :, [0]], model, DUR_US, TRAIN, CONTROLS,
                                 ["Z"], M, rng)
    corr_t = core.fit_correction(data, model, DUR_US, TRAIN, CONTROLS, BASES, M, rng)
    fit_z, fit_t = core.add(model, corr_z), core.add(model, corr_t)

    def zloss(coeffs):
        P = core.probabilities(coeffs, DUR_US, CONTROLS, ["Z"], M)
        return core.l1_loss(P, data[:, :, [0]], VALID)

    P_true_z = core.probabilities(truth, DUR_US, CONTROLS, ["Z"], M)
    floor = np.mean([core.l1_loss(core.sample(P_true_z, SHOTS, rng), P_true_z, VALID)
                     for _ in range(200)])

    t_grid = np.linspace(0.02, 0.70, 681)
    designs = {name: core.best_cnot_time(c, t_grid) for name, c in
               [("true device", truth), ("uncorrected model", model),
                ("fit, Z only", fit_z), ("fit, with X/Y", fit_t)]}

    # -------------------------------------------------------------- report
    lines = []
    log = lambda s="": (print(s), lines.append(s))
    log(f"Gate-level twin experiment, device = {args.device}, control amplitude {args.amp}")
    log(f"{len(CONTROLS) * len(DUR_US) * len(BASES)} circuits x {SHOTS} shots; "
        f"readout P(1|0) = {READOUT['e01']}, P(0|1) = {READOUT['e10']}\n")
    log("Pauli rates (MHz)")
    log(f"{'term':>5} {'true':>8} {'model':>8} {'fit Z-only':>11} {'fit +X/Y':>9}")
    for k in core.PAULI_TERMS:
        log(f"{k:>5} {truth[k]:>8.3f} {model[k]:>8.3f} {fit_z[k]:>11.3f} {fit_t[k]:>9.3f}")
    log("\nValidation loss on Z-basis data (paper's L1, last 10 durations x 2 states)")
    log(f"  uncorrected {zloss(model):.3f} | fit Z-only {zloss(fit_z):.3f} | "
        f"fit +X/Y {zloss(fit_t):.3f} | shot-noise floor {floor:.3f}")
    log("\nGate design: pulse length that each model says gives a CNOT-equivalent gate")
    for name, (t, dist, _) in designs.items():
        true_dist = core.cnot_distance(core.unitary(truth, t))
        w = weyl_coordinates(truth, t)
        wtxt = "" if w is None else f", Weyl (a,b,c) on device = ({w[0]:.3f}, {w[1]:.3f}, {w[2]:.3f})"
        log(f"  {name:>17}: {t * 1000:6.1f} ns; distance from CNOT on the true device "
            f"{true_dist:.3f}{wtxt}")
    log("  (distance = |G1| + |G2 - 1| from the Makhlin invariants; 0 = exactly CNOT-equivalent)")
    tag = f"{args.device}_amp{args.amp}"
    with open(os.path.join(HERE, f"results_{tag}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # -------------------------------------------------------------- figures
    t_fine = np.linspace(DUR_US[0], DUR_US[-1], 200)
    curves = [("Uncorrected model", model, C_UNC, "-"),
              ("Fit, Z data only", fit_z, C_ZONLY, "--"),
              ("Fit, with X/Y data", fit_t, C_TOMO, "-")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True)
    for i, c in enumerate(CONTROLS):
        for k, b in enumerate(BASES):
            ax = axes[i, k]
            for lab, coeffs, col, ls in curves:
                P = core.probabilities(coeffs, t_fine, [c], [b], M)
                ax.plot(t_fine * 1000, core.target_bloch(P[0, :, 0]), ls, color=col, lw=1.8, label=lab)
            y = core.target_bloch(data[i, :, k])
            ax.plot(DUR_US[TRAIN] * 1000, y[TRAIN], "o", ms=4.5, color=INK, label="Device, training")
            ax.plot(DUR_US[VALID] * 1000, y[VALID], "o", ms=4.5, mfc="white", mec=INK,
                    label="Device, held out")
            ax.axhline(0, color=GRID, lw=0.8, zorder=0)
            ax.set_ylim(-1.05, 1.05)
            if i == 0:
                ax.set_title(f"Target ⟨{b}⟩" + ("  (what the paper measured)" if b == "Z" else ""),
                             fontsize=10, color=INK)
            if k == 0:
                ax.set_ylabel(f"Control in |{c}⟩")
            if i == 1:
                ax.set_xlabel("Pulse duration (ns)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, frameon=False, fontsize=8.5, loc="lower center")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(outdir, f"fig_Q1_tomography_{tag}.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    xs, w = np.arange(len(core.PAULI_TERMS)), 0.2
    for off, (lab, coeffs, col) in zip([-1.5, -0.5, 0.5, 1.5], [
            ("True device", truth, C_TRUE), ("Uncorrected model", model, C_UNC),
            ("Fit, Z data only", fit_z, C_ZONLY), ("Fit, with X/Y data", fit_t, C_TOMO)]):
        ax.bar(xs + off * w, [coeffs[k] for k in core.PAULI_TERMS], w * 0.9, color=col, label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(xs, core.PAULI_TERMS)
    ax.set_ylabel("Rate (MHz)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"fig_Q2_pauli_rates_{tag}.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    show = t_grid <= 0.35  # the first CNOT window
    styles = {"true device": dict(color=C_TRUE, lw=6, alpha=0.35, ls="-"),
              "uncorrected model": dict(color=C_UNC, lw=1.8, ls="-"),
              "fit, Z only": dict(color=C_ZONLY, lw=1.8, ls="--"),
              "fit, with X/Y": dict(color=C_TOMO, lw=1.8, ls="-")}
    for name, (t, dist, dcurve) in designs.items():
        st = styles[name]
        ax.plot(t_grid[show] * 1000, dcurve[show], label=f"{name}: CNOT at {t * 1000:.0f} ns", **st)
        ax.plot([t * 1000], [dist], "o", color=st["color"], ms=6)
    ax.set_xlabel("Pulse duration (ns)")
    ax.set_ylabel("Distance from CNOT class")
    ax.set_title("Where each model says the CNOT is (0 = CNOT-equivalent)", fontsize=10, color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"fig_Q3_cnot_design_{tag}.png"))
    plt.close(fig)

    if example is not None:  # a circuit diagram for the README
        try:
            example.draw("mpl", filename=os.path.join(outdir, "example_circuit.png"))
        except Exception:
            print(example.draw("text"))


if __name__ == "__main__":
    main()
