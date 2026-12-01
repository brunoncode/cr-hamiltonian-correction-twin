"""
seed_sweep.py -- is the learned correction stable from run to run?

Repeats the gate-level twin with fresh shot noise (one seed per run) and
records the CNOT pulse length each fitted model designs. The Z-only fit lands
on a different answer each time; the fit that adds X/Y data does not.

Run
    python seed_sweep.py                 # device = Qiskit Aer, 8 seeds
    python seed_sweep.py --device numpy  # without Qiskit
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import qiskit_gate_twin as g
import gate_twin_core as core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["aer", "numpy"], default="aer")
    ap.add_argument("--amp", type=float, default=0.4)
    ap.add_argument("--seeds", type=int, default=8)
    args = ap.parse_args()

    truth = g.pauli_rates(g.TRUE_DEVICE, args.amp)
    model = g.pauli_rates(g.MODEL_DEVICE, args.amp)
    M = core.confusion_matrix(**g.READOUT)
    t_grid = np.linspace(0.02, 0.70, 681)
    t_true = core.best_cnot_time(truth, t_grid)[0]

    rows = []
    for seed in range(1, args.seeds + 1):
        rng = np.random.default_rng(seed)
        if args.device == "aer":
            data, _ = g.run_device_aer(truth, seed)
        else:
            data, _ = g.run_device_numpy(truth, rng)
        fz = core.add(model, core.fit_correction(data[:, :, [0]], model, g.DUR_US, g.TRAIN,
                                                 g.CONTROLS, ["Z"], M, rng))
        ft = core.add(model, core.fit_correction(data, model, g.DUR_US, g.TRAIN,
                                                 g.CONTROLS, g.BASES, M, rng))
        tz, tt = core.best_cnot_time(fz, t_grid)[0], core.best_cnot_time(ft, t_grid)[0]
        rows.append((seed, fz["ZX"], tz, ft["ZX"], tt))
        print(f"seed {seed}: Z-only ZX {fz['ZX']:6.3f} MHz, CNOT {tz * 1000:4.0f} ns | "
              f"with X/Y ZX {ft['ZX']:6.3f} MHz, CNOT {tt * 1000:4.0f} ns")

    r = np.array(rows)
    summary = [
        f"Seed sweep, device = {args.device}, control amplitude {args.amp}, {args.seeds} runs",
        f"True device: ZX {truth['ZX']:.3f} MHz, CNOT at {t_true * 1000:.0f} ns",
        f"Z-only fit:  ZX {r[:, 1].min():.3f} to {r[:, 1].max():.3f} MHz, "
        f"CNOT {r[:, 2].min() * 1000:.0f} to {r[:, 2].max() * 1000:.0f} ns",
        f"With X/Y:    ZX {r[:, 3].min():.3f} to {r[:, 3].max():.3f} MHz, "
        f"CNOT {r[:, 4].min() * 1000:.0f} to {r[:, 4].max() * 1000:.0f} ns",
    ]
    print("\n" + "\n".join(summary))
    tag = f"{args.device}_amp{args.amp}"
    with open(os.path.join(g.HERE, f"seed_sweep_{tag}.txt"), "w") as f:
        f.write("\n".join(summary) + "\n")

    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    jitter = np.linspace(-0.12, 0.12, len(r))
    ax.axvline(t_true * 1000, color=g.C_TRUE, lw=1.5, ls="--")
    ax.text(t_true * 1000 + 3, 1.42, f"true device: {t_true * 1000:.0f} ns",
            color=g.C_TRUE, fontsize=8.5)
    ax.plot(r[:, 2] * 1000, 1 + jitter, "o", ms=7, color=g.C_ZONLY)
    ax.plot(r[:, 4] * 1000, 0 + jitter, "o", ms=7, color=g.C_TOMO)
    ax.set_yticks([0, 1], ["Fit with X/Y data", "Fit, Z data only"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlabel("CNOT pulse length the fitted model designs (ns)")
    ax.set_title(f"{args.seeds} runs with fresh shot noise: only the X/Y fit is repeatable",
                 fontsize=10, color=g.INK)
    ax.grid(axis="x", color=g.GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(g.HERE, "figures", f"fig_Q4_seed_sweep_{tag}.png"))


if __name__ == "__main__":
    main()
