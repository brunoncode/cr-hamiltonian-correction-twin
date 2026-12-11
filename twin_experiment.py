"""
twin_experiment.py -- reproduce the method of arXiv:2505.02679 in simulation.

The original data came from ibm_kyiv through Qiskit Pulse. Both are gone
(ibm_kyiv retired 2025-04-18; Qiskit Pulse removed in Qiskit 2.0), so this
script runs a "twin experiment":

  1. A hidden TRUE device = the paper's Eq. (1) model + things the model
     leaves out: classical drive crosstalk onto the target, a 15% error in the
     coupling J, readout error, and finite-shot noise.
  2. "Device data" = sampled measurements from the true device, on the same
     pulse grid as the paper (Gaussian-square, 20 durations, 85-626 ns).
  3. Fit the corrections of the paper's Eq. (3) -- a drive correction D and a
     static correction M -- on the first 10 durations, then validate on the
     last 10 durations and on two initial states never used in training.
  4. Because we know the truth, check WHAT the correction learned.
  5. Proposed follow-up: add target X/Y-basis measurements (tomography) and
     check whether that pins the correction down.

Run:  python twin_experiment.py      (a few minutes; writes figures/ and results.txt)
"""
import os
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cr_model as cr

rng = np.random.default_rng(2505)
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- settings
MODEL = dict(cr.DEFAULT_DEVICE)                 # what the theorist believes
TRUE = dict(cr.DEFAULT_DEVICE, J=1.15 * MODEL["J"],
            xtalk=0.05, xtalk_phase=0.6)        # what the chip actually is
READOUT = dict(e01=0.012, e10=0.030)            # P(1|0), P(0|1) per qubit
SHOTS = 4000

FLAT = 320 + 128 * np.arange(20)                # samples, as in the paper
T_NS = cr.total_duration_ns(FLAT)               # 85.3 ... 625.8 ns
TRAIN = np.arange(10)                           # first 10 durations
VALID = np.arange(10, 20)
ALL = np.arange(20)
INIT_FIT = [(0, 0), (1, 0)]                     # |00>, |10>   (paper)
INIT_CHECK = [(0, 1), (1, 1)]                   # never used in training

AMP_T = 0.0
AMP_C_LIST = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
AMP_C_SHOW = 0.4                                # the paper's Fig. 4 case
N_STARTS = 4
WINDOWS = (3, 5, 7, 10)      # curriculum: training durations used at each stage

# qubit-subspace indices of |00>,|01>,|10>,|11> inside the 9-dim space
Q = [cr.idx(0, 0), cr.idx(0, 1), cr.idx(1, 0), cr.idx(1, 1)]
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]  # 6 couplings
LABELS = ["00", "01", "10", "11"]
N_D = 2 * len(PAIRS)   # 12 real parameters: off-diagonal drive correction
N_M = 2                # 2 real parameters: static target detuning and ZZ

# chart colors (validated reference palette, light mode)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_DATA, C_UNCORR, C_CORR, C_ALT = "#191919", "#f47230", "#257de0", "#00b894"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


# ---------------------------------------------------------------- data
def measure(P_true, shots=SHOTS):
    """Readout error then shot noise: what the hardware would report."""
    M = cr.confusion_matrix(**READOUT)
    P_read = (P_true @ M.T).reshape(-1, 4)
    counts = rng.multinomial(shots, P_read / P_read.sum(1, keepdims=True))
    return (counts / shots).reshape(P_true.shape)


# ---------------------------------------------------------------- correction
def unpack(x):
    """Parameters (MHz) -> D (off-diagonal, qubit subspace) and M (diagonal), rad/ns."""
    D = np.zeros((9, 9), dtype=complex)
    for k, (i, j) in enumerate(PAIRS):
        z = (x[2 * k] + 1j * x[2 * k + 1]) * 1e-3
        D[Q[i], Q[j]] = z
        D[Q[j], Q[i]] = np.conj(z)
    # static correction M: target frequency shift delta (both control states)
    # plus an extra ZZ shift zeta when the control is in |1>
    delta, zeta = x[N_D] * 1e-3, x[N_D + 1] * 1e-3
    M = np.zeros((9, 9), dtype=complex)
    M[Q[1], Q[1]] = delta
    M[Q[3], Q[3]] = delta + zeta
    return cr.TWO_PI * D, cr.TWO_PI * M


def run_model(x, amp_C, flat, init, readout=False):
    D, M = unpack(x)
    P = cr.simulate(MODEL, amp_C, AMP_T, flat, init, D, M)
    return P @ cr.confusion_matrix(**READOUT).T if readout else P


def run_model_tomo(x, amp_C, flat, init):
    D, M = unpack(x)
    P = cr.simulate_tomo(MODEL, amp_C, AMP_T, flat, init, D, M)
    return P @ cr.confusion_matrix(**READOUT).T


def fit_correction(data, amp_C, readout_in_model, tomo=False):
    """Fit D and M on the training durations.

    The paper minimizes an L1 loss with adjoint gradients and Nesterov
    momentum, starting from zero. Here: least squares with finite-difference
    Jacobians (fine for 9x9 matrices), reporting the paper's L1 loss.

    Two additions were needed to make the fit reliable, both worth reporting:
    * Curriculum: fit the shortest pulses first, then extend the window.
      The probabilities oscillate in time, so fitting all durations at once
      from zero often lands in a wrong local minimum.
    * Restarts: the zero start plus a few random ones; keep the best
      TRAINING fit (validation data are never used to choose).
    """
    def make_resid(cols):
        def resid(x):
            if tomo:
                P = run_model_tomo(x, amp_C, FLAT[cols], INIT_FIT)
            else:
                P = run_model(x, amp_C, FLAT[cols], INIT_FIT, readout_in_model)
            return (P - data[:, cols]).ravel()
        return resid

    best = None
    for s in range(N_STARTS):
        x = np.zeros(N_D + N_M) if s == 0 else rng.normal(0, 1.0, N_D + N_M)
        for n_win in WINDOWS:
            sol = least_squares(make_resid(TRAIN[:n_win]), x)
            x = sol.x
        if best is None or sol.cost < best.cost:
            best = sol
    return best.x


def l1_loss(P_sim, P_dat, cols):
    """Paper's Eq. (4): sum over durations and outcomes of |P - Ps|."""
    return np.abs(P_sim[:, cols] - P_dat[:, cols]).sum()


def shot_noise_floor(P_true, cols, reps=300):
    """Expected L1 loss of a PERFECT model, from finite shots alone (Set 12, 2d)."""
    Pr = (P_true @ cr.confusion_matrix(**READOUT).T)[:, cols]
    tot = 0.0
    for _ in range(reps):
        c = rng.multinomial(SHOTS, (Pr / Pr.sum(-1, keepdims=True)).reshape(-1, 4))
        tot += np.abs(c.reshape(Pr.shape) / SHOTS - Pr).sum()
    return tot / reps


def rates_true(amp_C):
    return cr.conditional_rates(cr.static_hamiltonian(TRUE),
                                cr.drive_operator(TRUE, amp_C)) * 1e3  # MHz


def rates_model(amp_C, x=None):
    D, M = unpack(np.zeros(N_D + N_M) if x is None else x)
    return cr.conditional_rates(cr.static_hamiltonian(MODEL) + M,
                                cr.drive_operator(MODEL, amp_C) + D) * 1e3


def zz(x=None, truth=False):
    if truth:
        return cr.static_zz(cr.static_hamiltonian(TRUE)) * 1e3
    D, M = unpack(np.zeros(N_D + N_M) if x is None else x)
    return cr.static_zz(cr.static_hamiltonian(MODEL) + M) * 1e3


# ================================================================ run
lines = []
def log(s=""):
    print(s)
    lines.append(s)

log("Twin experiment for arXiv:2505.02679 (simulated device)")
log(f"Model:  fC={MODEL['fC']} GHz, fT={MODEL['fT']} GHz, alpha={MODEL['alphaC']*1e3:.0f} MHz, "
    f"J={MODEL['J']*1e3:.2f} MHz")
log(f"Truth:  J={TRUE['J']*1e3:.3f} MHz, drive crosstalk {TRUE['xtalk']:.0%} at "
    f"{TRUE['xtalk_phase']:.2f} rad, readout P(1|0)={READOUT['e01']}, "
    f"P(0|1)={READOUT['e10']}, {SHOTS} shots")
log(f"Pulses: Gaussian-square, {T_NS[0]:.1f} to {T_NS[-1]:.1f} ns, 20 durations; "
    f"train on first 10, validate on last 10\n")

sweep = []
for amp_C in AMP_C_LIST:
    P_true = cr.simulate(TRUE, amp_C, AMP_T, FLAT, INIT_FIT)
    data = measure(P_true)
    x0 = np.zeros(N_D + N_M)
    x_raw = fit_correction(data, amp_C, readout_in_model=False)
    x_ro = fit_correction(data, amp_C, readout_in_model=True)
    data_tomo = measure(cr.simulate_tomo(TRUE, amp_C, AMP_T, FLAT, INIT_FIT))
    x_tomo = fit_correction(data_tomo, amp_C, readout_in_model=True, tomo=True)
    row = dict(
        amp=amp_C, data=data, x=x_raw, x_ro=x_ro, x_tomo=x_tomo,
        P_unc=run_model(x0, amp_C, FLAT, INIT_FIT),
        P_cor=run_model(x_raw, amp_C, FLAT, INIT_FIT),
        L_unc=l1_loss(run_model(x0, amp_C, FLAT, INIT_FIT), data, VALID),
        L_cor=l1_loss(run_model(x_raw, amp_C, FLAT, INIT_FIT), data, VALID),
        L_ro=l1_loss(run_model(x_ro, amp_C, FLAT, INIT_FIT, True), data, VALID),
        L_tomo=l1_loss(run_model(x_tomo, amp_C, FLAT, INIT_FIT, True), data, VALID),
        L_floor=shot_noise_floor(P_true, VALID),
        r_true=rates_true(amp_C), r_unc=rates_model(amp_C),
        r_fit=rates_model(amp_C, x_ro), zz_fit=zz(x_ro),
        r_tomo=rates_model(amp_C, x_tomo), zz_tomo=zz(x_tomo),
    )
    sweep.append(row)
    print(f"  fitted A_C = {amp_C}")

n_pts = len(VALID) * len(INIT_FIT)
log("\nValidation loss: paper's L1, summed over 10 held-out durations x 2 initial states")
log(f"{'A_C':>5} {'uncorrected':>12} {'paper-style':>12} {'readout-aware':>14} "
    f"{'+ tomography':>13} {'shot floor':>11}")
for r in sweep:
    log(f"{r['amp']:>5.1f} {r['L_unc']:>12.3f} {r['L_cor']:>12.3f} {r['L_ro']:>14.3f} "
        f"{r['L_tomo']:>13.3f} {r['L_floor']:>11.3f}")
log(f"(divide by {n_pts} for the average error per probability vector)\n")

log("What the data can pin down: how fast the target rotates for each control state")
log("|r_c| in MHz (control in |0> and |1>), and the static ZZ shift in kHz")
log("(pop = readout-aware population fit, tomo = with X/Y-basis data)")
log(f"{'A_C':>5} {'|r0| unc':>9} {'pop':>7} {'tomo':>7} {'true':>7}   "
    f"{'|r1| unc':>9} {'pop':>7} {'tomo':>7} {'true':>7}")
for r in sweep:
    log(f"{r['amp']:>5.1f} {abs(r['r_unc'][0]):>9.3f} {abs(r['r_fit'][0]):>7.3f} "
        f"{abs(r['r_tomo'][0]):>7.3f} {abs(r['r_true'][0]):>7.3f}   "
        f"{abs(r['r_unc'][1]):>9.3f} {abs(r['r_fit'][1]):>7.3f} "
        f"{abs(r['r_tomo'][1]):>7.3f} {abs(r['r_true'][1]):>7.3f}")
log(f"Static ZZ (kHz): model {zz()*1e3:.0f}, truth {zz(truth=True)*1e3:.0f}; "
    f"pop fits {', '.join(f'{r['zz_fit']*1e3:.0f}' for r in sweep)}; "
    f"tomo fits {', '.join(f'{r['zz_tomo']*1e3:.0f}' for r in sweep)}\n")

log("What the data cannot pin down: the AXIS of the target rotation")
log("rotation-axis angle arg(r_c) in degrees (populations alone are blind to it)")
ang = lambda z: np.degrees(np.angle(z))
for r in sweep:
    log(f"{r['amp']:>5.1f}  r0: pop {ang(r['r_fit'][0]):>7.1f} tomo {ang(r['r_tomo'][0]):>7.1f} "
        f"true {ang(r['r_true'][0]):>7.1f}   r1: pop {ang(r['r_fit'][1]):>7.1f} "
        f"tomo {ang(r['r_tomo'][1]):>7.1f} true {ang(r['r_true'][1]):>7.1f}")

# held-out initial states at the showcase amplitude
show = next(r for r in sweep if r["amp"] == AMP_C_SHOW)
P_true_chk = cr.simulate(TRUE, AMP_C_SHOW, AMP_T, FLAT, INIT_CHECK)
data_chk = measure(P_true_chk)
log(f"\nHeld-out initial states |01>,|11> at A_C={AMP_C_SHOW}, all 20 durations: "
    f"L1 uncorrected {l1_loss(run_model(np.zeros(N_D+N_M), AMP_C_SHOW, FLAT, INIT_CHECK), data_chk, ALL):.3f}, "
    f"corrected {l1_loss(run_model(show['x'], AMP_C_SHOW, FLAT, INIT_CHECK), data_chk, ALL):.3f}, "
    f"floor {shot_noise_floor(P_true_chk, ALL):.3f}")

with open("results.txt", "w") as f:
    f.write("\n".join(lines) + "\n")


# ================================================================ figures
def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# Fig A -- time traces, like the paper's Fig. 1 and Fig. 4
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
for ax, (s, (nC, nT)) in zip(axes, enumerate(INIT_FIT)):
    k = 2 * nC + nT
    ax.axvspan(T_NS[TRAIN[0]] - 10, (T_NS[TRAIN[-1]] + T_NS[VALID[0]]) / 2,
               color="#f2f2f2", zorder=0)
    ax.plot(T_NS, show["P_unc"][s, :, k], "-", color=C_UNCORR, lw=2,
            label="Eq. (1) model, uncorrected")
    ax.plot(T_NS, show["P_cor"][s, :, k], "-", color=C_CORR, lw=2,
            label="Corrected model (Eq. 3)")
    ax.plot(T_NS[TRAIN], show["data"][s, TRAIN, k], "o", ms=6, color=C_DATA,
            label="Simulated device, training")
    ax.plot(T_NS[VALID], show["data"][s, VALID, k], "o", ms=6, mfc="white",
            mec=C_DATA, mew=1.5, label="Simulated device, held out")
    ax.set_title(f"Start in |{nC}{nT}⟩: probability of staying", color=INK, fontsize=10)
    ax.set_xlabel("Pulse duration (ns)")
    style(ax)
axes[0].set_ylabel("Probability")
axes[0].set_ylim(0, 1.02)
axes[0].text(T_NS[2], 0.04, "training window", color=INK2, fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, ncol=4, loc="lower center")
fig.suptitle(f"Control amplitude {AMP_C_SHOW}, target amplitude {AMP_T}",
             color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{OUT}/fig_A_time_traces.png")
plt.close(fig)

# Fig B -- learned drive correction on the qubit subspace, like the paper's Fig. 2
def D_mag(x):
    Dm = np.zeros((4, 4))
    for k, (i, j) in enumerate(PAIRS):
        Dm[i, j] = Dm[j, i] = abs(x[2 * k] + 1j * x[2 * k + 1])
    return Dm

e_true = TRUE["xtalk"] * 0.5 * TRUE["omega_per_amp"] * AMP_C_SHOW * 1e3
mats = [("Populations only (paper-style)", D_mag(show["x"])),
        ("With X/Y tomography", D_mag(show["x_tomo"]))]
vmax = max(m.max() for _, m in mats)
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
for ax, (title, Dm) in zip(axes, mats):
    im = ax.imshow(Dm, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_xticks(range(4), [f"|{l}⟩" for l in LABELS])
    ax.set_yticks(range(4), [f"⟨{l}|" for l in LABELS])
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{Dm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if Dm[i, j] > 0.6 * vmax else INK)
    ax.set_title(title, color=INK, fontsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
cb = fig.colorbar(im, ax=axes, shrink=0.85)
cb.set_label("|⟨i|D|j⟩| (MHz)")
fig.suptitle(f"Learned drive correction D at A_C = {AMP_C_SHOW}  "
             f"(hidden crosstalk alone puts {e_true:.2f} MHz on ⟨00|D|01⟩ and ⟨10|D|11⟩)",
             color=INK2, fontsize=9)
fig.savefig(f"{OUT}/fig_B_correction_heatmap.png", bbox_inches="tight")
plt.close(fig)

# Fig C -- conditional rotation rates vs amplitude, like the paper's Fig. 3
amps = [r["amp"] for r in sweep]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, c in zip(axes[:2], [0, 1]):
    ax.plot(amps, [abs(r["r_unc"][c]) for r in sweep], "-", color=C_UNCORR, lw=2,
            label="Uncorrected model")
    ax.plot(amps, [abs(r["r_true"][c]) for r in sweep], "-", color=INK2, lw=1.5,
            label="Hidden truth")
    ax.plot(amps, [abs(r["r_fit"][c]) for r in sweep], "o", ms=7, mfc="white",
            mec=C_CORR, mew=1.8, label="Fit: populations only")
    ax.plot(amps, [abs(r["r_tomo"][c]) for r in sweep], "o", ms=7, color=C_CORR,
            label="Fit: with X/Y tomography")
    ax.set_title(f"Control in |{c}⟩: target rotation rate", color=INK, fontsize=10)
    ax.set_xlabel("Control amplitude")
    ax.set_ylabel("|r" + str(c) + "| (MHz)")
    style(ax)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, ncol=4, loc="lower center")
ax = axes[2]
ax.plot(amps, [np.degrees(np.angle(r["r_true"][0])) for r in sweep], "-", color=INK2,
        lw=1.5, label="Hidden truth")
ax.plot(amps, [np.degrees(np.angle(r["r_fit"][0])) for r in sweep], "o", ms=7,
        mfc="white", mec=C_CORR, mew=1.8, label="Populations only")
ax.plot(amps, [np.degrees(np.angle(r["r_tomo"][0])) for r in sweep], "o", ms=7,
        color=C_CORR, label="With X/Y tomography")
ax.set_ylim(-180, 180)
ax.set_yticks([-180, -90, 0, 90, 180])
ax.set_title("Control in |0⟩: rotation axis angle", color=INK, fontsize=10)
ax.set_xlabel("Control amplitude")
ax.set_ylabel("arg(r0) (degrees)")
style(ax)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(f"{OUT}/fig_C_rates_vs_amplitude.png")
plt.close(fig)

# Fig D -- loss comparison with the shot-noise floor
fig, ax = plt.subplots(figsize=(8.5, 3.6))
w = 0.2
xs = np.arange(len(sweep))
for off, key, col, lab in [(-1.5, "L_unc", C_UNCORR, "Uncorrected"),
                           (-0.5, "L_cor", C_CORR, "Corrected, paper-style"),
                           (0.5, "L_ro", C_ALT, "Corrected, readout-aware"),
                           (1.5, "L_tomo", "#f2a600", "Corrected, + tomography")]:
    ax.bar(xs + off * w, [r[key] for r in sweep], w * 0.88, color=col, label=lab)
ax.hlines([r["L_floor"] for r in sweep], xs - 2 * w, xs + 2 * w, color=INK,
          lw=1.5, linestyles="--", label="Shot-noise floor")
ax.set_xticks(xs, [f"{a:.1f}" for a in amps])
ax.set_xlabel("Control amplitude")
ax.set_ylabel("Validation loss (L1 sum, log)")
ax.set_yscale("log")
style(ax)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
          bbox_to_anchor=(0.5, 1.22))
fig.tight_layout()
fig.savefig(f"{OUT}/fig_D_loss_vs_floor.png")
plt.close(fig)

print(f"\nFigures written to {OUT}/, numbers to results.txt")
