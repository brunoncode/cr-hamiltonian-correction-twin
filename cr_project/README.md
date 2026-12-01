# Learning a correction to the cross-resonance Hamiltonian: a simulated replication

A replication and extension of John George Francis and Anil Shaji,
*Data-driven Hamiltonian correction for qubits for design of gates*,
[arXiv:2505.02679](https://arxiv.org/abs/2505.02679).

The paper fits correction matrices to the standard two-transmon cross-resonance (CR)
Hamiltonian using pulse-level data from IBM hardware. That hardware path no longer exists:
`ibm_kyiv` was retired on 2025-04-18, and Qiskit Pulse was removed in Qiskit 2.0. This
project therefore runs a **twin experiment**. A simulated "device" contains effects the
textbook model leaves out. The paper's fitting method is run on its noisy data, and,
because the ground truth is known, the project can check what the correction actually learned.

## What's here

| File | What it does |
|---|---|
| `cr_model.py` | Forward model: two 3-level transmons (Duffing oscillators), exchange coupling, CR drive, Gaussian-square pulses, readout. numpy/scipy only. |
| `twin_experiment.py` | Builds the hidden "true device", generates noisy data on the paper's pulse grid, fits the Eq. (3) corrections, validates, and makes the figures. |
| `qiskit_dynamics_version.py` | The same Hamiltonian in Qiskit Dynamics (lab frame, continuous ODE), with a cross-check against `cr_model.py`. |
| `qiskit_twin/` | **Gate-level twin in Qiskit**: the device is Qiskit circuits run on Qiskit Aer with readout noise; fits corrections from Z data and from X/Y tomography, then designs a CNOT. See its README. |
| `results.txt` | Numbers from the last run. |
| `figures/` | Four figures, each the analogue of a figure in the paper. |

## Run it

```bash
pip install -r requirements.txt
python qiskit_twin/qiskit_gate_twin.py   # gate-level twin on Qiskit Aer, about 1 minute
python twin_experiment.py            # about 20 minutes on a laptop
# optional:
pip install "qiskit-dynamics==0.6.0"
python qiskit_dynamics_version.py
```

## The setup

| | Value |
|---|---|
| Qubit frequencies | 4.95 GHz (control), 4.85 GHz (target), so Δ/2π = 100 MHz |
| Anharmonicity | −330 MHz each |
| Coupling J/2π | 2.5 MHz in the model; 2.875 MHz in the "true" device (15% off) |
| Drive crosstalk | 5% of the control drive also reaches the target (true device only) |
| Readout | P(1\|0) = 1.2%, P(0\|1) = 3.0% per qubit; 4000 shots |
| Pulses | Gaussian-square, 20 durations from 85 to 626 ns (the paper's grid) |
| Training | first 10 durations, initial states \|00⟩ and \|10⟩ |
| Validation | last 10 durations, plus initial states \|01⟩ and \|11⟩ (never trained on) |

These are typical IBM Eagle-class numbers. The paper does not report its device parameters.

## Checks built in

* `cr_model.effective_cr_rates` reproduces the analytic transmon CR result:
  ZX = −(JΩ/2Δ)·α/(Δ+α) and IX = −JΩ/(2(Δ+α)), with Ω/2 the drive amplitude,
  to better than 0.5% at small drive.
* The Qiskit Dynamics version should agree with the numpy model to about 10⁻³ in each probability.

## Figures

* **fig_A_time_traces.png** — data, uncorrected model, and corrected model versus pulse
  duration (cf. the paper's Figs. 1 and 4).
* **fig_B_correction_heatmap.png** — learned drive correction on the qubit subspace, from
  population data alone and with added X/Y tomography (cf. Fig. 2).
* **fig_C_rates_vs_amplitude.png** — how fast the target rotates for each control state,
  and about which axis, versus the hidden truth (cf. Fig. 3).
* **fig_D_loss_vs_floor.png** — validation loss against the shot-noise floor.

## Main findings

Numbers from the reference run are in `results.txt`. The validation loss is the paper's L1
loss, summed over 10 held-out durations × 2 initial states. The shot-noise floor is the loss
a *perfect* model would still get from 4000 shots, about 0.23–0.26.

| Fit | Validation loss |
|---|---|
| Uncorrected model | 11–22 |
| Corrected, paper-style (raw probabilities) | 1.2–4.5 |
| Corrected, readout error in the model | 0.33–0.52 for amplitudes ≥ 0.3 |
| Corrected, readout error + target X/Y tomography | 0.24–0.29 for amplitudes ≥ 0.3 |

1. **The method works for prediction.** The paper-style correction cuts the held-out loss by
   about 10×. It also predicts initial states \|01⟩ and \|11⟩ that were never trained on:
   their loss falls from 27.8 to 3.0, against a floor of 0.5.
2. **Two fitting details matter that the paper doesn't discuss.** Starting from zero and
   fitting every duration at once often lands in a wrong local minimum, because the
   probabilities oscillate. Fitting the shortest pulses first (a curriculum), with a few
   restarts, fixes this.
3. **A good fit doesn't mean a physical correction.** The paper-style fit reproduces the time
   traces well, yet its correction matrix has elements up to 14.5 MHz, where the hidden
   crosstalk is 1.0 MHz. Population data can't see the *axis* of the target's rotation, so
   many matrices fit equally well.
4. **Unmodelled readout error leaks into the "Hamiltonian".** Adding the readout confusion
   matrix to the model brings the loss to within 1.3–2× of the floor.
5. **Adding target X/Y measurements is the follow-up that works best.** With them, the
   loss reaches the shot-noise floor for amplitudes ≥ 0.3. The target-rotation rate for a
   control in \|1⟩ comes out within about 10% of the truth (amplitudes 0.3–0.6). The rotation
   axis comes out within about 20° (amplitudes ≥ 0.4), and the learned matrix concentrates on
   ⟨00\|D\|01⟩ and ⟨10\|D\|11⟩ at about 1 MHz, like the paper's Fig. 2.
6. **What the data still can't fix.**
   * At low amplitude (0.1–0.2), the 85–370 ns training window is shorter than one target
     rotation, so the rates stay uncertain.
   * The 27 kHz static ZZ error is far too slow to show up in 626 ns of data.
   * Matrix elements that flip the control are 100 MHz off resonance, so they barely affect
     the dynamics and stay unconstrained.

## Limitations

* Pure-state Schrödinger evolution: no T1/T2 in the truth or the model.
* The correction acts only on the qubit subspace (12 + 2 real parameters), not on the paper's
  full 9×9 matrices.
* Rotating-wave approximation in `cr_model.py`. The paper keeps the full cos(ωt) drive.
# cr-hamiltonian-correction-twin
