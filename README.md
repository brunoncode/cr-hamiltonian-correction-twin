[README.md](https://github.com/user-attachments/files/35708269/README.md)
# Gate-level twin experiment in Qiskit

This folder reproduces the key idea of Francis & Shaji
([arXiv:2505.02679](https://arxiv.org/abs/2505.02679)) with Qiskit: learn a correction to a
cross-resonance (CR) model from measured data, then ask whether the correction is physically
right and whether it designs the right gate.

## Why gate level

The paper drove `ibm_kyiv` with Qiskit Pulse. Both are gone: Qiskit Pulse was removed in
Qiskit 2.0, and `ibm_kyiv` was retired on 2025-04-18. Current Qiskit can't send a raw CR pulse to
hardware, but it can simulate one exactly.

A CR pulse of length t acts on the two qubits as

```
U(t) = exp(-2πi t H_eff),   H_eff = IX·(I⊗X) + IY·(I⊗Y) + ZX·(Z⊗X) + ZY·(Z⊗Y) + ZZ·(Z⊗Z)
```

The Pauli rates (MHz) come from the 3-level transmon model in `../cr_model.py`. Two parameter sets
are used:

| | IX | IY | ZX | ZY | ZZ |
|---|---|---|---|---|---|
| Textbook model | 0.217 | 0 | −0.717 | 0 | 0.021 |
| Hidden "true device" (5% crosstalk, J +15%) | 1.075 | 0.564 | −0.824 | 0 | 0.028 |

Control amplitude 0.4. Crosstalk shows up as large, unconditional IX and IY terms.

## What the script does

1. **Device.** Builds 120 Qiskit circuits:
   - 2 initial states (|00⟩ and |10⟩) × 20 pulse lengths (the paper's 85–626 ns grid) × 3 target
     measurement bases (Z, X, Y);
   - each circuit is a `QuantumCircuit` holding the CR pulse as a two-qubit `unitary`.

   `AerSimulator` runs them with a readout-error `NoiseModel` and 4000 shots.
2. **Fit.** Fits Pauli corrections to the textbook model on the first 10 pulse lengths,
   starting from zero as the paper does. It fits twice:
   - **Z data only:** what the paper measured;
   - **Z + X + Y data:** cross-resonance Hamiltonian tomography, the proposed follow-up.
3. **Validate.** Computes the paper's L1 loss on the 10 held-out lengths and compares it with
   the shot-noise floor.
4. **Design a gate.** Uses the Makhlin invariants (and Qiskit's `TwoQubitWeylDecomposition`) to
   find the pulse length at which each model predicts a CNOT-equivalent gate. Then checks that
   length on the true device.

## Run

```bash
pip install -r ../requirements.txt
python qiskit_gate_twin.py                  # device simulated by Qiskit Aer
python qiskit_gate_twin.py --amp 0.6        # another control amplitude
python seed_sweep.py                        # repeat with 8 shot-noise seeds
python qiskit_gate_twin.py --device numpy   # same experiment without Qiskit
```

Outputs go to `results_<device>_amp<A>.txt`, `seed_sweep_<device>_amp<A>.txt` and `figures/`.

## Results (Qiskit Aer, control amplitude 0.4)

From `results_aer_amp0.4.txt`:

| Term (MHz) | True device | Textbook model | Fit, Z data only | Fit, with X/Y data |
|---|---|---|---|---|
| IX | 1.075 | 0.217 | −0.748 | 1.078 |
| IY | 0.564 | 0 | 0.216 | 0.552 |
| ZX | −0.824 | −0.717 | 1.229 | −0.825 |
| ZY | 0 | 0 | 0.173 | 0.011 |
| ZZ | 0.028 | 0.021 | −0.051 | 0.026 |

Validation loss on the held-out Z data (paper's L1; shot-noise floor 0.224):

| Uncorrected | Fit, Z only | Fit, with X/Y |
|---|---|---|
| 9.955 | 0.262 | 0.211 |

Designing a CNOT from each model, then running that pulse on the true device. Weyl coordinates
come from Qiskit's `TwoQubitWeylDecomposition`; a CNOT is (π/4, 0, 0) = (0.785, 0, 0).

| Model used for the design | CNOT pulse length | Weyl *a* on the device | Share of a CNOT's entangling |
|---|---|---|---|
| True device (reference) | 161 ns | 0.783 | 100% |
| Uncorrected model | 174 ns | 0.735 | 94% |
| Fit, Z data only | 102 ns | 0.516 | 66% |
| Fit, with X/Y data | 161 ns | 0.783 | 100% |

The last column is *a* ÷ (π/4). The other two Weyl coordinates are 0 in every case, so the gate
is a pure ZX-type rotation that is either short of a CNOT or on target.

## What it shows

1. **Z data alone isn't enough.** The Z-only correction fits the held-out data almost to the
   shot-noise floor (0.262 against 0.224), yet its rates are wrong. ZX even has the wrong sign:
   +1.23 MHz where the truth is −0.82. Populations can't see the axis the target rotates about,
   so many corrections fit equally well.
2. **The answer changes every run.** Repeated with fresh shot noise (`seed_sweep.py`, 8 runs on
   Qiskit Aer), the Z-only fit gives ZX from −1.29 to +0.05 MHz. Its CNOT designs fall into two
   wrong groups: 96–99 ns in six runs and 180–182 ns in two. The fit with X/Y data gives ZX between
   −0.832 and −0.820 MHz and a CNOT at 160–162 ns every time (`seed_sweep_aer_amp0.4.txt`).
3. **A wrong correction designs a worse gate than no correction.** The Z-only pulse delivers 66%
   of a CNOT on the device; the uncorrected model's delivers 94%.
4. **Adding X/Y measurements fixes it.** Every rate is recovered to within about 0.01 MHz, and the
   designed CNOT matches the true device exactly.

The Aer run agrees with the NumPy device (`--device numpy`) to within shot noise for the X/Y fit.
The Z-only fit differs between the two, as point 2 predicts.

![Target Bloch components vs pulse length](figures/fig_Q1_tomography_aer_amp0.4.png)
![Learned Pauli rates](figures/fig_Q2_pauli_rates_aer_amp0.4.png)
![CNOT design](figures/fig_Q3_cnot_design_aer_amp0.4.png)
![Seed sweep](figures/fig_Q4_seed_sweep_aer_amp0.4.png)

## Limits

* The CR pulse is replaced by its effective Hamiltonian. Pulse shape, leakage to the third
  level and decoherence are not modeled here. `../twin_experiment.py` does the pulse-level version.
* The "device" is a simulation with known errors, which is what makes it possible to check what
  the fit learned.
