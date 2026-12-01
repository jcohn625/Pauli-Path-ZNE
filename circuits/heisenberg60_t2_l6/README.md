# Compressed 60-qubit Heisenberg evolution block

This is the latest learned **t = 2, six-layer** block, refined on 40 training
states for 200 additional BFGS iterations. Repeating this same block four times
reaches t = 8 with **99.8419903% global state fidelity** from the product of
nearest-neighbor singlets, against an independently evolved numerical reference.

## Circuit definition

The target is the open-chain, isotropic spin-1/2 Heisenberg Hamiltonian

```text
H = sum(j=0,...,58) S_j . S_(j+1),    S = (X,Y,Z)/2,    J = hbar = 1.
```

Qubits and edge indices start at zero. A layer means **odd matching followed
by even matching**: edges (1,2), (3,4), ..., (57,58), then (0,1), (2,3), ...,
(58,59). There are six such layers, 12 matchings, and 354 two-qubit gates.
Angles are tied between spatially reflected edges within each matching,
giving 180 independent parameters. Apply the JSON/CSV gates in listed order.

Each gate is `G(phi) = exp(-i phi SWAP)`, with phi in radians and matrix

```text
                [ exp(-i phi)     0             0            0      ]
G(phi) =        [     0        cos(phi)     -i sin(phi)       0      ]
                [     0       -i sin(phi)    cos(phi)         0      ]
                [     0           0             0       exp(-i phi)]
```

The basis above is |00>, |01>, |10>, |11>. Since
`SWAP = (I + XX + YY + ZZ)/2`, this differs from a Heisenberg exchange rotation
only by a global phase. The uniform Trotter initialization used phi = 1/6;
the exported angles are the learned, spatially varying values.

## Files and use

- [circuit.json](circuit.json): complete ordered circuit, all 180 parameters,
  per-gate parameter IDs, qubits, layers, and angles.
- [gates.csv](gates.csv): the same 354 gates as a flat table.
- [block.qasm](block.qasm): one block in OpenQASM 2, without state preparation.
- [circuit.py](circuit.py): standard-library loader, gate matrix, and QASM exporter.
- [summary.json](summary.json): compact training and repeated-block results.
- [evidence/](evidence/): original fit, datasets, progress, and convergence data.
- [SHA256SUMS.json](SHA256SUMS.json): checksums for the published package files.

No packages are needed to load or export the circuit:

```bash
# From the repository root: one learned t=2 block, any input state.
python circuits/heisenberg60_t2_l6/circuit.py --output /tmp/block.qasm

# Four blocks, t=8, including preparation of 30 singlets from |0...0>.
python circuits/heisenberg60_t2_l6/circuit.py --repetitions 4 \
  --prepare-singlets --output /tmp/singlet_t8.qasm
```

For Python use, import `load`, `iter_gates`, or `gate_matrix` from `circuit.py`.
`iter_gates(4)` yields the 1,416 exchange gates for t=8. State preparation is
separate from those counts. The singlet input is
`tensor_product(j=0,...,29) (|01> - |10>)/sqrt(2)` on qubits (2j,2j+1).

**QASM phase convention:** the custom `exchange(phi)` gate implements
`exp[-i phi (XX+YY+ZZ)/2]` using standard H, RX, CX, and RZ gates.
OpenQASM 2 does not encode a global phase. To recover the exact JSON convention,
multiply the exported circuit by `exp[-i repetitions * sum(phi)/2]`.
The correction angle is also printed in each QASM header. State fidelities
and expectation values are unaffected by this phase.

## Training summary

The fit started from the previously optimized six-layer circuit, originally
initialized from uniform Trotter parameters. It retained the original 10
training inputs and added 30 random S/T tilings. The original 10 validation
inputs were preserved; 20 fresh test inputs were reserved before refinement.
All 70 inputs occupy distinct spatial-reflection orbits. `S` is a two-qubit
singlet; `T` is a four-qubit singlet made by coupling two triplets to total spin
zero. These are structured total-spin-zero inputs, not Haar-random states on
the full 60-qubit Hilbert space. The precise split is in
[evidence/dataset.json](evidence/dataset.json).

The objective was `1 - |mean(<reference_i | circuit_i>)|^2`. This coherent
score accounts for relative phases across sampled inputs. It is not a full
process fidelity, nor is it the mean individual-state fidelity.

| Input set | Mean state fidelity | Coherent score | Worst state fidelity |
|---|---:|---:|---:|
| Training, 40 states | 99.9539033% | 99.9537209% | 99.9345545% |
| Validation, 10 states | 99.9488880% | 99.9486485% | 99.9387425% |
| Fresh test, 20 states | 99.9505918% | 99.9499825% | 99.9338350% |

Refinement stopped at the requested 200-iteration limit, **not at gradient
convergence**. Final gradient norms: L2 = 5.99111047e-4 and infinity norm =
1.27454262e-4. The training cap was 256, checked against 512; training and
validation individual fidelities changed by at most 2.69e-14. Their references
used fourth-order Suzuki evolution with timestep 0.05 and cap 512. Relative
to the starting fit, coherent scores improved substantially while mean
individual-state fidelities decreased slightly; original comparisons are
preserved in the evidence.

## Repeated-block singlet checks

These are normalized squared overlaps between repeated learned evolution and
independent Heisenberg evolution of the same singlet input:

| Block applications | Total time | Layers | Exchange gates | Global state fidelity |
|---:|---:|---:|---:|---:|
| 1 | 2 | 6 | 354 | 99.9707696% |
| 2 | 4 | 12 | 708 | 99.9459396% |
| 3 | 6 | 18 | 1,062 | 99.8978937% |
| 4 | 8 | 24 | 1,416 | 99.8419903% |

![Repeated-block singlet fidelity](fidelity_through_t8.png)

Main reference: SU(2)-symmetric MPS, fourth-order Suzuki triple jump, timestep
0.025, physical bond cap 2048. With
`a = 1/(2 - 2^(1/3))`, the step is
`S4(dt) = S2(a dt) S2((1-2a) dt) S2(a dt)`; `S2` is the symmetric
even-half / odd-full / even-half step. The reference is finite, not an exact
statevector calculation. Bond caps count the expanded physical Schmidt
dimension, including full spin multiplets.

At t=8, varying circuit and reference caps independently from 1024 to 2048
changes fidelity by 3.05705e-8 and 5.62679e-8, respectively. Changing the
reference timestep from 0.05 to 0.025 at cap 2048 changes fidelity by
1.83598e-7. All are absolute fidelity changes, below the chosen 1e-6 threshold;
cap 4096 was therefore not run. Both trajectories reach the 2048 cap, so this
is convergence of the reported fidelity, not a claim of an untruncated state
or a rigorous error bound. Full cap combinations are in the evidence CSVs.

This package contains circuit artifacts and recorded numerical evidence. It
does not include the MPS training engine or large state checkpoints, and its
export command does not rerun the reported 60-qubit fidelity calculations.
Original evidence retains its recorded local provenance paths. The original
fit's SHA-256 is
`0b4e20d4a88e6322db2ec5fb5d8792682e55951e9ec30c3d4a073d95a7b15b9d`;
the unchanged file is [evidence/training_results.json](evidence/training_results.json).
