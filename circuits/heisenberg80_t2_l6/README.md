# Compressed 80-qubit Heisenberg block: 300-iteration result

The learned **t = 2, six-layer** circuit reaches **99.9311691% mean state
fidelity on 20 fresh test inputs**, after 300 BFGS iterations from uniform
Trotter angles. It has 474 two-qubit exchange gates and 240 mirror-tied angles.
Training stopped at the requested iteration limit, before gradient convergence.

## Circuit definition and exports

The target is open-chain spin-1/2 Heisenberg evolution, with J = hbar = 1:

```text
H = sum(j=0,...,78) S_j . S_(j+1),     S = (X,Y,Z)/2.
G(phi) = exp(-i phi SWAP),             phi in radians.
SWAP = (I + XX + YY + ZZ)/2.
```

Qubits and edge indices start at zero. Each of the six layers applies odd
edges (1,2), (3,4), ..., (77,78), followed by even edges (0,1), (2,3), ...,
(78,79). There are 12 matchings. Angles on spatially reflected edges are tied
within each matching; matchings have independent parameters. Apply gates in
the listed order. The initial Trotter angle was phi = 1/6 for every gate.

- [circuit.json](circuit.json): complete ordered circuit and all parameters.
- [gates.csv](gates.csv): the same 474 gates in tabular form.
- [block.qasm](block.qasm): one block in OpenQASM 2, without input preparation.
- [circuit.py](circuit.py): standard-library loader, exact gate matrix, and exporter.
- [summary.json](summary.json): compact results and numerical settings.
- [comparison_to_60q.json](comparison_to_60q.json): comparison to the fine-tuned
  60-qubit fit with 40 training inputs.
- [evidence/](evidence/): original fit, dataset, progress, cap checks, and report.
- [SHA256SUMS.json](SHA256SUMS.json): checksums for the package files.

From the repository root, export without installing packages:

```bash
python circuits/heisenberg80_t2_l6/circuit.py --output /tmp/block80.qasm

# Optional singlet-product input preparation from |0...0>.
python circuits/heisenberg80_t2_l6/circuit.py --prepare-singlets \
  --output /tmp/singlet80_t2.qasm
```

Python users can import `load`, `iter_gates`, and `gate_matrix` from `circuit.py`.
The exact matrix uses basis |00>, |01>, |10>, |11>. The optional preparation
creates (|01> - |10>)/sqrt(2) on each pair (0,1), (2,3), ..., (78,79).
Preparation gates are separate from the 474-gate learned block.

The QASM `exchange(phi)` decomposition implements
`exp[-i phi (XX+YY+ZZ)/2]`. To recover the exact JSON convention, multiply by
`exp[-i repetitions * sum(phi)/2]`; QASM 2 cannot encode a global phase.
The correction angle appears in its header. This phase has no effect on state
fidelity or expectation values. Repeated exports are supported, but repeated
80-qubit blocks have not been validated by the experiments in this package.

## Training and numerical validation

The coherent objective was `1 - |mean(<reference_i | circuit_i>)|^2`, using
40 training inputs, 10 validation inputs for monitoring, and 20 fresh test
inputs reserved before training. The three splits have distinct spatial
reflection orbits. Validation was not used for optimization or stopping.

Inputs are structured total-spin-zero S/T tilings: S is a two-qubit singlet;
T is a four-qubit singlet formed by coupling two triplets to total spin zero.
The training set includes the product of 40 adjacent singlets. Other inputs
were sampled uniformly over S/T tilings, rejecting repeated reflection
orbits; seed 20261201. These are not Haar-random full-Hilbert-space inputs.

| Input set | Initial mean state fidelity | Final mean state fidelity | Final coherent score | Final worst state fidelity |
|---|---:|---:|---:|---:|
| Training, 40 | 78.2065350% | 99.9352649% | 99.9349748% | 99.9137671% |
| Validation, 10 | 78.3633657% | 99.9286193% | 99.9277685% | 99.9089499% |
| Fresh test, 20 | 78.4043993% | 99.9311691% | 99.9302217% | 99.9127871% |

Final gradient norms: L2 = 0.002235066795; infinity = 0.0003979723344.
The requested stopping point was exactly 300 accepted iterations, rather than
the gradient tolerance of 1e-7. The active optimizer was interrupted after
saving checkpoint 300; final evaluations used identical angles and took zero
additional optimization steps. The optimization trajectory was unchanged up
to that point. Its in-memory inverse Hessian was not recovered after stopping.

Training used reduced SU(2) MPS with physical bond cap 256. Raising the circuit
cap to 512 changed individual training/validation fidelities by at most
2.50911e-14 and coherent scores by zero at the reported precision. Fresh-test
evaluation used cap 512. Physical caps include all states of retained spin
multiplets. Recorded references use independent fourth-order Suzuki evolution,
timestep 0.05, and cap 512. These references are finite numerical results;
this package does not claim an exact reference or a separate 80-qubit timestep
convergence study. The coherent score is a sampled average-overlap diagnostic,
not full process fidelity.

![Training history from Trotter initialization](training_comparison.png)

## Comparison with the fine-tuned 60-qubit fit

Both fits use 40 training, 10 validation, and 20 fresh test inputs:

| Metric | 60-qubit fine-tuned fit | 80-qubit, 300 iterations |
|---|---:|---:|
| Mean training fidelity | 99.9539033% | 99.9352649% |
| Mean validation fidelity | 99.9488880% | 99.9286193% |
| Validation coherent score | 99.9486485% | 99.9277685% |
| Mean fresh-test fidelity | 99.9505918% | 99.9311691% |

The 80-qubit fresh-test fidelity is 0.0194227 percentage points lower.
Optimization histories differ: the [60-qubit fit](../heisenberg60_t2_l6/README.md)
used 200 refinement iterations after its original optimization, while the
80-qubit fit used 300 total iterations from Trotter initialization. The input
states also differ with system size. This comparison does not isolate the
effect of increasing the qubit count.

The package contains circuit artifacts and recorded evidence, without the MPS
training engine or state checkpoints. Exporting QASM does not rerun the reported
fidelity calculations. Original evidence retains local provenance paths.
The unchanged [original fit](evidence/training_results.json) has SHA-256
`d54eb5b56072f9c0a8efc2393ca64a645fd965ec40cbafb856a2f00b9fcdcd14`.
