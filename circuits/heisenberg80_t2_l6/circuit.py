"""Load the learned block or export OpenQASM 2; Python standard library only."""
import argparse
import cmath
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load():
    """Return the exact ordered gate list, with angles in radians."""
    return json.loads((ROOT / 'circuit.json').read_text())


def gate_matrix(phi):
    """exp(-i phi SWAP), basis |00>, |01>, |10>, |11>."""
    c, s, e = cmath.cos(phi), -1j * cmath.sin(phi), cmath.exp(-1j * phi)
    return [[e, 0, 0, 0], [0, c, s, 0], [0, s, c, 0], [0, 0, 0, e]]


def iter_gates(repetitions=1):
    """Yield gates in application order, repeating the same learned block."""
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError('repetitions must be a positive integer')
    gates = load()['gates']
    for _ in range(repetitions):
        yield from gates


def qasm(repetitions=1, prepare_singlets=False):
    """Export up to global phase; no measurement or classical bits.

    Each exchange gate implements exp[-i phi (XX+YY+ZZ)/2]. Multiply
    the exported state's amplitude by exp[-i repetitions*sum(phi)/2]
    to recover the exact exp(-i phi SWAP) convention of circuit.json.
    """
    data = load()
    gates = list(iter_gates(repetitions))
    phase = -math.fsum(g['angle_rad'] for g in gates) / 2
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";',
             '// Exact JSON circuit = exp(i * phase) times this QASM circuit.',
             f'// phase (radians): {phase:.17g}',
             'gate exchange(phi) a,b {',
             '  h a; h b; cx a,b; rz(phi) b; cx a,b; h a; h b;',
             '  rx(pi/2) a; rx(pi/2) b; cx a,b; rz(phi) b; cx a,b;',
             '  rx(-pi/2) a; rx(-pi/2) b;',
             '  cx a,b; rz(phi) b; cx a,b;', '}',
             f'qreg q[{data["n_qubits"]}];']
    if prepare_singlets:
        for a in range(0, data['n_qubits'], 2):
            lines.extend([f'x q[{a+1}];', f'h q[{a}];',
                          f'cx q[{a}],q[{a+1}];', f'z q[{a}];'])
    for g in gates:
        a, b = g['qubits']
        lines.append(f'exchange({g["angle_rad"]:.17g}) q[{a}],q[{b}];')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repetitions', type=int, default=1)
    parser.add_argument('--prepare-singlets', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(qasm(args.repetitions, args.prepare_singlets))
    print(f'Wrote {args.output}: t={2*args.repetitions}, '
          f'{load()["gate_count"]*args.repetitions} exchange gates (plus optional preparation)')
