"""Circuit-level noise models, each set by the physical error rate p.

`apply_noise` adds the channels of a model to a noiseless circuit, inside REPEAT blocks too.
Qubits below `num_data` are data qubits; the models treat the data reset and the data readout
apart.

- depolarizing: every gate, idle (I), reset and ancilla measurement fails with probability p.
  The data measurement is noiseless.

Moments. TICKs separate the moments of a circuit. A moment holds operations of one kind: gates
(H, CX, CZ), measurements (M, MX) or resets (R, RX), each on its own qubits. I marks qubits that
idle: it may join a moment of any kind, and si1000 gives it the idle noise of that moment. The
memory builder forms moments greedily: a layer of the schedule joins the current moment when its
qubits are disjoint from the moment's qubits and the kinds agree. Moments never span the data
reset, `prepare`, a round, `readout` or the data measurement.
"""

from collections.abc import Callable

import numpy as np
import stim

NOISE_MODELS = ("depolarizing")

_ANNOTATIONS = ("TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS")
_FLIP = {"R": "X_ERROR", "M": "X_ERROR", "RX": "Z_ERROR", "MX": "Z_ERROR"}

# A rule appends one noiseless instruction and its noise to a circuit.
Rule = Callable[[stim.Circuit, stim.CircuitInstruction], None]


def apply_noise(
    circuit: stim.Circuit, noise: str, p: float, num_data: int, seed: int = 0
) -> stim.Circuit:
    """Return `circuit` with the channels of `noise` at rate p inserted.

    `seed` fixes the per-qubit multipliers of the inhomogeneous model; other models ignore it.
    """
    match noise:
        case "depolarizing":
            return map_instructions(circuit, _depolarizing(p, num_data))
    raise ValueError(f"noise must be one of {NOISE_MODELS}, got {noise!r}")


def append(circuit: stim.Circuit, name: str, targets, args: float | list[float] = ()) -> None:
    """Append one instruction as stim program text. Targets are qubits or record strings such
    as "rec[-1]". The repr of a float parses back to the same float.
    """
    args = [args] if np.isscalar(args) else args
    parens = f"({', '.join(repr(float(a)) for a in args)})" if args else ""
    circuit.append_from_stim_program_text(f"{name}{parens} {' '.join(map(str, targets))}")


def _qubits(inst: stim.CircuitInstruction) -> list[int]:
    return [t.value for t in inst.targets_copy()]


def map_instructions(circuit: stim.Circuit, rule: Rule) -> stim.Circuit:
    """Apply a per-instruction rule to every instruction, inside REPEAT blocks too."""
    out = stim.Circuit()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            out.append(
                stim.CircuitRepeatBlock(op.repeat_count, map_instructions(op.body_copy(), rule))
            )
        else:
            rule(out, op)
    return out


def _depolarizing(p: float, num_data: int) -> Rule:
    def rule(out: stim.Circuit, inst: stim.CircuitInstruction) -> None:
        q = _qubits(inst)
        match inst.name:
            case "CX" | "CZ":
                out.append(inst)
                append(out, "DEPOLARIZE2", q, p)
            case "H" | "I":
                out.append(inst)
                append(out, "DEPOLARIZE1", q, p)
            case "R" | "RX":
                out.append(inst)
                append(out, _FLIP[inst.name], q, p)
            case "M" | "MX":
                if min(q) >= num_data:
                    append(out, _FLIP[inst.name], q, p)
                out.append(inst)
            case name if name in _ANNOTATIONS:
                out.append(inst)
            case name:
                raise ValueError(f"The depolarizing model has no rule for {name}")

    return rule


def _per_qubit(multipliers: np.ndarray) -> Rule:
    """Scale each qubit's error rates by its multiplier, capped at 0.5.

    A DEPOLARIZE2 on qubits (a, b) scales by sqrt(m_a * m_b).
    """

    def rule(out: stim.Circuit, inst: stim.CircuitInstruction) -> None:
        if inst.name not in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR"):
            out.append(inst)
            return
        (p,) = inst.gate_args_copy()
        q = _qubits(inst)
        if inst.name == "DEPOLARIZE2":
            for a, b in zip(q[::2], q[1::2]):
                g = float(np.sqrt(float(multipliers[a]) * float(multipliers[b])))
                append(out, "DEPOLARIZE2", [a, b], min(p * g, 0.5))
        else:
            for a in q:
                out.append(inst.name, [a], min(p * float(multipliers[a]), 0.5))

    return rule

# The moment kind of each layer name. An I layer marks idle qubits and joins a moment of any kind.
KIND = {"I": None, "H": "gate", "CX": "gate", "CZ": "gate"}
KIND |= {"M": "measure", "MX": "measure", "R": "reset", "RX": "reset"}