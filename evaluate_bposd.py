"""Evaluate the BP-OSD baseline on the same circuits and noise as evaluate.py, in the same CSV format."""

import argparse
import csv
import time
from pathlib import Path

import ldpc
import numpy as np

from evaluate import logical_error_rate
from simulate.bb import BB_CODES
from simulate.circuits import memory

parser = argparse.ArgumentParser(description="Evaluate BP-OSD on the same circuits as evaluate.py.")
parser.add_argument("--code", default="bb72", choices=list(BB_CODES))
parser.add_argument("--ps", type=float, nargs="+", default=[0.001, 0.002, 0.003, 0.004, 0.0055, 0.007])
parser.add_argument("--iterations", type=int, default=100)
parser.add_argument("--osd-order", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=2048)
parser.add_argument("--max-shots", type=int, default=1_000_000)
parser.add_argument("--target-failures", type=int, default=400)
parser.add_argument("--seed", type=int, default=123456)
parser.add_argument("--csv", default="results/bposd.csv")
parser.add_argument("--paper", action="store_true", help="BP-OSD settings of the paper (reference [44])")
args = parser.parse_args()

code = BB_CODES[args.code]
rounds = code.d
if args.paper:
    name = "bposd_paper"
    settings = dict(max_iterations=30, check_update="ProductSum", schedule="Flooding", llr_history="final",
                    osd_method="OSD_CS", osd_order=60)
else:
    name = f"bposd_it{args.iterations}_cs{args.osd_order}"
    settings = dict(max_iterations=args.iterations, min_sum_normalization=0.875,
                    osd_method="OSD_CS", osd_order=args.osd_order)

out = Path(args.csv)
out.parent.mkdir(parents=True, exist_ok=True)
is_new = not out.exists()
with open(out, "a", newline="") as f:
    writer = csv.writer(f)
    if is_new:
        writer.writerow(["decoder", "train_code", "p_train", "step", "code", "rounds", "p_test", "seed", "shots", "failures"])
    for p in args.ps:
        memory_circuit = memory(code, rounds, "depolarizing", p)
        # the decoder reads the error mechanisms and their probabilities from the circuit
        decoder = ldpc.BpOsdDecoder(memory_circuit.circuit, **settings)
        sample = memory_circuit.sampler(1_000_000 * args.seed)      # same seed as SyndromeDataset
        shots = failures = 0
        t0 = time.time()
        while failures < args.target_failures and shots < args.max_shots:
            events, flips = sample(args.batch_size)
            predicted = np.asarray(decoder.batch_decode(events.astype(np.uint8))).astype(bool)
            failures += int((predicted != flips).any(axis=1).sum())
            shots += len(flips)
        writer.writerow([name, "", "", "", args.code, rounds, p, args.seed, shots, failures])
        f.flush()
        p_block = failures / shots
        p_l = logical_error_rate(p_block, k=len(code.z_basis), rounds=rounds)
        print(f"p: {p:.4f} | {failures}/{shots} | P_block: {p_block:.2e} | P_L: {p_l:.2e} | {shots / (time.time() - t0):.0f} shots/s")
