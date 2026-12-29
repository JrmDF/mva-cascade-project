"""Evaluate a trained decoder over a range of physical error rates and append the counts to a CSV file."""

import argparse
import csv
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel

from data.dataset import SyndromeDataset
from model.decoder import Decoder
from simulate.bb import BB_CODES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = DEVICE.type == "cuda"
HAS_BF16 = USE_CUDA and torch.cuda.is_bf16_supported(including_emulation=False)
AMP_DTYPE = torch.bfloat16 if HAS_BF16 else torch.float16


def load_model(path, code):
    """Rebuild the decoder on `code` with the EMA weights of a checkpoint."""
    ckpt = torch.load(path, map_location=DEVICE)
    config = ckpt["config"]
    model = Decoder(code=code, channels=config["channels"], depth=config["depth"]).to(DEVICE)
    ema = AveragedModel(model, use_buffers=True)
    ema.load_state_dict(ckpt["ema"])
    return ema.module.eval(), config, ckpt["step"]


@torch.no_grad()
def count_failures(model, code, rounds, p, batch_size, seed, max_shots, target_failures):
    """Sample until `target_failures` failures or `max_shots` shots. Returns (shots, failures)."""
    dataset = SyndromeDataset(code, rounds=rounds, p=p, batch_size=batch_size, seed=seed)
    shots = failures = 0
    for x, y in dataset:
        x = x.to(DEVICE).long()
        y = y.to(DEVICE).bool()
        with torch.autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=USE_CUDA):
            logits = model(x)
        failures += ((logits > 0) != y).any(dim=1).sum().item()
        shots += len(y)
        if failures >= target_failures or shots >= max_shots:
            return shots, failures


def logical_error_rate(p_block, k, rounds):
    """Error rate per logical qubit and per round (eq. 1 of the paper)."""
    inner = max(0.0, 2 * (1 - p_block) ** (1 / k) - 1)
    return (1 - inner ** (1 / rounds)) / 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained decoder over a range of error rates.")
    parser.add_argument("checkpoint")
    parser.add_argument("--code", default=None, choices=list(BB_CODES), help="default: the training code")
    parser.add_argument("--ps", type=float, nargs="+", default=[0.001, 0.002, 0.003, 0.004, 0.0055, 0.007])
    parser.add_argument("--rounds", type=int, default=None, help="default: the code distance")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-shots", type=int, default=1_000_000)
    parser.add_argument("--target-failures", type=int, default=400)
    parser.add_argument("--seed", type=int, default=123456, help="must differ from the training seeds")
    parser.add_argument("--csv", default="results/neural.csv")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    code_name = args.code or ckpt["config"]["code"]
    code = BB_CODES[code_name]
    rounds = args.rounds or code.d
    model, config, step = load_model(args.checkpoint, code)

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_new = not out.exists()
    with open(out, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["decoder", "train_code", "p_train", "step", "code", "rounds", "p_test", "seed", "shots", "failures"])
        for p in args.ps:
            t0 = time.time()
            shots, failures = count_failures(model, code, rounds, p, args.batch_size, args.seed, args.max_shots, args.target_failures)
            writer.writerow([Path(args.checkpoint).parent.name, config["code"], config["p"], step,
                             code_name, rounds, p, args.seed, shots, failures])
            f.flush()
            p_block = failures / shots
            p_l = logical_error_rate(p_block, k=len(code.z_basis), rounds=rounds)
            print(f"p: {p:.4f} | {failures}/{shots} | P_block: {p_block:.2e} | P_L: {p_l:.2e} | {shots / (time.time() - t0):.0f} shots/s")
