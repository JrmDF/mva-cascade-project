# Imports
from data.checkpoints import load_checkpoint, save_checkpoint
from data.dataset import SyndromeDataset
from model.decoder import Decoder
from simulate.bb import BB_CODES

from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.optim import AdamW
import torch

from pathlib import Path
import numpy as np
import argparse
import math
import time
import os


parser = argparse.ArgumentParser(description="Train a neural decoder on a BB code.")
parser.add_argument("--code", default="bb72", choices=list(BB_CODES))
parser.add_argument("--p", type=float, default=0.001, help="target physical error rate")
parser.add_argument("--p-start", type=float, default=0.001, help="error rate at the start of the curriculum")
parser.add_argument("--channels", type=int, default=16)
parser.add_argument("--depth", type=int, default=3)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--steps", type=int, default=80000)
parser.add_argument("--warmup-steps", type=int, default=1000)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--log-every", type=int, default=50)
parser.add_argument("--save-every", type=int, default=1000)
parser.add_argument("--out", default=None, help="output folder")
args = parser.parse_args()

# Hyperparameters
CODE = BB_CODES[args.code]
NOISE_RATE = args.p
P_START = args.p_start
CHANNELS = args.channels
DEPTH = args.depth
BATCH_SIZE = args.batch_size
NUM_STEPS = args.steps
WARMUP_STEPS = args.warmup_steps
LEARNING_RATE = args.lr
SEED = args.seed
LOG_EVERY = args.log_every
SAVE_EVERY = args.save_every
OUT = Path(args.out or f"runs/{args.code}_p{args.p}_c{args.channels}_d{args.depth}_s{args.seed}")

HOLD = NUM_STEPS // 100
RAMP = HOLD
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = DEVICE.type == "cuda"
HAS_BF16 = USE_CUDA and torch.cuda.is_bf16_supported(including_emulation=False)
AMP_DTYPE = torch.bfloat16 if HAS_BF16 else torch.float16


# lr scheduler
def cosine_schedule(step, warmup_steps, max_steps, peak):
    """Linear warmup during the first `warmup_steps` steps then cosine decay down to 10% of the peak over `max_steps` steps"""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    elif step < max_steps:
        progress = (step - warmup_steps) / (max_steps - warmup_steps)
        return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
    else:
        return 0.1 * peak

# three-stage curriculum
def noise_rate_curriculum(step, p_start, p_target, hold, ramp, levels=20):
    if step < hold:
        return p_start
    level = min(levels, 1 + (step - hold) * levels // ramp)
    return p_start + (p_target - p_start) * level / levels


torch.manual_seed(SEED)
np.random.seed(SEED)

# Initializations
dataset = SyndromeDataset(CODE, rounds=CODE.d, p=NOISE_RATE, batch_size=BATCH_SIZE, seed=SEED)
loader = DataLoader(dataset, batch_size=None)
model = Decoder(code=CODE, channels=CHANNELS, depth=DEPTH).to(DEVICE)
ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True)
optim = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_CUDA and not HAS_BF16)

# configuring load and save
CKPT = Path(OUT) / "last.pt"
config = vars(args)

start_step, launch = 0, 0
if CKPT.exists():
    start_step, launch = load_checkpoint(CKPT, model, ema, optim, DEVICE)
    print(f"Reprise au pas {start_step}")

dataset.seed = 1000 * SEED + launch
data = iter(loader)

# Training loop
model.train()
running_loss = running_fail = 0
t0 = time.time()
for step in range(start_step, NUM_STEPS):

    # updating learning rate
    for group in optim.param_groups:
        group["lr"] = cosine_schedule(step, WARMUP_STEPS, NUM_STEPS, LEARNING_RATE)

    # updating noise rate
    dataset.p = noise_rate_curriculum(step, P_START, NOISE_RATE, HOLD, RAMP)
    x, y = next(data)

    # conversion
    x = x.to(DEVICE).long()
    y = y.to(DEVICE).float()

    # forward pass
    with torch.autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=USE_CUDA):
        logits = model(x)
    logits = logits.float()
    loss = F.binary_cross_entropy_with_logits(logits, y)
    fail = ((logits > 0) != y.bool()).any(dim=1).float().mean()
    running_loss += loss.detach() / LOG_EVERY
    running_fail += fail / LOG_EVERY

    # backward pass
    optim.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optim)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optim)
    scaler.update()

    # exponential moving average
    if step >= HOLD + RAMP:
        ema.update_parameters(model)

    if USE_CUDA:
        model.compile()

    # saving model
    if (step + 1) % SAVE_EVERY == 0 or step + 1 == NUM_STEPS:
        save_checkpoint(CKPT, step + 1, launch, model, ema, optim, config)

    # printing loss evolution 
    if (step + 1) % LOG_EVERY == 0:
        loss_value, fail_value = running_loss.item(), running_fail.item()
        speed = LOG_EVERY * BATCH_SIZE / (time.time() - t0)
        t0 = time.time()
        print(f"STEP {step + 1} | p: {dataset.p:.4f} | Loss: {loss_value:.4f} | Failure rate: {fail_value:.4f} | {speed:.0f} shots/s")
        running_loss = running_fail = 0.0