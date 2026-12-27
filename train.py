# Imports
from data.dataset import SyndromeDataset
from model.decoder import Decoder
from simulate.bb import BB_CODES

from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.optim import AdamW

import numpy as np
import torch
import os

# Hyperparameters
DEPTH = 3
CHANNELS = 16
BATCH_SIZE = 128
NOISE_RATE = 0.001
CODE = BB_CODES["bb72"]
LEARNING_RATE = 3e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_STEPS = 1000
LOG_EVERY = 50
SEED = 0

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(os.cpu_count() or 1)

# Initializations
dataset = SyndromeDataset(CODE, rounds=CODE.d, p=NOISE_RATE, batch_size=BATCH_SIZE, seed=SEED)
loader = DataLoader(dataset, batch_size=None)
model = Decoder(code=CODE, channels=CHANNELS, depth=DEPTH).to(DEVICE)
optim = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

# Training loop
model.train()
running_loss = 0
running_fail = 0
for step, (x, y) in enumerate(loader):

    if step >= NUM_STEPS:
        break

    # conversion
    x = x.to(DEVICE).long()
    y = y.to(DEVICE).float()

    # forward pass
    logits = model(x)
    loss = F.binary_cross_entropy_with_logits(logits, y)
    fail = ((logits > 0) != y.bool()).any(dim=1).float().mean()
    running_loss += loss.detach() / LOG_EVERY
    running_fail += fail / LOG_EVERY

    # backward pass
    optim.zero_grad()
    loss.backward()
    optim.step()

    if (step + 1) % LOG_EVERY == 0:
        print(f"STEP {step + 1} | Loss: {running_loss.item():.4f} | Failure rate: {running_fail.item():.4f}")
        running_loss = running_fail = 0.0

