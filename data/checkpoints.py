from pathlib import Path
import torch
import os

def save_checkpoint(path, step, launch, model, ema, optim, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "step": step,
        "launch": launch,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optim": optim.state_dict(),
        "config": config,
    }, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, ema, optim, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    ema.load_state_dict(ckpt["ema"])
    optim.load_state_dict(ckpt["optim"])
    return ckpt["step"], ckpt["launch"] + 1