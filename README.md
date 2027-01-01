# What does a neural decoder generalise to?

A small PyTorch reimplementation of **Cascade**, the convolutional decoder for quantum error correction of Gu et al.,
[Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation](https://arxiv.org/abs/2604.08358) (2026).
It is a project for the Deep Learning course of the MVA master (ENS Paris-Saclay).

The authors train at one high noise level. This project measures what that choice changes, and what the trained decoder
can do on experiments it has never seen. The [report](report/report.pdf) and the [poster](poster/poster.pdf) presents the method and the results.

## Results

All decoders below are trained on the BB72 code, [[72, 12, 6]], with 6 rounds of circuit-level depolarizing noise.
*P*<sub>L</sub> is the error rate per logical qubit and per round.

| Trained at 0.1 % noise vs 0.55 % | All training and test noise levels |
|:--:|:--:|
| ![Error rate against training noise](figures/training_noise.png) | ![Heatmap of the error rates](figures/heatmap.png) |

- **Noise.** Even when tested at 0.1 % noise, a decoder trained at 0.1 % makes 8 to 10 times more errors than one
  trained at 0.55 %. The gain stops at about 0.4 %.
- **Time.** Without retraining, the decoder keeps the same error rate per round on experiments twice as long.
- **Space.** The same weights run on the larger BB144 code, [[144, 12, 12]], but the predictions there are poor.
- **Baseline.** With other settings, BP-OSD makes 27 to 38 times fewer errors at low noise than with the settings of the
  paper. On BB72 it is then 2 to 3 times more accurate than our small decoder. Speed is not compared.

![Transfer to more rounds and to a larger code](figures/transfer.png)

## Installation

Tested with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run every command from the root of the repository.

```bash
# train one decoder (about 45 minutes on a T4 GPU); run it again to resume from the last checkpoint
python train.py --p 0.0055 --channels 32 --depth 6 --batch-size 1024 --steps 10000 --seed 0 --out runs/bb72_p0.0055_s0

# evaluate it on BB72, then on more rounds and on a larger code
python evaluate.py runs/bb72_p0.0055_s0/last.pt --csv results/new.csv
python evaluate.py runs/bb72_p0.0055_s0/last.pt --rounds 12 --csv results/new.csv
python evaluate.py runs/bb72_p0.0055_s0/last.pt --code bb144 --rounds 6 --csv results/new.csv

# BP-OSD baseline, with our settings and with those of the paper
python evaluate_bposd.py --csv results/new_bposd.csv
python evaluate_bposd.py --paper --csv results/new_bposd.csv

# failure rate of BP-OSD on light and heavy syndromes
python syndrome_weight.py

# figures, from the CSV files in results/
python -m plotting_scripts.plot_results
python -m plotting_scripts.plot_transfer
python -m plotting_scripts.plot_curriculum
python -m plotting_scripts.plot_schema

# poster (needs Typst)
typst compile --root . poster/poster.typ
```

The poster uses training noise levels of 0.1, 0.2, 0.3, 0.4, 0.55 and 0.7 % (`--p 0.001` to `--p 0.007`) and seeds 0 and 1.

## Repository

| Path | Content |
|--|--|
| `simulate/` | BB codes and noisy circuits, from the authors' code |
| `data/` | Syndrome dataset, checkpoints |
| `model/` | The decoder: stencil convolution, residual block, full model |
| `train.py` | Training, with the three-stage noise curriculum |
| `evaluate.py`, `evaluate_bposd.py` | Error rates of a trained decoder and of BP-OSD |
| `syndrome_weight.py` | Difficulty of a syndrome against its weight |
| `results/` | Raw counts: shots and failures of every evaluation |
| `plotting_scripts/`, `figures/` | Figures and the code that draws them |
| `poster/` | Typst source and PDF of the poster |

In `results/`, `neural_seed0.csv` and `neural_seed1.csv` hold the two training seeds on BB72, `transfer.csv` holds the
tests on more rounds and on BB144, and `bposd.csv` holds the baseline.

## Credits

- `simulate/` comes from the [code released by Gu et al.](https://github.com/andigu/cascade) (MIT license), reduced to the
  BB codes and to depolarizing noise. The model is rewritten after the architecture of that code.
- BP-OSD comes from the [ldpc](https://github.com/quantumgizmos/ldpc) package.
- The poster uses the [aatts](https://typst.app/universe/package/aatts) Typst package.

The code is under the [MIT license](LICENSE).
