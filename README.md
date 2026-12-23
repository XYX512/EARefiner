# EARefiner

The official implementation of “EARefiner: An Endpoint-Aligned Diffusion Trajectory Refiner via Schrödinger Bridges for Multi-Agent Trajectory Prediction.”

## Installation

Create a Python environment and install the dependencies. For GPU training, use a PyTorch build compatible with your CUDA environment.

```bash
conda create -n earefiner python=3.10 pip -y
conda activate earefiner
python -m pip install -r requirements.txt
```

## Data and checkpoints

Both phases initialize all three splits. For example, the ETH run expects the following layout.

```text
dataset/eth/
├── train/*.txt
├── val/*.txt
└── test/*.txt
checkpoints/eth/
├── PCHGCN.pth
└── dim_128_coslr_5e-4/
    └── PCHGCN_diff.pth
```

## Train the diffusion refiner

```bash
python train.py --phase train --dataset eth --num_epochs 1000 --batch_size 128 --lr 5e-4 --hidden_size 128
```

### Test the diffusion refiner

```bash
python train.py --phase test --dataset eth --lr 5e-4 --hidden_size 128 --sample_approach dpm-solver --sample_step 5
```

## Code guide

| File | Responsibility |
| --- | --- |
| `train.py` | Command-line arguments, random seeds, and paths |
| `Processor.py` | Training, checkpoint selection, and evaluation |
| `dataloader.py` | Trajectory windows, graph construction, and caching |
| `model.py` | PCHGCN baseline |
| `common.py`, `utils.py`, `transformer.py` | Trajectory encoders, attention, and denoising blocks |
| `diffusion.py`, `dpm_solver.py` | Diffusion loss, noise schedule, and sampling |
| `metrics.py` | Trajectory error and loss utilities |

## Citation

If you use FAPKD in your research, please cite the following paper.

```bibtex
@inproceedings{xueearefiner,
  title={EARefiner: An Endpoint-Aligned Diffusion Trajectory Refiner via Schr{\"o}dinger Bridges for Multi-Agent Trajectory Prediction},
  author={Xue, Yuxi and Zhou, Xiangzheng and Chen, Xiaobo and Qian, Jianjun and Yang, Jian},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems}
}
```