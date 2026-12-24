# BrainVLA

**Brain-conditioned Action Policies for Neural Motor Decoding [ICLR2027](https://openreview.net/forum?id=2rS4h4KlVA&noteId=7cyu4fNVXf)**

Paper link: https://arxiv.org/abs/2609.34561

We built a route for neural motor decoding to draw on large-scale robotic priors
through brain-conditioned VLA policies.

## Overview

| Stage | Input | Trainable components | Output |
|---|---|---|---|
| 1. Dataset generation | Action labels | - | Rendered RGB, proprioception, language instruction, action labels, success criterion |
| 2. OpenVLA-OFT fine-tuning | Rendered RGB, proprioception, language instruction, action labels | OpenVLA LoRA adapters, action head, proprio projector | Merged policy checkpoint at step 50,000 |
| 3. Neural encoder training | Causal spike windows, RGB, proprioception, action labels; instructions for training supervision | Neural encoder and projection into the policy embedding space | `best.pt` neural bridge checkpoint |

![BrainVLA framework](docs/figures/BrainVLA_framework.png)

## Dataset

- [Dataset 1](https://dandiarchive.org/dandiset/000954)
- [Dataset 2](https://dandiarchive.org/dandiset/000953)

### Generate compatible Dataset 1 from public NWB files

On Linux with Python 3.10 and EGL, run the following from the repository root.

```bash
python -m pip install -r requirements/D1.txt
python scripts/generate_D1.py --download
```

This downloads the .nwb dataset, matches manual instructions to
NWB intervals, renders the MuJoCo scene and writes paired Neural RLDS, generate VLA-compatible dataset. See the [generation guide](docs/%20D1.md).

## Fine-tune OpenVLA-OFT

```bash
python scripts/finetune_openvla.py
```

The target output is
`outputs/openvla/<run-name>--50000_chkpt/`, containing merged model shards,
LoRA adapters, action head, proprio projector, tokenizer/processor and statistics.

## Train the neural encoder

```bash
python scripts/train_neural_encoder.py
```
Train a neural encoder to generate neural representation which can convey motor intention to action policies.

## Closed-loop evaluation

```bash
python scripts/evaluate_closed_loop.py
```

Evaluate the brain-conditioned action policy in MuJoCo.

## Citation

Hope this code is helpful. I would appreciate you citing us in your paper.

```bibtex
@article{jin2026brain,
  title={Brain-conditioned action policies for neural motor decoding},
  author={Jin, Luyao and Zhao, Running and Zhao, Huan and Cheung, Vincent CK and Liao, Wei-Hsin},
  journal={arXiv preprint arXiv:2609.34561},
  year={2026}
}
```
