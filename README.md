# CINEMAE

**CINEMAE: Leveraging Frozen Masked Autoencoders for Cross-Generator AI Image Detection**  
Minsuk Jang, Hyeonseo Jeong, Minseok Son, and Changick Kim · [Paper (arXiv)](https://arxiv.org/abs/2511.06325)

CINEMAE detects AI-generated images by combining the global CLS embedding of a frozen ViT-L/16 masked autoencoder with three local anomaly statistics. For each image, the detector measures the range and mean of the masked-patch scores, then measures how much the mean changes under a new mask. A classifier combines these statistics with the global embedding. See [model.py](model.py).

## Installation

```bash
git clone https://github.com/tersite1/CINEMAE.git
cd CINEMAE
python -m pip install 'torch>=2.6' torchvision 'transformers~=4.57.0' numpy pillow scikit-learn tqdm
```

For GPU training, install a PyTorch and torchvision build compatible with your CUDA environment. The detector loads its pretrained backbone from [facebook/vit-mae-large](https://huggingface.co/facebook/vit-mae-large).

A CPU smoke test used Python 3.12, PyTorch 2.6.0, torchvision 0.21.0, and Transformers 4.57.6. It trained a small randomly initialized MAE-based detector for one epoch on synthetic images, reloaded its checkpoint, and evaluated all eight generator directories.

## Detector checkpoint

This release contains the source code. The paper's trained detector checkpoint and experiment-specific configuration are not bundled. To obtain a detector checkpoint, train with your own configuration as described below. The trainer saves the model with the best validation accuracy to `Config.CHECKPOINT_PATH`.

Evaluation reads `model_state_dict` and a Python `config` object from the checkpoint. Keep the module defining the saved `Config` class importable under its original name (for example, `config.py` in the repository root). Use a checkpoint from a trusted source because it contains a serialized Python object.

## Evaluate on GenImage

Place each generator's validation split under `data/genimage/`. The evaluator maps `nature` to real (0) and `ai` to generated (1). The Midjourney directories, for example, are `data/genimage/Midjourney/imagenet_midjourney/val/nature/` and `data/genimage/Midjourney/imagenet_midjourney/val/ai/`. Use the eight generator paths defined in `GENERATORS` for the full benchmark. [GenImage dataset](https://github.com/GenImage-Dataset/GenImage) · [Evaluation script](eval_genimage.py)

```bash
python eval_genimage.py --checkpoint ./cinemae.pth --bs 48 --nw 6 --out-dir results_genimage
```

The JSON output contains accuracy, real and generated class accuracies, ROC-AUC, and sample counts for each evaluated generator. The terminal reports mean accuracy over the generators found. To check the setup on a small subset, add `--limit 8` for up to eight images per class per generator.

## Train

Create an importable `config.py` in the repository root with a `Config` class. For a new experiment, choose your training and validation folders and compute the normalization statistics on training data. The trainer uses the following fields and methods. [Training script](train.py) · [Dataset loader](dataset.py)

| Configuration | Values or interface |
| --- | --- |
| Backbone and masks | `MAE_MODEL_NAME = 'large'`, `MASK_RATIO = 0.75`, `CLS_MASK_RATIO = 0.75`, `NUM_PERTURBATIONS = 1` (two reconstruction masks in total) |
| Local scores | `NLL_METHOD = 'conditional_gaussian'`, `LCAS_MODE = 'full'`, `COND_GAUSS_PRED_LAMBDA = 0.1`. Set `DSTAT_TARGET = 'recon'` to score reconstructed patches. Legacy configurations that omit this field score the original masked patches. |
| Fusion and normalization | `USE_LATE_FUSION = False`, `FUSION_MODE = 'add'`, `NORMALIZATION_TYPE = 'zscore'`, `NLL_CLAMP_RANGE = (-10.0, 10.0)` |
| Training-set statistics | `S1_STATS` (range) and `S2_STATS` (mean score) each contain `mean`, `std`, `p25`, `p50`, and `p75`. `S3_STATS` (change in mean across masks) needs `mean` and `std`. |
| Image preprocessing | `get_transforms()` returns a callable that converts an RGB image to a normalized `3 × 224 × 224` tensor. Match `IMAGENET_MEAN` and `IMAGENET_STD` to the transform. An optional `get_train_transforms()` supplies training augmentations. |
| Data | `TRAIN_DOMAINS` is a list of dictionaries with `name`, `train_nature_folder`, and `train_ai_folder`. `TEST_DOMAINS` supplies validation data with `name`, `val_nature_folder`, and `val_ai_folder` for the simple folder layout. |
| Optimization | `BATCH_SIZE = 32` per GPU, `NUM_EPOCHS = 25`, `LEARNING_RATE = 1e-4` (base rate). DDP multiplies the base rate by the number of processes. The trainer uses Adam, binary cross-entropy with logits, and cosine annealing. |
| Runtime and outputs | Set `NUM_WORKERS`, `USE_AMP`, `USE_COMPILE`, `LOG_DIR`, and `CHECKPOINT_PATH`. Implement `print_analysis_summary()` to print your configuration. |

```bash
# Single GPU
python train.py --config config.py

# Four GPUs on one machine
python train.py --config config.py --multigpu --method DDP --gpus 0,1,2,3
```

The training and evaluation scripts use `MAEBasedDetector`. The separate [scorer.py](scorer.py) module provides `MAEZeroShotScorer` for standalone masked-reconstruction scoring.

## Citation

```bibtex
@misc{jang2025cinemaeleveragingfrozenmasked,
  title={CINEMAE: Leveraging Frozen Masked Autoencoders for Cross-Generator AI Image Detection},
  author={Minsuk Jang and Hyeonseo Jeong and Minseok Son and Changick Kim},
  year={2025},
  eprint={2511.06325},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2511.06325}
}
```
