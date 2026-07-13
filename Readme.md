# Intel Image Classification — ConvNeXt-Base Transfer Learning

A complete, end-to-end computer-vision pipeline for six-class natural-scene classification: dataset ingestion and augmentation, transfer-learning experiments across four backbones, a GPU training loop with mixed precision and early stopping, and a local inference stack (Flask JSON API + static browser front end).

**Dataset:** [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (`puneet6060`) — 14,034 training images, 3,000 validation images, 6 classes.

**Classes:** `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`

---

## Table of contents

- [What this repository contains](#what-this-repository-contains)
- [Results](#results)
- [Training curves — the four benchmarked architectures](#training-curves--the-four-benchmarked-architectures)
- [Live demo](#live-demo)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [The pipeline, step by step](#the-pipeline-step-by-step)
- [API reference](#api-reference)
- [Reproducing the training run](#reproducing-the-training-run)
- [Known gaps and caveats](#known-gaps-and-caveats)
- [Further documentation](#further-documentation)
- [Author and license](#author-and-license)

---

## What this repository contains

| File | Role |
|---|---|
| [`training_notebook.ipynb`](training_notebook.ipynb) | The full training pipeline, written to run on Kaggle with a GPU accelerator. Data discovery → transforms → model → train/val loop → curves → confusion matrix → checkpoint export. |
| [`app.py`](app.py) | Flask inference server. Rebuilds the ConvNeXt-Base graph, loads the trained checkpoint, exposes `POST /predict`. |
| [`index.html`](index.html) | Zero-build browser front end (Tailwind via CDN). Drag-and-drop upload, calls the API, renders a ranked probability distribution. |
| [`resnet18_training_curves.png`](resnet18_training_curves.png) | Curves from the **pre-regularization** ResNet-18 baseline — the overfitting evidence that motivated the whole regularization stack. Superseded by Chart 4. See [Known gaps](#known-gaps-and-caveats). |
| [`images/`](images/) | Training curves for all four benchmarked architectures ([charts](#training-curves--the-four-benchmarked-architectures)) and screenshots of the running app ([demo](#live-demo)). |
| [`DOCUMENTATION.md`](DOCUMENTATION.md) | Line-by-line technical reference for every step, cell, and function in the project. |
| [`ENGINEERING_REPORT.md`](ENGINEERING_REPORT.md) | The engineering narrative: decisions, trade-offs, evidence, failure modes, and what I would do next. |
| `convnext_base_intel.pth` | The trained checkpoint. **Not in the repository** — `*.pth` is gitignored because of GitHub's 100 MB blob limit (this file is ~350 MB). You must supply it. |

---

## Results

The final production model is **ConvNeXt-Base**, fine-tuned end-to-end from ImageNet weights.

| Metric | Value | Source |
|---|---:|---|
| Best validation loss | **≈0.529** | [Chart 1](#chart-1--convnext-base-the-production-model), epoch 8 |
| Peak validation accuracy | **≈95.4%** | [Chart 1](#chart-1--convnext-base-the-production-model) |
| Trainable parameters | 87,572,614 | Notebook cell 9 output |
| Epochs completed | **11**, ended by early stopping | [Chart 1](#chart-1--convnext-base-the-production-model) |
| Wall-clock per epoch | ~203–231 s on a Tesla T4 | Notebook cell 11 output |

Note that the validation loss is not directly comparable to a textbook cross-entropy figure: the loss function uses `label_smoothing=0.1`, which places a floor of roughly 0.5 on the loss even for a perfect classifier. The number to read for model quality is the **accuracy**, not the loss. This is explained in full in the [engineering report](ENGINEERING_REPORT.md).

The committed notebook's saved output shows a *truncated* 7-epoch re-run of this same configuration. The curves in [Chart 1](#chart-1--convnext-base-the-production-model) are the full 11-epoch run that produced the deployed checkpoint, and they are what the figures above report.

### Architecture benchmark

Four ImageNet-pretrained backbones were evaluated under an identical training and evaluation protocol:

| Architecture | Validation accuracy | Verdict |
|---|---:|---|
| ResNet-18 | 94.2% | Baseline. Ran its full 15-epoch budget. |
| EfficientNet-B0 | 93.8% | Lightweight alternative; no accuracy win here. |
| ConvNeXt-Tiny | 94.9% | Strong, and roughly 4× cheaper than Base. |
| **ConvNeXt-Base** | **95.4%** | **Selected for deployment.** |

Every one of these four runs has its training curves preserved — see the [next section](#training-curves--the-four-benchmarked-architectures). The curves confirm the ranking, and they also show that the top two rows are separated by a margin thinner than the table's precision suggests. That is examined in the [engineering report](ENGINEERING_REPORT.md).

---

## Training curves — the four benchmarked architectures

All four backbones were trained under an identical protocol, and every run's loss and accuracy curves were preserved. Because all four use `label_smoothing=0.1`, they share the same ~0.5 loss floor and are **directly comparable to one another**.

Read these charts for *shape*, not just for the final number. The endpoint tells you how good a model is. The trajectory tells you whether it was still improving, where the training budget went, and — most usefully — *which* failure mode you are looking at.

### Chart 1 — ConvNeXt-Base (the production model)

![ConvNeXt-Base: loss and accuracy curves over 11 epochs, showing validation loss bottoming near epoch 8](images/chart1.jpeg)

**11 epochs. Best validation loss ≈0.529 around epoch 8. Peak validation accuracy ≈95.4%.**

This is the run that produced the deployed checkpoint, and it is the cleanest of the four. Validation accuracy is already at **91.8% after a single epoch** — the clearest possible demonstration of what transfer learning buys. The backbone arrived already knowing what foliage, masonry, water, and sky look like; only the six-way decision boundary was new.

Two things reward a closer look.

**Validation loss bottoms out around epoch 8 and then turns upward** (≈0.529 → ≈0.535) while training loss keeps falling to ≈0.49. That divergence is the onset of overfitting, and catching it is precisely what early stopping exists for. With `patience=3`, training continued three more epochs to confirm the trend was real rather than noise, then halted at 11. **The checkpoint on disk is the epoch-8 model, not the epoch-11 model** — which is the entire payoff of fusing checkpointing to the stopping criterion. The system stopped at the right moment *and* saved the right weights.

**The train and validation accuracy curves cross at roughly epoch 6.** Before that point validation accuracy sits *above* training accuracy — which looks alarming and is not. Training accuracy is measured on aggressively augmented images (60% crops, `TrivialAugmentWide` distortions) with dropout active; validation is measured on clean center crops with dropout off. The training task is genuinely the harder one. The crossover is simply the moment the model becomes strong enough to handle the augmented distribution about as well as the clean one. Its presence is confirmation the regularization is doing real work.

### Chart 2 — ConvNeXt-Tiny

![ConvNeXt-Tiny: loss and accuracy curves over 9 epochs, tracking closely with ConvNeXt-Base](images/chart2.jpeg)

**9 epochs. Best validation loss ≈0.535. Peak validation accuracy ≈94.8%.**

The most consequential chart in the set, and the one worth staring at longest.

Tiny reaches **~94.5% validation accuracy by epoch 3** and then essentially flattens. Its curve is close to indistinguishable in shape from Base's, and it finishes roughly half a percentage point behind — on a 3,000-image validation set, a gap of about fifteen images. Tiny does this with **one third of Base's parameters** (29 M vs 88 M), trains around four times faster, and produces a checkpoint small enough to actually distribute.

The engineering question this chart poses is not rhetorical: *is half a point worth 3× the parameters, 4× the training cost, and a 350 MB checkpoint that cannot be committed to GitHub?* The curves say the two models learned essentially the same function. The [engineering report](ENGINEERING_REPORT.md) argues Tiny was the better deployment choice.

Note the same mechanism at work here too: validation loss turns up around epoch 8, and early stopping fires at 9.

### Chart 3 — EfficientNet-B0

![EfficientNet-B0: loss and accuracy curves over the full 15 epochs, plateauing below the other models](images/chart3.jpeg)

**Full 15 epochs. Best validation loss ≈0.56. Peak validation accuracy ≈93.8%.**

The weakest of the four, and instructive precisely *because* of how it fails. Early stopping never fired: this run consumed its entire 15-epoch budget with validation loss still gently declining at the end. EfficientNet-B0 is not overfitting — it is **underfitting**. At 5 M parameters it lacks the capacity to model this task as well as the others, and it converges more slowly besides (~83% after epoch 1, against ConvNeXt-Base's 91.8%).

This is a genuinely different failure mode from overfitting, and it is worth learning to recognize on sight. A model that plateaus below its peers with a *narrow* train/validation gap is capacity-limited, and more epochs will not rescue it. Compare that to the classic overfitting signature — a *widening* gap — which calls for more data or stronger regularization. Underfitting calls for a bigger model. The benchmark duly found one.

### Chart 4 — ResNet-18 (baseline)

![ResNet-18: loss and accuracy curves over the full 15 epochs, with train and validation tracking closely](images/chart4.jpeg)

**Full 15 epochs. Best validation loss ≈0.565. Peak validation accuracy ≈94.2%.**

The baseline, and a quietly impressive one: an 11 M-parameter architecture from 2015 lands within about 1.2 points of an 88 M-parameter 2022 architecture. Like EfficientNet-B0, it runs its full budget without triggering early stopping, and its train and validation curves converge and then track closely to the end.

**An important note on this chart.** It is *not* the same run as the committed [`resnet18_training_curves.png`](resnet18_training_curves.png) in the repository root. That older file shows losses starting at 0.30, with training accuracy running away to 99% while validation stalls near 93.7% — the textbook overfitting signature, from **before** label smoothing and the heavier augmentation were introduced. Chart 4 is the *regularized* ResNet-18, re-run under the final protocol: the runaway gap is gone, and validation accuracy improved from ~93.7% to ~94.2%.

Placed side by side, those two ResNet-18 charts are the single most valuable piece of evidence in this project. They document a diagnosis and a cure. The old curve is the disease; the new one is the treatment working. The regularization stack was a *measured response to observed overfitting*, not a reflexive application of best practices — and these two images are the proof.

### What the four charts say together

| Model | Epochs | Ended by | Val accuracy | Diagnosis |
|---|---:|---|---:|---|
| **ConvNeXt-Base** | 11 | Early stopping | **≈95.4%** | Best fit. Overfitting caught at epoch 8. |
| ConvNeXt-Tiny | 9 | Early stopping | ≈94.8% | Effectively tied with Base, at ⅓ the size. |
| ResNet-18 | 15 | Budget exhausted | ≈94.2% | Solid baseline; capacity-limited. |
| EfficientNet-B0 | 15 | Budget exhausted | ≈93.8% | Underfitting — insufficient capacity. |

There is a pattern here worth naming. **The two ConvNeXt models stop early because they are strong enough to begin overfitting inside the budget. The two smaller models exhaust the budget because they never get there.** The *reason a run ended* is itself a diagnostic — it tells you which side of the capacity/regularization trade-off each model sits on, and it costs nothing to read off the chart.

---

## Live demo

Both screenshots below are real inference runs against the deployed stack — an image dropped into [`index.html`](index.html), posted to the running Flask API, and scored by the trained ConvNeXt-Base checkpoint. They are end-to-end evidence that the full pipeline works, not mockups.

The interface is a two-panel layout: the uploaded image on the left, and on the right the top prediction with its confidence, followed by the complete probability distribution across all six classes, sorted descending.

### Test 1 — `buildings`

![Test 1: a multi-storey apartment block classified as Buildings with 94.62% confidence](images/test1.jpeg)

A multi-storey residential block. The model predicts **Buildings at 94.62%**, and the remaining five classes each land at roughly 1% — mountain and sea at 1.2%, forest at 1.1%, glacier at 1.0%, street at 0.9%.

The interesting detail here is `street` sitting *last* at 0.9%. Buildings and street are the pair most likely to be confused on this dataset, since a street photograph is usually also a photograph of buildings. The model isn't merely getting the answer right — it is drawing the distinction correctly, keying on the fact that the subject fills the frame and no road surface is present.

### Test 2 — `forest`

![Test 2: a dense stand of trees classified as Forest with 92.81% confidence](images/test2.jpeg)

A dense stand of trees photographed from below. The model predicts **Forest at 92.81%**, with buildings and sea at 1.6%, street and mountain at 1.4%, and glacier at 1.2%.

### Reading the confidence numbers

Neither prediction is 99.9%, and that is the intended behaviour rather than a weakness.

The model was trained with `label_smoothing=0.1`, which explicitly teaches it *not* to be maximally confident: the training target assigns 0.9 to the true class and spreads the remaining 0.1 across the others, penalizing saturated outputs. A well-calibrated 93–95% on a clean, unambiguous image is exactly the response that setup is designed to produce. A model returning 99.99% on everything would be poorly calibrated — confidently wrong just as often as it is confidently right, and useless as a signal of when to trust it.

The near-uniform ~1% floor across the non-predicted classes is the same effect seen from the other side, and it is what a healthy softmax distribution looks like here. The full reasoning is in the [engineering report](ENGINEERING_REPORT.md).

---

## Repository layout

```text
We_CV_Day_One/
├── app.py                          # Flask inference API (port 5000)
├── index.html                      # Static front end — open directly in a browser
├── training_notebook.ipynb         # Kaggle GPU training pipeline (23 cells)
├── resnet18_training_curves.png    # Pre-regularization ResNet-18 (superseded by chart4)
├── images/
│   ├── chart1.jpeg                 # ConvNeXt-Base curves  — 11 epochs, 95.4%
│   ├── chart2.jpeg                 # ConvNeXt-Tiny curves  —  9 epochs, 94.8%
│   ├── chart3.jpeg                 # EfficientNet-B0 curves— 15 epochs, 93.8%
│   ├── chart4.jpeg                 # ResNet-18 curves      — 15 epochs, 94.2%
│   ├── test1.jpeg                  # Live demo — buildings, 94.62%
│   └── test2.jpeg                  # Live demo — forest, 92.81%
├── Readme.md                       # This file
├── DOCUMENTATION.md                # Step-by-step technical reference
├── ENGINEERING_REPORT.md           # Engineering decisions and analysis
├── .gitignore                      # Excludes *.pth
└── convnext_base_intel.pth         # (you supply) trained weights, ~350 MB
```

---

## Quick start

### 1. Prerequisites

Python 3.12 (the notebook ran on 3.12.13). A GPU is required to *train*; inference runs fine on CPU.

```bash
pip install torch torchvision flask flask-cors pillow
```

The notebook additionally needs `matplotlib`, `numpy`, and `scikit-learn`, all preinstalled in the Kaggle image.

### 2. Obtain the weights

Train the model yourself (see [Reproducing the training run](#reproducing-the-training-run)) or copy an existing checkpoint. Place it in the repository root under the exact name the server expects:

```text
convnext_base_intel.pth
```

The server will start without it, but every prediction will be nonsense — see the warning in [Known gaps](#known-gaps-and-caveats).

### 3. Start the API

```bash
python app.py
```

It binds to `0.0.0.0:5000`. On startup it prints one of:

```text
Found checkpoint at convnext_base_intel.pth. Processing weights...
Weights loaded successfully!
```

or

```text
ERROR: Checkpoint file 'convnext_base_intel.pth' not found!
```

**Read that line.** It is the only signal that the model is real.

### 4. Open the front end

Open [`index.html`](index.html) directly in a browser — no build step, no static server needed. It is hard-coded to call `http://localhost:5000/predict`, and the API enables permissive CORS so a `file://` page can reach it.

Drag in an image; you get the top class, its confidence, and an animated bar for every class. See [Live demo](#live-demo) for what a successful run looks like.

---

## The pipeline, step by step

A condensed tour. The exhaustive version, cell by cell and line by line, is in [`DOCUMENTATION.md`](DOCUMENTATION.md).

**1. Dataset discovery.** The Kaggle dataset nests its splits as `seg_train/seg_train/<class>/`, and the mount point varies depending on how the dataset is attached. Rather than hard-coding a path, the notebook walks `/kaggle/input` to find the dataset root, then probes both the nested and the flat layout for each split. Paths that resolve at runtime instead of at authoring time are the difference between a notebook that runs and one that runs *once*.

**2. Transforms.** Training uses `RandomResizedCrop(224, scale=(0.6, 1.0))` → `RandomHorizontalFlip` → `TrivialAugmentWide` → `ToTensor` → ImageNet normalization. Validation uses the deterministic `Resize(256)` → `CenterCrop(224)` → `ToTensor` → normalize. The ImageNet mean and standard deviation are not optional decoration: the pretrained backbone's first-layer filters were learned on that exact input distribution.

**3. Model.** `convnext_base` with ImageNet weights. The classifier head is rebuilt as `LayerNorm2d → Flatten → Dropout(0.5) → Linear(1024, 6)`, keeping the original normalization and flatten stages and inserting dropout before the new six-way output.

**4. Optimizer.** `AdamW` with **discriminative learning rates**: `2e-5` for the pretrained backbone, `1e-3` (fifty times higher) for the randomly initialized head. Weight decay `1e-2`. This is the single most consequential choice in the training script — a uniform learning rate either destroys the pretrained features or starves the new head.

**5. Schedule and loss.** `OneCycleLR` over the two parameter groups, and `CrossEntropyLoss(label_smoothing=0.1)` to discourage overconfident logits.

**6. Training loop.** Mixed precision via `torch.autocast` plus `GradScaler` (roughly a 2× throughput win on the T4's tensor cores). Early stopping with `patience=3` and `min_delta=0.001`, checkpointing on every improvement in validation loss, and restoring the best checkpoint once the loop exits.

**7. Evaluation.** A `classification_report` and a confusion matrix over the 3,000-image validation split, plus a qualitative pass over eight images from the unlabeled `seg_pred` set.

**8. Serving.** `app.py` reconstructs the graph, remaps the checkpoint's `state_dict` defensively, sets `model.eval()`, and answers `POST /predict` with a softmax vector.

---

## API reference

### `POST /predict`

Multipart form upload. The handler accepts the file under the key `file` or `image`, and falls back to the first uploaded file under any key.

```bash
curl -X POST -F "file=@mountain.jpg" http://localhost:5000/predict
```

**200 — success.** A JSON array of six floats: the softmax distribution, ordered to match
`['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']`.

```json
[0.0012, 0.0004, 0.0233, 0.9701, 0.0043, 0.0007]
```

**400 — no image.** `{"error": "No image uploaded"}`

**500 — decode or inference failure.** `{"error": "<exception message>"}`

The class order is *positional*, not labelled. The front end reconstructs the names from its own hard-coded `classes` array. Both lists must stay in lockstep with the `ImageFolder` ordering (alphabetical), which is why they are alphabetical everywhere.

Images are converted to RGB (dropping any alpha channel), resized so the short side is 256, center-cropped to 224×224, and ImageNet-normalized — the same deterministic transform used for validation. JPG, JPEG, PNG, and WEBP all decode through Pillow.

---

## Reproducing the training run

The notebook is written for Kaggle and assumes `/kaggle/input` and `/kaggle/working`.

1. Create a new Kaggle notebook.
2. **Add data** → search *Intel Image Classification* (`puneet6060`) → Add.
3. **Settings → Accelerator → GPU** (T4 or P100).
4. Run all cells.

Expect roughly 3.5 minutes per epoch on a T4, and about 25 minutes end-to-end for the seven epochs the saved run took.

Outputs land in `/kaggle/working/`:

- `convnext_base_intel.pth` — checkpoint containing `model_state_dict`, `class_names`, `arch`, `img_size`
- `convnext_base_history.json` — per-epoch losses, accuracies, and epoch wall-times
- `convnext_base_training_curves.png` — loss and accuracy curves

Download the `.pth`, drop it in the repository root, and the Flask API will pick it up.

To run outside Kaggle, the two things you must change are the dataset root (cell 3) and the `/kaggle/working/` output prefixes (cells 11, 13, 19, and 21).

---

## Known gaps and caveats

I would rather document these than let a reader discover them the hard way.

**The root-level curves PNG is a superseded run.** [`resnet18_training_curves.png`](resnet18_training_curves.png) is the *pre-regularization* ResNet-18 baseline: 8 epochs, losses starting near 0.30, training accuracy climbing to 99% while validation flatlines around 93.7%. It is kept deliberately, because that widening train/validation gap is the overfitting evidence that motivated the entire regularization stack. It is superseded by [Chart 4](#chart-4--resnet-18-baseline), which is the same architecture re-run under the final protocol. Do not read the root PNG as a current result — read it as the diagnosis.

**The committed notebook's outputs are from a truncated re-run.** The notebook's saved cell output shows 7 epochs with early stopping never firing. The deployed model is the **11-epoch** run shown in [Chart 1](#chart-1--convnext-base-the-production-model), where early stopping *did* fire after validation loss turned upward at epoch 8. The two runs share a configuration; only the chart reflects the run that produced the checkpoint. The notebook should be re-exported with the full run's outputs so the two artifacts agree.

**A missing checkpoint fails silently at inference time.** If `convnext_base_intel.pth` is absent, `app.py` prints an error, but then continues on to `model.eval()` and serves predictions from a randomly initialized ConvNeXt-Base. You get a well-formed 200 response containing six meaningless floats. The startup log is your only warning.

**`load_state_dict(..., strict=False)` will not tell you if the backbone failed to load.** The loader copies only keys prefixed `features.`, then shape-matches the classifier tensors. Passing `strict=False` suppresses any complaint about missing or unexpected keys. This is deliberate — it makes the loader tolerant of torchvision version differences in the head's layer indices — but it means a checkpoint from a *different* architecture would load "successfully" and then predict garbage.

**The API has no operational hardening.** There is no upload size limit, no content-type allowlist beyond whatever Pillow will decode, no authentication, no rate limiting, and inference is single-image (batch-of-one) only. `CORS(app)` allows every origin. This is a local demo server and should be treated as one. The [engineering report](ENGINEERING_REPORT.md) sets out what a production deployment would actually need.

**No fixed random seed.** Neither the data shuffling nor the augmentation nor the head initialization is seeded, so an exact re-run will not exactly reproduce these numbers.

---

## Further documentation

- **[`DOCUMENTATION.md`](DOCUMENTATION.md)** — the complete technical reference. Every notebook cell, every function in `app.py`, every element of the front end, with the rationale for each parameter.
- **[`ENGINEERING_REPORT.md`](ENGINEERING_REPORT.md)** — the engineering analysis. Why each decision was made, what the alternatives were, what the evidence says, where the risks are, and a concrete roadmap.

---

## Author and license

**Ahmed Hassan** — Computer Engineering Student — [github.com/AhmedH32](https://github.com/AhmedH32)

For educational and research purposes.
