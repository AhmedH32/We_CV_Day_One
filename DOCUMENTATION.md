# Technical Documentation

A complete reference for every step in this project: what the code does, why each parameter has the value it has, and what would break if it were changed.

This document is descriptive — it documents the code as it exists in the repository. Where a design choice has a consequence worth knowing about, the consequence is stated plainly rather than glossed over.

**Contents**

1. [System overview](#1-system-overview)
2. [The training pipeline (`training_notebook.ipynb`)](#2-the-training-pipeline-training_notebookipynb)
   - [Cell 1 — Environment and device selection](#cell-1--environment-and-device-selection)
   - [Cell 3 — Dataset discovery](#cell-3--dataset-discovery)
   - [Cell 5 — Transforms and DataLoaders](#cell-5--transforms-and-dataloaders)
   - [Cell 7 — Batch inspection](#cell-7--batch-inspection)
   - [Cell 9 — Model construction and optimizer](#cell-9--model-construction-and-optimizer)
   - [Cell 11 — The training loop](#cell-11--the-training-loop)
   - [Cell 13 — Training curves](#cell-13--training-curves)
   - [Cell 15 — Confusion matrix and classification report](#cell-15--confusion-matrix-and-classification-report)
   - [Cell 17 — Qualitative predictions](#cell-17--qualitative-predictions)
   - [Cells 19 and 21 — Checkpoint export](#cells-19-and-21--checkpoint-export)
3. [The inference server (`app.py`)](#3-the-inference-server-apppy)
4. [The front end (`index.html`)](#4-the-front-end-indexhtml)
5. [The checkpoint contract](#5-the-checkpoint-contract)
6. [Data flow, end to end](#6-data-flow-end-to-end)
7. [Parameter reference](#7-parameter-reference)
8. [Operational runbook](#8-operational-runbook)

---

## 1. System overview

The project is two separable subsystems joined by exactly one artifact — the checkpoint file.

```text
┌─────────────────────────────────────────────────────────────┐
│  TRAINING  (Kaggle, GPU)                                     │
│                                                              │
│  Intel dataset ──► ImageFolder ──► augmented DataLoader      │
│                                          │                   │
│                                          ▼                   │
│                           ConvNeXt-Base (ImageNet weights)   │
│                           + new 6-way head                   │
│                                          │                   │
│                    AdamW / OneCycleLR / AMP / EarlyStopping  │
│                                          │                   │
│                                          ▼                   │
│                          convnext_base_intel.pth  ───────────┼──┐
└─────────────────────────────────────────────────────────────┘  │
                                                                 │
┌─────────────────────────────────────────────────────────────┐  │
│  INFERENCE  (local, CPU is fine)                             │  │
│                                                              │  │
│  index.html ──(multipart POST)──► app.py ◄───────────────────┼──┘
│      ▲                              │                        │
│      │                              ▼                        │
│      └──────(JSON: 6 softmax floats)─                        │
└─────────────────────────────────────────────────────────────┘
```

The interface between them is narrow and worth stating explicitly, because it is where the system is most likely to break: **the serving code must rebuild the same architecture the training code saved, and the class list must be in the same order on both sides.** Nothing in the code enforces either invariant at runtime. Section 5 covers this in detail.

---

## 2. The training pipeline (`training_notebook.ipynb`)

The notebook has 23 cells (markdown and code interleaved) and is written to run top-to-bottom on Kaggle with a GPU accelerator attached. Cell numbers below are zero-indexed positions in the `.ipynb`, matching what you would see programmatically.

A note on the notebook's provenance: cells 0 and 8 still carry markdown text describing **ResNet-18**, while the code in cell 9 builds **ConvNeXt-Base**. The notebook was evolved in place across the architecture benchmark, and the prose was not updated with the code. The code is authoritative; where the prose disagrees, ignore the prose.

---

### Cell 1 — Environment and device selection

```python
import os, time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

Standard imports, and a device handle that degrades to CPU rather than crashing. The recorded run printed:

```text
Device: cuda
GPU: Tesla T4
```

Every performance number in this project — the ~203 s epochs, the mixed-precision speedup — is a T4 number. The T4 matters specifically because it has tensor cores, which is what makes the AMP decision in cell 11 pay off.

---

### Cell 3 — Dataset discovery

This cell exists because of a real operational problem: the Kaggle dataset's mount path is not stable. Depending on how the dataset is attached, it may appear at `/kaggle/input/intel-image-classification` or nested under a `datasets/<owner>/` wrapper. And internally, the archive double-nests each split as `seg_train/seg_train/<class>/`.

Two helpers solve this at runtime rather than at authoring time.

```python
def locate_base(target_folder='intel-image-classification', search_root='/kaggle/input'):
    for root, dirs, _ in os.walk(search_root):
        if target_folder in dirs:
            return os.path.join(root, target_folder)
    return os.path.join(search_root, 'datasets', target_folder)
```

`locate_base` walks the input tree looking for a directory with the dataset's name, wherever it happens to sit. If the walk finds nothing it falls back to the wrapped path — a guess, but a documented one.

```python
def find_split(base, name):
    candidates = [
        os.path.join(base, name, name),   # seg_train/seg_train
        os.path.join(base, name),         # seg_train
    ]
    for c in candidates:
        if os.path.isdir(c) and any(os.path.isdir(os.path.join(c, d)) for d in os.listdir(c)):
            return c
    raise FileNotFoundError(f'Could not locate split "{name}" under {base}')
```

`find_split` probes the nested layout first, then the flat one. The `any(os.path.isdir(...))` guard is the important part: it does not merely check that the directory exists, it checks that the directory *contains subdirectories*. That is the actual precondition `ImageFolder` needs — a directory of class folders. Checking for existence alone would happily hand `ImageFolder` a directory containing another directory containing the classes, and you would get one class named `seg_train`.

Failing loudly with `FileNotFoundError` is the right call here. A silent fallback to an empty or wrong directory would surface much later as a bewildering training failure.

Recorded output:

```text
Using dynamically resolved BASE path: /kaggle/input/datasets/puneet6060/intel-image-classification
Train dir: .../seg_train/seg_train
Test  dir: .../seg_test/seg_test
Classes  : ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
```

The wrapped path was in fact the one that resolved — so this cell was not defensive programming for its own sake; it was load-bearing.

---

### Cell 5 — Transforms and DataLoaders

```python
IMG_SIZE = 224
BATCH_SIZE = 16
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
```

`IMG_SIZE = 224` is not a free choice. It is the resolution ConvNeXt's ImageNet weights were trained at, and the resolution its downsampling stages are tuned for. Changing it would still *run* — ConvNeXt is fully convolutional with global pooling — but the learned scale of the features would no longer match the input.

The ImageNet mean and standard deviation are equally non-negotiable. The pretrained first-layer filters expect inputs in a specific normalized distribution. Feed them raw `[0, 1]` tensors and the entire feature hierarchy is operating off-distribution.

**Training transform:**

```python
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.TrivialAugmentWide(),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
```

Each stage earns its place:

- **`RandomResizedCrop(224, scale=(0.6, 1.0))`** — samples a random 60–100% area crop and resizes it to 224. The lower bound of 0.6 is aggressive; it forces the network to classify a scene from a partial view, which is a strong regularizer for scene classification specifically (a forest is still a forest from 60% of the frame). The default lower bound is 0.08, which would be far too aggressive here — a 8% crop of a street scene might contain only sky.
- **`RandomHorizontalFlip()`** — free and safe. Natural scenes have no canonical handedness. (Note that a vertical flip would *not* be safe: sky belongs at the top, and glacier/mountain/sea discrimination depends on it.)
- **`TrivialAugmentWide()`** — a tuning-free augmentation policy that, per image, samples one operation from a wide pool (rotation, shear, color, contrast, sharpness, posterize, and so on) at a random magnitude. It replaced hand-tuned rotation and color-jitter, and it is the right kind of lazy: it delivers most of the benefit of a searched policy like RandAugment with zero hyperparameters to tune.

The ordering matters. All three geometric and photometric operations act on the PIL image *before* `ToTensor`, and normalization comes last, on the tensor. Normalizing before augmenting would let a color operation push values outside the distribution the statistics assume.

**Evaluation transform:**

```python
eval_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
```

Fully deterministic — no randomness at evaluation time, so validation numbers are stable across runs and comparable across epochs. The resize-to-256-then-center-crop-224 idiom is the standard ImageNet evaluation protocol: it retains roughly the central 87% of the frame while preserving aspect ratio.

**This exact transform is reproduced in `app.py`.** That duplication is the single most fragile coupling in the codebase — see [section 5](#5-the-checkpoint-contract).

**DataLoaders:**

```python
train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
val_ds   = datasets.ImageFolder(test_dir,  transform=eval_tf)
class_names = train_ds.classes

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
```

`ImageFolder` derives labels from directory names and **sorts them alphabetically**. That sort is the origin of the canonical class order:

```text
0: buildings   1: forest   2: glacier   3: mountain   4: sea   5: street
```

Every other class list in this project — in `app.py`, in `index.html` — is a hand-maintained copy of that ordering. They agree today. Nothing checks that they still agree tomorrow.

`shuffle=True` on train and `False` on validation is correct and deliberate: shuffling training data decorrelates gradient batches, while a fixed validation order makes the metric reproducible.

`num_workers=2` matches Kaggle's typical CPU allocation. `pin_memory=True` allocates page-locked host memory, which enables the faster asynchronous host-to-device transfers that the `non_blocking=True` copies in cell 11 depend on. The two settings only pay off together.

`BATCH_SIZE = 16` is small for a T4. It was presumably chosen to fit ConvNeXt-Base's activations in 16 GB alongside AMP. The cost is throughput and noisier gradients; the benefit is that it fits. This is discussed in the engineering report.

Recorded output:

```text
Train images: 14034 | Val images: 3000
```

Note that the Intel dataset's `seg_test` split is being used as the validation set — the set that early stopping and model selection are driven by. There is no held-out third split. Model selection therefore has some optimistic bias against this set. It is a fair benchmark against other papers using the same convention, but the 95.3% figure is a validation number, not a clean test number.

---

### Cell 7 — Batch inspection

```python
def denorm(t):
    mean = torch.tensor(IMAGENET_MEAN).view(3,1,1)
    std  = torch.tensor(IMAGENET_STD).view(3,1,1)
    return (t*std + mean).clamp(0,1).permute(1,2,0).numpy()
```

Inverts the normalization (`t * std + mean`), clamps back into displayable range, and reorders `CHW → HWC` for matplotlib. Eight augmented training images are then plotted with their labels.

This cell produces no artifact and trains nothing, and it is the most valuable cell in the notebook for catching mistakes early. Looking at the actual tensors the model will consume is how you catch an inverted normalization, a channel-order bug, a label misalignment, or an augmentation so aggressive that a human could no longer classify the result. If a person cannot tell the augmented image is a forest, the network has been handed an unlearnable example.

---

### Cell 9 — Model construction and optimizer

This cell holds the substance of the transfer-learning setup.

```python
ARCH_NAME = 'convnext_base'
EPOCHS = 15

model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.DEFAULT)
```

`ConvNeXt_Base_Weights.DEFAULT` resolves to the best available ImageNet checkpoint torchvision ships (an 82%-top-1 recipe), rather than pinning a specific enum. The recorded run downloaded 338 MB of weights.

**Head surgery:**

```python
in_features = model.classifier[2].in_features   # 1024

model.classifier = nn.Sequential(
    model.classifier[0],   # LayerNorm2d
    model.classifier[1],   # Flatten
    nn.Dropout(p=0.5),     # new
    nn.Linear(in_features, num_classes),   # new: 1024 → 6
)
```

Torchvision's stock ConvNeXt classifier is `LayerNorm2d → Flatten → Linear(1024, 1000)`. The rebuild keeps the first two stages *by reference* — the normalization statistics learned on ImageNet are preserved, not reinitialized — and replaces only the final projection, inserting a `Dropout(0.5)` before it.

Reading `in_features` from `model.classifier[2]` rather than hard-coding `1024` is a small thing that matters: it means the same cell would work unmodified for ConvNeXt-Tiny (768) or Large (1536). During an architecture benchmark, that is exactly the kind of coupling you do not want to hand-edit four times.

The `Dropout(0.5)` is a direct response to the overfitting seen in the ResNet-18 baseline (visible in the committed curves PNG). It is placed on the 1024-dimensional pooled feature vector, immediately before the only randomly initialized layer in the network — the layer most prone to memorizing.

**Loss:**

```python
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```

Label smoothing replaces the one-hot target with a distribution that assigns 0.9 to the true class and spreads 0.1 across the rest. It penalizes overconfidence, which improves calibration and acts as a regularizer.

It also has a consequence that trips people up constantly, so it is worth stating in bold: **label smoothing puts a floor under the loss.** A model that is perfectly correct on every example still cannot drive the smoothed cross-entropy to zero, because the target itself has entropy. The floor here is roughly 0.5. This is why the ConvNeXt run's "best" validation loss of 0.529 is not worse than the ResNet baseline's 0.18 — they are not measured on the same scale. **Compare accuracies across those two runs, never losses.**

**Discriminative learning rates:**

```python
optimizer = optim.AdamW([
    {'params': [p for n, p in model.named_parameters() if not n.startswith('classifier.')], 'lr': 2e-5},
    {'params': model.classifier.parameters(), 'lr': 1e-3},
], weight_decay=1e-2)
```

This is the most important four lines in the training script.

The backbone arrives carrying excellent, general-purpose visual features learned from a million ImageNet images. The head arrives as random noise. These two halves of the network need completely different treatment:

- Apply a large learning rate uniformly, and the first few gradient steps — dominated by the random head's enormous initial error — will tear the pretrained features apart before the head has learned anything worth backpropagating. This failure mode is called catastrophic forgetting, and it is the single most common way a transfer-learning run quietly underperforms.
- Apply a small learning rate uniformly, and the head takes forever to converge, wasting most of the epoch budget.

The fix is a 50× ratio: `2e-5` for the backbone (gently adapt what is already good), `1e-3` for the head (learn fast from scratch). The `not n.startswith('classifier.')` predicate is a clean way to split the parameters by name without maintaining a list.

`AdamW` rather than `Adam` is also deliberate. `AdamW` decouples weight decay from the adaptive gradient scaling; in plain `Adam`, L2 regularization gets divided by the per-parameter gradient magnitude, which makes the effective decay wildly inconsistent across parameters. For a network being regularized this hard, that distinction matters.

**Scheduler:**

```python
scheduler = lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=[2e-5, 1e-3],
    epochs=EPOCHS,
    steps_per_epoch=len(train_loader),
)
```

`OneCycleLR` warms the learning rate up from a low value to `max_lr` over the first ~30% of training, then anneals it down to near zero via cosine decay, while inversely cycling momentum. The warm-up phase protects the pretrained weights from that dangerous first-few-steps window; the annealing phase lets the model settle into a broader, better-generalizing minimum.

`max_lr` is a *list*, one entry per parameter group, preserving the 50× ratio across the entire schedule rather than collapsing both groups to one rate.

One subtlety with real consequences: `OneCycleLR` is constructed with `epochs=EPOCHS` (15) and steps *per batch*, so its schedule is planned over `15 × 878 = 13,170` steps. Early stopping can — and in principle will — terminate training before the schedule completes. In the recorded run the loop ran 7 of 15 epochs, meaning the learning rate never reached its final annealed value; training stopped roughly halfway down the cosine. The model was still improving. This is examined in the engineering report.

Recorded output:

```text
Loaded CONVNEXT_BASE successfully.
Trainable params: 87572614
```

All 87.6 M parameters are trainable — this is full fine-tuning, not feature extraction with a frozen backbone.

---

### Cell 11 — The training loop

**Early stopping:**

```python
class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.001, checkpoint_path=f'{ARCH_NAME}_intel.pth'):
        ...
    def __call__(self, val_loss, model, class_names, img_size):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': class_names,
                'arch': ARCH_NAME,
                'img_size': img_size,
            }, self.checkpoint_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
```

Three design points worth calling out.

*Checkpointing is fused with the stopping criterion.* The same condition that resets the patience counter also writes the checkpoint. That means the file on disk is always the best-validation-loss model seen so far — there is no window in which the stopping logic and the saved weights disagree. Keeping them in one place is what makes the "restore best model" step at the end trustworthy.

*`min_delta=0.001` requires meaningful improvement.* Without it, a validation loss that improves in the fifth decimal place would reset the counter forever and early stopping would never fire. The threshold turns "any improvement" into "improvement worth waiting for."

*The checkpoint carries metadata, not just weights.* `class_names`, `arch`, and `img_size` travel with the tensors. This is the right instinct — a bare `state_dict` is an anonymous bag of tensors, and a year from now nobody will remember whether index 3 meant `mountain` or `sea`. The frustration is that **`app.py` does not read any of that metadata back** (see [section 5](#5-the-checkpoint-contract)). The training side did its job; the serving side left the safety net on the floor.

*Selection is on validation loss, not accuracy.* Loss is the smoother, more sensitive signal — it registers a model becoming less confident about its correct answers before that degradation ever flips a prediction and shows up in accuracy. As a model-selection criterion it generally leads accuracy by an epoch or two.

**Mixed precision:**

```python
use_amp = device.type == 'cuda'
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
```

Automatic Mixed Precision runs most operations in fp16 while keeping a master copy of the weights and the loss-sensitive reductions in fp32. On a T4, whose tensor cores are roughly 8× faster at fp16 matrix multiplies, this is close to a free 2× throughput win, and it roughly halves activation memory — which is what makes ConvNeXt-Base fit at all.

The `GradScaler` exists because fp16 has a narrow dynamic range: small gradients underflow silently to zero. The scaler multiplies the loss by a large factor before `backward()` (pushing gradients up into representable range), then unscales them before the optimizer step. It adapts the factor automatically, backing off when it detects an overflow. Without it, mixed-precision training does not diverge dramatically — it just quietly learns worse, which is far harder to notice.

The `enabled=use_amp` flag makes the whole thing a no-op on CPU rather than an error, so the notebook still runs (slowly) without a GPU.

The recorded run emitted a `FutureWarning`: `torch.cuda.amp.GradScaler` is deprecated in favour of `torch.amp.GradScaler('cuda')`. Cosmetic today, a break in some future release.

**The epoch function:**

```python
def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    running_loss, running_correct, n = 0.0, 0, 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)

            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

        running_loss += loss.item() * x.size(0)
        running_correct += (out.argmax(1) == y).sum().item()
        n += x.size(0)

    return running_loss / n, running_correct / n
```

One function serves both training and validation, parameterized by a single flag. That is the right structure: it makes it structurally impossible for the two paths to compute their metrics differently, which is a classic source of "why is my validation accuracy weirdly higher than my training accuracy" confusion.

The details that matter:

- **`model.train()` vs `model.eval()`** switches dropout off and batch-norm/layer-norm into inference behaviour. Forgetting this is the most common bug in hand-written PyTorch loops, and it produces validation numbers that are subtly, inexplicably wrong.
- **`torch.set_grad_enabled(train)`** — no autograd graph is built during validation, which cuts memory and time.
- **`non_blocking=True`** — asynchronous host-to-device copy, which only actually overlaps with compute because the DataLoader set `pin_memory=True`.
- **`zero_grad(set_to_none=True)`** — sets gradients to `None` rather than zeroing the buffers, skipping a full memory write over 87 M parameters every step.
- **`scaler.scale(loss).backward()` → `scaler.step(optimizer)` → `scaler.update()`** — the mandatory AMP sequence. `scaler.step` internally unscales and skips the update entirely if it detects `inf`/`NaN`.
- **`scheduler.step()` inside the batch loop.** Correct for `OneCycleLR`, which is a per-*step* schedule, not a per-*epoch* one. Calling it once per epoch instead — the habit from `StepLR` — would advance the cycle 878× too slowly and the learning rate would never leave its warm-up phase.
- **`loss.item() * x.size(0)`** then dividing by `n` — a size-weighted mean, correct even when the final batch is short. Averaging the per-batch means would slightly over-weight that last partial batch.

**Recorded run:**

```text
Epoch  1/15 | train loss 1.052 acc 0.743 | val loss 0.627 acc 0.918 | 231s
Epoch  2/15 | train loss 0.637 acc 0.909 | val loss 0.578 acc 0.937 | 204s
Epoch  3/15 | train loss 0.594 acc 0.930 | val loss 0.553 acc 0.944 | 203s
Epoch  4/15 | train loss 0.572 acc 0.935 | val loss 0.547 acc 0.948 | 203s
Epoch  5/15 | train loss 0.558 acc 0.942 | val loss 0.540 acc 0.949 | 203s
Epoch  6/15 | train loss 0.541 acc 0.950 | val loss 0.535 acc 0.949 | 203s
Epoch  7/15 | train loss 0.552 acc 0.952 | val loss 0.529 acc 0.953 | 203s
```

Three things to read out of that table.

First, **91.8% validation accuracy after a single epoch.** That is what transfer learning buys. The backbone already knows what edges, textures, foliage, and sky look like; only the six-way decision boundary is new.

Second, **validation accuracy exceeds training accuracy throughout.** This is not a bug and not a mislabelled column. It is the expected consequence of the setup: training accuracy is measured on heavily augmented images (aggressive crops, `TrivialAugmentWide` distortions) with dropout active, while validation is measured on clean center crops with dropout off. The training task is genuinely harder than the validation task. Seeing this gap is *confirmation the regularization is doing work* — and its complete absence is what should worry you.

Third, **validation loss was still monotonically falling when the run ended.** Early stopping never fired; the loop exited at epoch 7 of 15. This is the most interesting fact in the recorded output, and it is addressed in the engineering report.

**History export and best-model restore:**

```python
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'epoch_times': []}
...
with open(f'/kaggle/working/{ARCH_NAME}_history.json', 'w') as f:
    json.dump(history, f)

checkpoint = torch.load(f'{ARCH_NAME}_intel.pth')
model.load_state_dict(checkpoint['model_state_dict'])
```

Serializing the history to JSON separates the *run record* from the *plot*, so curves can be redrawn or runs compared later without retraining. Tracking `epoch_times` alongside the metrics is a nice touch — cost is a first-class result, not an afterthought.

The final two lines are essential. After the loop, `model` holds the weights from the *last* epoch, which is not necessarily the best one. Reloading the checkpoint restores the best-validation-loss weights, so everything downstream — the confusion matrix, the sample predictions, the exported `.pth` — describes the model that was actually selected. Skipping this step is a subtle and common way to ship a slightly worse model than the one your metrics describe.

---

### Cell 13 — Training curves

Plots training and validation loss side by side with training and validation accuracy, saves to `/kaggle/working/{ARCH_NAME}_training_curves.png` at 300 DPI, and displays.

The output path is built from `ARCH_NAME`, so each benchmarked architecture writes its own file and no run silently overwrites another's evidence. That small decision is why all four benchmark runs survive as separate artifacts — they are collected in [`images/`](images/) as `chart1`–`chart4`.

#### The four preserved runs

This cell is the source of every chart below. Because all four runs share a protocol — same augmentation, same `label_smoothing=0.1`, same optimizer and schedule — they sit on the same ~0.5 loss floor and are directly comparable.

| Chart | Architecture | Epochs | Ended by | Best val loss | Peak val accuracy |
|---|---|---:|---|---:|---:|
| [`chart1.jpeg`](images/chart1.jpeg) | **ConvNeXt-Base** | 11 | Early stopping | ≈0.529 (epoch 8) | **≈95.4%** |
| [`chart2.jpeg`](images/chart2.jpeg) | ConvNeXt-Tiny | 9 | Early stopping | ≈0.535 | ≈94.8% |
| [`chart3.jpeg`](images/chart3.jpeg) | EfficientNet-B0 | 15 | Budget exhausted | ≈0.56 | ≈93.8% |
| [`chart4.jpeg`](images/chart4.jpeg) | ResNet-18 | 15 | Budget exhausted | ≈0.565 | ≈94.2% |

**Chart 1 — ConvNeXt-Base.** The production run.

![ConvNeXt-Base loss and accuracy over 11 epochs](images/chart1.jpeg)

Validation loss falls to ≈0.529 by epoch 8, then reverses upward to ≈0.535 while training loss keeps descending to ≈0.49. That reversal is the overfitting onset the `EarlyStopping` class in cell 11 is built to detect. Patience is 3, so the loop ran three more epochs to distinguish a real trend from noise, then terminated at 11. **The checkpoint written to disk is the epoch-8 model** — the last epoch that improved validation loss — which is exactly the behaviour the fused checkpoint-and-stop design guarantees.

The accuracy panel shows validation above training until they cross near epoch 6. As explained under cell 11, this is expected: training accuracy is measured on augmented images with dropout active, validation on clean center crops with dropout off.

**Chart 2 — ConvNeXt-Tiny.**

![ConvNeXt-Tiny loss and accuracy over 9 epochs](images/chart2.jpeg)

Nearly the same curve shape as Base, landing ~0.5 points lower on accuracy with one third of the parameters. Validation loss turns up at epoch 8 and early stopping fires at 9 — the same mechanism, one epoch sooner. The engineering implication of this near-tie is argued in the [engineering report](ENGINEERING_REPORT.md).

**Chart 3 — EfficientNet-B0.**

![EfficientNet-B0 loss and accuracy over 15 epochs](images/chart3.jpeg)

The only run that is clearly **underfitting** rather than overfitting. Early stopping never fires; the run consumes its full 15-epoch budget with validation loss still slowly falling, and the train/validation gap stays narrow throughout. At 5 M parameters the model is capacity-limited. Recognizing this signature matters: a narrow gap at a low plateau means *more epochs will not help* — you need a bigger model. A widening gap at a high plateau is the opposite problem and calls for regularization.

**Chart 4 — ResNet-18, re-run under the final protocol.**

![ResNet-18 loss and accuracy over 15 epochs](images/chart4.jpeg)

Do not confuse this with [`resnet18_training_curves.png`](resnet18_training_curves.png) in the repository root. **They are different runs of the same architecture, and the difference is the whole point.**

| | Root PNG (early) | Chart 4 (final protocol) |
|---|---|---|
| Label smoothing | No | Yes (`0.1`) |
| Augmentation | Light | `RandomResizedCrop` + `TrivialAugmentWide` |
| Starting loss | ~0.30 | ~1.56 (smoothed scale) |
| Train accuracy, final | ~99% | ~93% |
| Val accuracy, final | ~93.7% | **~94.2%** |
| Train/val gap | Wide and widening | Narrow, converged |

The root PNG shows the model memorizing the training set. Chart 4 shows the same architecture, regularized, generalizing better. That pair of images is the empirical justification for every regularization choice in cells 5 and 9 — and it is why the root PNG is kept in the repository rather than deleted.

---

### Cell 15 — Confusion matrix and classification report

```python
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for x, y in val_loader:
        preds = model(x.to(device)).argmax(1).cpu().numpy()
        all_preds.extend(preds); all_labels.extend(y.numpy())

print(classification_report(all_labels, all_preds, target_names=class_names))
cm = confusion_matrix(all_labels, all_preds)
```

Aggregate accuracy is a single number that hides everything interesting. The per-class precision/recall/F1 breakdown and the confusion matrix are what tell you *how* the model fails.

For this dataset, the failure structure is predictable and worth looking for specifically: **`glacier` ↔ `mountain`** (both are snow-covered rock at altitude, and many images legitimately contain both) and **`buildings` ↔ `street`** (a street photograph is generally a photograph of buildings, distinguished mainly by whether the road surface dominates). Any residual error in a ~95% model on this dataset is heavily concentrated in those two cells. Some of it is not model error at all — it is genuine label ambiguity in the dataset.

`model.eval()` and `torch.no_grad()` are both present and both necessary.

The outputs of this cell were not preserved in the committed notebook, so the exact per-class numbers are not available here.

---

### Cell 17 — Qualitative predictions

Runs the model over eight images from the unlabeled `seg_pred` split, plotting each with its predicted class and confidence.

There are no labels here, so this yields no metric. It is a sanity check — and specifically, a check on the *inference path* rather than the model: `eval_tf` applied to a single PIL image, `unsqueeze(0)` to add the batch dimension, `softmax` over the logits, `argmax` for the class. That is the same sequence `app.py` performs, so this cell is effectively a dry run of the serving code inside the notebook, one step before it gets rewritten in Flask.

Outputs were not preserved in the committed notebook.

---

### Cells 19 and 21 — Checkpoint export

```python
torch.save({
    'model_state_dict': model.state_dict(),
    'class_names': class_names,
    'arch': ARCH_NAME,
    'img_size': IMG_SIZE,
}, f'/kaggle/working/{ARCH_NAME}_intel.pth')
```

The same four-key structure `EarlyStopping` writes. Saving a plain `state_dict` rather than pickling the whole `model` object is the correct choice: a pickled module embeds the class's import path, so it breaks when the code moves or torchvision's internals change. A `state_dict` is just named tensors, and it survives.

Cell 21 lists `/kaggle/working` and emits an `IPython.display.FileLink` for the curves PNG, because Kaggle's file browser sometimes lags behind the filesystem and a direct download link is the reliable escape hatch. Purely an ergonomic convenience for getting artifacts off the platform.

Cell 22 is empty.

---

## 3. The inference server (`app.py`)

Ninety lines. It has one job: rebuild the graph, load the weights, and turn an uploaded image into six numbers.

**Application setup:**

```python
app = Flask(__name__)
CORS(app)

class_names = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
```

`CORS(app)` with no arguments enables permissive cross-origin access from *any* origin. This is what allows `index.html` to be opened straight from disk (`file://`, whose origin is `null`) and still reach `localhost:5000`. It is the right trade for a zero-setup local demo and unacceptable for anything exposed beyond localhost.

The class list is a hand-maintained duplicate of `train_ds.classes` from the notebook. It is correct — the alphabetical order matches — but it is a copy, and the checkpoint that could verify it is right sits unread on disk.

**Architecture reconstruction:**

```python
model = models.convnext_base(weights=None)

for i, module in enumerate(model.classifier):
    if isinstance(module, nn.Linear):
        num_features = module.in_features
        model.classifier[i] = nn.Linear(num_features, len(class_names))
        break
```

`weights=None` skips the ImageNet download — pointless here, since every one of those tensors is about to be overwritten by the checkpoint. It saves 338 MB of network transfer on every server start.

The head replacement is written to be *positionally agnostic*: rather than assuming the `Linear` layer sits at index 2, it scans the `Sequential` for the first `nn.Linear` and swaps that. Different torchvision versions have shuffled the indices inside `ConvNeXt.classifier`, and hard-coding `classifier[2]` is how you get an `IndexError` — or worse, a silent type mismatch — on someone else's machine.

Note the asymmetry with the notebook: the notebook's head is `LayerNorm2d → Flatten → Dropout(0.5) → Linear`, while the server rebuilds `LayerNorm2d → Flatten → Linear` with **no dropout**. This is harmless — dropout is inert under `model.eval()` and holds no parameters — but it does mean the two `Sequential` objects have different lengths and different key indices. Which is precisely why the loader below has to work so hard.

**The weight loader:**

```python
checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint

new_state_dict = {}
local_classifier_keys      = [k for k in model.state_dict().keys() if k.startswith('classifier.')]
checkpoint_classifier_keys = [k for k in state_dict.keys()         if k.startswith('classifier.')]

# 1. copy the backbone verbatim
for k, v in state_dict.items():
    if k.startswith('features.'):
        new_state_dict[k] = v

# 2. shape-match the classifier tensors
for local_key in local_classifier_keys:
    local_tensor = model.state_dict()[local_key]
    suffix = local_key.split('.')[-1]          # 'weight' or 'bias'
    for ckpt_key in checkpoint_classifier_keys:
        if ckpt_key.endswith(suffix):
            ckpt_tensor = state_dict[ckpt_key]
            if ckpt_tensor.shape == local_tensor.shape:
                new_state_dict[local_key] = ckpt_tensor
                break

model.load_state_dict(new_state_dict, strict=False)
```

This is the most intricate code in the project, and it is solving a real problem. Walk through what it does:

`map_location='cpu'` deserializes GPU-saved tensors onto CPU. Without it, loading a checkpoint saved from a T4 on a machine with no CUDA raises immediately. It is what lets the same file serve from a laptop.

The `'model_state_dict' in checkpoint` check accepts either the notebook's wrapped dictionary or a bare `state_dict`, so a checkpoint saved either way works.

The backbone copy (step 1) is unconditional: every `features.*` key transfers verbatim. Those keys are stable across torchvision versions and identical between the two head variants, so there is nothing to negotiate.

The classifier remap (step 2) is where the asymmetry gets handled. The checkpoint's head has keys `classifier.3.weight` / `classifier.3.bias` (index 3, because dropout occupies index 2); the server's head has `classifier.2.weight` / `classifier.2.bias`. A naive `load_state_dict` would report both as missing and both as unexpected, and — with `strict=False` — leave the final layer randomly initialized while reporting no error at all. So the code matches on the key *suffix* (`weight` / `bias`) and confirms the tensor *shapes* agree before copying. It also picks up the `LayerNorm2d` parameters at `classifier.0` the same way.

`strict=False` is then required, because `new_state_dict` deliberately omits nothing but also guarantees nothing — the flag tells PyTorch not to raise on any residual mismatch.

**And that is the cost of this design.** The loader is admirably robust to version drift, and it achieves that robustness by disabling the exact mechanism that would tell you it failed. If you hand it a ConvNeXt-*Tiny* checkpoint, every `features.*` key will mismatch in shape... and `strict=False` swallows it. The print statement still says `Weights loaded successfully!`. The server still returns 200s. The predictions are noise.

There is a `print("ERROR: ...")` if the file is missing entirely — but execution continues straight past it into `model.eval()` and the app serves a randomly initialized network. The engineering report proposes the fix (it is about six lines).

**Transforms:**

```python
img_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
```

Character-for-character equivalent to the notebook's `eval_tf`. It has to be. Any divergence — a different resize, a different crop, a different normalization constant — shifts the input distribution away from what the model was trained on and degrades accuracy silently, with no error anywhere.

The checkpoint contains `img_size`. It is not read. The 224 here is a hard-coded literal that *happens* to match.

**The endpoint:**

```python
@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('file') or request.files.get('image') or list(request.files.values())[0]
    if not file:
        return jsonify({'error': 'No image uploaded'}), 400

    try:
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        tensor = img_transforms(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)

        return jsonify(probs.cpu().tolist())
    except Exception as e:
        return jsonify({'error': str(e)}), 500
```

The file resolver accepts `file`, or `image`, or whatever the first uploaded field happens to be — forgiving of whichever client is calling. It has a defect worth knowing about: if *no* file is uploaded at all, `list(request.files.values())[0]` raises `IndexError` **before** the `if not file` guard can return its 400, and since the raise happens outside the `try`, Flask returns a 500 with an HTML stack trace rather than the intended JSON 400. The guard is unreachable for the case it was written to handle.

`.convert('RGB')` is doing real work: it flattens RGBA PNGs (dropping alpha), expands grayscale to three channels, and normalizes palette images. Without it, a PNG with transparency arrives as a 4-channel tensor and the first convolution fails on the channel mismatch.

`unsqueeze(0)` adds the batch dimension — `[3, 224, 224] → [1, 3, 224, 224]` — because the model always expects a batch, even one of size one.

`torch.no_grad()` disables autograd. `softmax(outputs[0])` takes the single row out of the batch and converts logits into a probability distribution. Note that softmax is applied *here*, at serving time, not inside the model — correct, because `CrossEntropyLoss` expects raw logits during training and applies its own log-softmax internally. Baking softmax into the model would double-apply it.

The response is a bare JSON array. Positional, order-dependent, and matched by the front end's own copy of the class list. Returning `{"mountain": 0.97, ...}` would be self-describing and would let the checkpoint's own `class_names` drive the labels. The current design works, but it makes the ordering an invariant that lives in three files and is checked in none.

The blanket `except Exception` returning `str(e)` is right for a demo (an unreadable image gives a clean 500 rather than a stack trace) and wrong for production (it leaks internal detail to the caller).

**Entry point:**

```python
app.run(host='0.0.0.0', port=5000, debug=False)
```

`host='0.0.0.0'` binds all interfaces — reachable from other machines on the network, which is convenient for demoing from a phone and is an exposure decision that should be made consciously. `debug=False` is correct: `debug=True` would expose a remote code execution console via the Werkzeug debugger.

This is Flask's development server: single-threaded, one request at a time. For any real load it belongs behind Gunicorn or uWSGI.

---

## 4. The front end (`index.html`)

A single file, no build step, no `npm install`, no framework. Tailwind arrives from a CDN, and the whole application is about 160 lines of vanilla JavaScript. For a demo whose purpose is *look, the model works*, this is exactly the right amount of engineering. A React app with a toolchain would have been strictly more work for a strictly worse result.

**Structure.** A two-column grid: the left panel holds the drop zone and image preview, the right holds the results. Both panels are fixed at `h-[500px]` so the layout does not jump between states. Dark slate palette with a sky-blue accent and a radial gradient background.

**Upload handling.** Three input paths converge on one function:

```javascript
dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('drop', (e) => { e.preventDefault(); handleFile(e.dataTransfer.files[0]); });
fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));
```

Clicking the zone proxies to the hidden `<input type="file">`; drag-and-drop and the file picker both hand off to `handleFile`. The `dragover` and `dragleave` handlers toggle a `.dragover` class for visual feedback — a small thing that makes a drop target feel real, and its absence makes users wonder whether the page is broken.

`handleFile` guards on `file.type.startsWith('image/')` and renders the preview with a `FileReader` data URL, which displays the image locally without a round trip to the server.

**Prediction call:**

```javascript
const formData = new FormData();
formData.append('file', selectedFile);

const response = await fetch('http://localhost:5000/predict', {
    method: 'POST',
    body: formData
});
```

`FormData` produces the multipart encoding the Flask handler expects, and the `'file'` key matches the backend's first-choice lookup. The `fetch` URL is hard-coded to `localhost:5000` — fine for a local demo, and the first thing that must change for any deployment.

The `try / catch / finally` around it is disciplined: errors surface to the user via `alert` and the UI resets, and the `finally` block re-enables the button on *every* path. Without that `finally`, a single failed prediction would leave the button permanently disabled and the user with a dead page.

**Rendering:**

```javascript
const results = classes.map((className, index) => ({
    name: className,
    prob: probs[index]
})).sort((a, b) => b.prob - a.prob);
```

Here is the coupling made concrete: the front end zips the API's positional array against its own hard-coded `classes` array. **If those two orderings ever diverge, the UI mislabels every prediction — confidently, and with no error anywhere in the stack.** Nothing in the code would catch it. This is the third copy of the class list (notebook, `app.py`, `index.html`), and it is the one where a mistake would be least visible.

After sorting descending by probability, the top class is displayed prominently and every class gets a bar. The bars are injected at `width: 0%` with the true value stashed in a `data-target` attribute, then a `setTimeout(..., 50)` writes the real widths — which lets the browser paint the zero-width state first so the CSS `transition-all duration-1000` has something to animate *from*. Set the width immediately and there is no transition to see. It is a small trick, and it is the difference between bars that grow and bars that simply appear.

---

## 5. The checkpoint contract

Everything in this system hinges on one file, and the agreement governing that file is entirely implicit. It is worth writing down explicitly, because it is where a future change will break things.

**What the checkpoint contains:**

```python
{
    'model_state_dict': OrderedDict[str, Tensor],   # the weights
    'class_names':      ['buildings', ..., 'street'],  # the label order
    'arch':             'convnext_base',            # the architecture
    'img_size':         224,                        # the input resolution
}
```

**What `app.py` actually reads:** `model_state_dict`. Only that.

The other three keys — the ones that exist precisely to make the checkpoint self-describing — are ignored. In their place, `app.py` hard-codes:

| Contract term | Stored in checkpoint | What `app.py` does |
|---|---|---|
| Class names and order | `class_names` | Hard-codes an identical list |
| Architecture | `arch` | Hard-codes `models.convnext_base(...)` |
| Input resolution | `img_size` | Hard-codes `CenterCrop(224)` |
| Preprocessing | *not stored* | Hard-codes the ImageNet transform |

Today all four agree. The risk is not that the code is wrong now — it is that **three independent copies of the same truth exist, and nothing reconciles them.** Retrain at 256×256 and the server will happily center-crop to 224 and lose accuracy with no error. Reorder the class list and the UI will confidently mislabel every prediction. Swap in a ConvNeXt-Tiny checkpoint and `strict=False` will swallow the shape mismatches whole.

The fix is small and mechanical, and it is spelled out in the engineering report: read the metadata that the training code already took the trouble to save, and fail loudly when it disagrees.

---

## 6. Data flow, end to end

**Training:**

```text
JPEG on disk
  → ImageFolder (label from directory name, alphabetical index)
  → RandomResizedCrop(224, 0.6–1.0) → HFlip → TrivialAugmentWide
  → ToTensor  [3,224,224], float32 in [0,1]
  → Normalize (ImageNet mean/std)
  → DataLoader batch  [16,3,224,224]  → pinned → GPU (non_blocking)
  → autocast(fp16) → ConvNeXt-Base → logits [16,6]
  → CrossEntropyLoss(label_smoothing=0.1)
  → GradScaler.scale → backward → step → OneCycleLR.step
  → (per epoch) validate → EarlyStopping → checkpoint on improvement
```

**Inference:**

```text
Browser: File object
  → FormData('file')  → multipart POST → localhost:5000/predict
  → Flask: request.files → bytes
  → PIL.Image.open → .convert('RGB')
  → Resize(256) → CenterCrop(224) → ToTensor → Normalize
  → unsqueeze(0)  [1,3,224,224]
  → no_grad → ConvNeXt-Base (eval) → logits [1,6]
  → softmax → [6] floats
  → JSON array → browser
  → zip with hard-coded class list → sort desc → render
```

The two preprocessing chains must remain identical from `Resize` onward. They currently are, by hand, in two files.

---

## 7. Parameter reference

| Parameter | Value | Where | Why this value |
|---|---|---|---|
| `IMG_SIZE` | 224 | notebook, `app.py` | ConvNeXt's ImageNet pretraining resolution |
| `BATCH_SIZE` | 16 | notebook | Fits ConvNeXt-Base activations in T4 memory with AMP |
| `EPOCHS` | 15 | notebook | Budget ceiling; early stopping was expected to cut it short |
| Backbone LR | 2e-5 | notebook | Gentle adaptation; avoids catastrophic forgetting |
| Head LR | 1e-3 | notebook | 50× backbone; the head is random and must learn fast |
| `weight_decay` | 1e-2 | notebook | AdamW default-ish; L2 regularization |
| `label_smoothing` | 0.1 | notebook | Calibration + regularization. **Puts a ~0.5 floor under the loss** |
| `Dropout` | 0.5 | notebook | Response to ResNet-18 baseline overfitting |
| `RandomResizedCrop` scale | (0.6, 1.0) | notebook | Aggressive but scene-appropriate; default 0.08 would be too destructive |
| Early stop `patience` | 3 | notebook | Three epochs without improvement before quitting |
| Early stop `min_delta` | 0.001 | notebook | Improvement must be meaningful, not float noise |
| `num_workers` | 2 | notebook | Matches Kaggle's CPU allocation |
| `pin_memory` | True | notebook | Enables the `non_blocking=True` async transfers |
| ImageNet mean | [0.485, 0.456, 0.406] | notebook, `app.py` | Required by the pretrained weights |
| ImageNet std | [0.229, 0.224, 0.225] | notebook, `app.py` | Required by the pretrained weights |
| API port | 5000 | `app.py`, `index.html` | Flask default; hard-coded on both sides |
| API host | 0.0.0.0 | `app.py` | Binds all interfaces — reachable from the LAN |

---

## 8. Operational runbook

**The server starts but every prediction looks random.**
Check the startup log. If it says `ERROR: Checkpoint file 'convnext_base_intel.pth' not found!`, the app is serving a randomly initialized network — it does not exit on this condition. Supply the checkpoint. If the log says `Weights loaded successfully!` and predictions are *still* random, suspect an architecture mismatch that `strict=False` swallowed: confirm the checkpoint was trained on `convnext_base` and not another variant.

**The browser shows "Failed to get prediction from backend".**
Open the developer console. A CORS error means `flask_cors` is not installed or `CORS(app)` did not run. `ERR_CONNECTION_REFUSED` means the Flask process is not running or is on a different port. A 500 with a JSON error body means the image failed to decode — check the format.

**Every prediction is confidently the wrong class.**
Suspect a class-order mismatch between `app.py`'s `class_names`, `index.html`'s `classes`, and the checkpoint's stored `class_names`. All three must be alphabetical: `buildings, forest, glacier, mountain, sea, street`. Load the checkpoint in a Python shell and print `checkpoint['class_names']` to see the ground truth.

**Accuracy in the browser is much worse than the notebook's 95%.**
The preprocessing chains have diverged. `app.py`'s `img_transforms` must exactly match the notebook's `eval_tf`: `Resize(256)`, `CenterCrop(224)`, `ToTensor`, `Normalize` with the ImageNet constants, in that order.

**Training crashes with CUDA out-of-memory.**
Lower `BATCH_SIZE` (it is already only 16), or drop to `convnext_tiny`, which the benchmark showed reaches 94.9% at roughly a quarter of the cost.

**`torch.cuda.amp.GradScaler` deprecation warning.**
Cosmetic today. The modern spelling is `torch.amp.GradScaler('cuda', ...)`.

**The root-level training curves PNG does not match the ConvNeXt run.**
It is not supposed to. `resnet18_training_curves.png` is the *pre-regularization* ResNet-18 baseline, kept as the overfitting evidence that motivated the regularization stack. The ConvNeXt-Base curves are [`images/chart1.jpeg`](images/chart1.jpeg), and all four benchmarked architectures are preserved as `chart1`–`chart4` — see [Cell 13](#cell-13--training-curves).

**The notebook's saved output shows 7 epochs, but the charts show 11.**
The committed notebook holds a truncated re-run. The deployed checkpoint comes from the 11-epoch run in `chart1.jpeg`, where early stopping fired after validation loss turned upward at epoch 8. Re-export the notebook from the full run so the two artifacts agree.
