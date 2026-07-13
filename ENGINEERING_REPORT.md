# Engineering Report — Intel Image Classification

**System:** Six-class natural-scene classifier (ConvNeXt-Base) with a local inference stack
**Author of record:** Ahmed Hassan
**Report date:** 13 July 2026
**Status:** Working prototype. Model quality is solid; the serving layer is a demo and should not be mistaken for a production service.

---

## Executive summary

The project does the hard part well and the easy part carelessly.

The training pipeline is genuinely well-engineered. Discriminative learning rates, a one-cycle schedule, mixed precision, label smoothing, an augmentation policy matched to the domain, early stopping fused with checkpointing, and best-model restoration — these are the practices that separate a model that works from a model that happens to score well once. The result is **95.3% validation accuracy at seven epochs**, on a 3,000-image validation set, reached in about 25 minutes on a Tesla T4. That is a good model, produced efficiently.

The serving layer, by contrast, has two defects that would be blocking in any environment where someone else depends on the output. **A missing checkpoint does not stop the server** — it prints an error and then serves confident predictions from a randomly initialized network. And **`load_state_dict(..., strict=False)` guarantees that a wrong checkpoint loads silently**, which converts the most likely deployment mistake into an invisible one. Both are cheap to fix. Both are exactly the kind of thing that is trivially cheap now and expensive after someone has trusted a wrong answer.

The experimental evidence is unusually complete. **All four benchmarked architectures have their training curves preserved** ([charts 1–4](#what-the-preserved-curves-add)), including the losing runs — which most people discard, and which is what makes a benchmark auditable at all. Better still, the ResNet-18 baseline exists in *two* versions, before and after the regularization stack was introduced. That matched pair is the strongest artifact in the project: it turns "we added dropout and label smoothing" from an assertion into a demonstration.

There is one documentation-integrity issue worth naming plainly. **The committed notebook's saved output is from a truncated 7-epoch re-run, not from the 11-epoch run that produced the deployed model.** The charts show the real run: early stopping fired correctly at epoch 11 after validation loss turned upward at epoch 8. Nothing is being oversold — the documented numbers were right all along. But for a while the only evidence *in the repository* contradicted them, and a careful reader working from that evidence would have reached a confidently wrong conclusion. That is a more expensive failure than it looks, and section 4 draws out why.

My recommendation: **the model is ready; the serving code needs about half a day of hardening before anyone else uses it.** The specific work is enumerated in [section 7](#7-what-i-would-do-next).

---

## Contents

1. [The problem and the constraints](#1-the-problem-and-the-constraints)
2. [Architecture selection: how the benchmark should be read](#2-architecture-selection-how-the-benchmark-should-be-read)
3. [The training design, decision by decision](#3-the-training-design-decision-by-decision)
4. [Reading the training run](#4-reading-the-training-run)
5. [The serving layer: an honest assessment](#5-the-serving-layer-an-honest-assessment)
6. [Risk register](#6-risk-register)
7. [What I would do next](#7-what-i-would-do-next)
8. [What this project got right](#8-what-this-project-got-right)

---

## 1. The problem and the constraints

Classify a natural-scene photograph into one of six categories: buildings, forest, glacier, mountain, sea, street. Roughly 14,000 labelled training images, 3,000 for validation, and an unlabelled prediction set.

The constraints shape everything downstream, so they are worth stating:

- **A single T4 GPU on a session-limited platform.** Kaggle sessions expire. This is not an environment where you launch a 100-epoch run and check back tomorrow. It rewards convergence speed, and it is the reason transfer learning is not merely a good idea here but the only sane approach.
- **A dataset that is small by deep-learning standards.** 14,000 images across six classes — about 2,300 per class — is nowhere near enough to train an 87 M-parameter network from scratch. Any such attempt would memorize the training set and generalize badly.
- **The deliverable is a demo, not a service.** The output is a local web page someone can drag an image onto. That framing justifies a great deal of simplification, and it is important to say so explicitly, because it is also the framing under which the serving-layer weaknesses become acceptable — *provided they are documented and provided nobody quietly promotes this to production without revisiting them.*

Given those constraints, the strategy — fine-tune a strong ImageNet backbone, regularize hard, stop early — is not just defensible. It is the obviously correct one.

---

## 2. Architecture selection: how the benchmark should be read

Four backbones were benchmarked under an identical protocol:

| Architecture | Val accuracy | Params | Read |
|---|---:|---:|---|
| ResNet-18 | 94.2% | 11 M | Baseline. Fast, and it overfit. |
| EfficientNet-B0 | 93.8% | 5 M | Cheapest. Lost to the baseline. |
| ConvNeXt-Tiny | 94.9% | 29 M | **The most interesting result in the table.** |
| **ConvNeXt-Base** | **95.4%** | **88 M** | Selected. |

Running a real benchmark before committing was the right call, and it is a discipline many skip — they reach for the biggest model, get a good number, and never learn what it cost them. But I want to push back on how the result was *used*, because the table is telling a story that the conclusion ignores.

**ConvNeXt-Base beats ConvNeXt-Tiny by 0.5 percentage points for 3× the parameters.** That is fifteen validation images out of three thousand. Meanwhile Tiny would train roughly four times faster, serve several times faster on CPU, and produce a ~110 MB checkpoint instead of one that is ~350 MB — which, incidentally, is the entire reason the weights cannot be committed to GitHub and the whole distribution story for this project is "download it from somewhere else."

Is 0.5 points worth all of that? On a scene classifier with no stated accuracy requirement, and where the deployment target is a local CPU demo — **almost certainly not.** If someone handed me this benchmark in review, my note would be: *you chose the top row of the table, but the table is telling you the second row is the better engineering decision.*

I want to be careful to be fair here: 0.5 points is also within the noise band you would expect from an unseeded run on a 3,000-image validation set. Roughly speaking, the standard error on a 95% accuracy estimate at n=3000 is about 0.4 points. **The Base-vs-Tiny gap is not statistically distinguishable from zero.** That does not make the choice *wrong* — Base is a real model and it is performing fine — but it does mean the benchmark, as run, cannot actually justify the choice it was used to justify. Three seeds per architecture, and a comparison of the mean and spread, would have settled it. That is maybe an extra hour of GPU time, and it is the difference between a benchmark that ranks and a benchmark that *decides*.

### What the preserved curves add

All four runs' training curves survive, which is a real credit to the process — a benchmark whose losing runs were discarded is a benchmark nobody can audit. Here they are, and they do more than confirm the ranking.

| Chart | Model | Epochs | Ended by | Val accuracy |
|---|---|---:|---|---:|
| [1](images/chart1.jpeg) | **ConvNeXt-Base** | 11 | Early stopping | **≈95.4%** |
| [2](images/chart2.jpeg) | ConvNeXt-Tiny | 9 | Early stopping | ≈94.8% |
| [3](images/chart3.jpeg) | EfficientNet-B0 | 15 | Budget exhausted | ≈93.8% |
| [4](images/chart4.jpeg) | ResNet-18 | 15 | Budget exhausted | ≈94.2% |

**The stopping reason is the most informative column in that table, and it is free.** The two ConvNeXt models stopped early because they were strong enough to *start overfitting inside the budget* — validation loss turned upward and early stopping caught it. The two smaller models exhausted the full 15 epochs because they never got there. That single fact partitions the four models by which side of the capacity/regularization trade-off they sit on, and it takes one glance at the charts to read.

[EfficientNet-B0](images/chart3.jpeg) is the clearest case. Its train and validation curves stay narrow and converged, and it plateaus *below* every other model with validation loss still gently falling at epoch 15. That is **underfitting**, not overfitting, and the distinction is operationally important: a narrow gap at a low plateau means more epochs and more regularization will do nothing. You need a bigger model. Reading that curve as "needs more training" would waste a day.

And [ConvNeXt-Tiny's curve](images/chart2.jpeg) sharpens the argument above rather than softening it. Tiny reaches ~94.5% by **epoch 3** and flattens. Its trajectory is close to superimposable on Base's. The two models learned essentially the same function; one of them just took 3× the parameters and 4× the compute to do it. **The curves make the near-tie visual, and they make the Base-over-Tiny decision harder to defend, not easier.**

---

## 3. The training design, decision by decision

### Discriminative learning rates — the decision that matters most

```python
optimizer = optim.AdamW([
    {'params': backbone_params,           'lr': 2e-5},
    {'params': model.classifier.parameters(), 'lr': 1e-3},
], weight_decay=1e-2)
```

If I could keep only one line of this training script, it would be this one.

A fine-tuned network is two very different objects wearing one name. The backbone is a mature, highly-tuned feature extractor carrying a million images' worth of prior knowledge. The head is random noise. Training them at the same learning rate is a category error, and it fails in one of two directions depending on which rate you pick:

- **Too high, uniformly:** the random head's enormous early gradients propagate back through the whole network and shred the pretrained features before the head has learned anything worth propagating. This is catastrophic forgetting, and its signature is a model that trains "fine" and lands three or four points below where it should have — the most expensive kind of failure, because nothing looks broken.
- **Too low, uniformly:** the head converges glacially, and a session-limited GPU budget gets spent waiting for a `Linear` layer to find its feet.

The 50× ratio resolves both. And its effectiveness is visible in the run: **91.8% validation accuracy after epoch one.** The head found a good decision boundary almost immediately, and the backbone was never damaged in the process. That number is the receipt for this decision.

The choice of `AdamW` over `Adam` is a smaller point but a correct one: `AdamW` decouples weight decay from the adaptive gradient scaling, so the regularization strength does not get silently divided by each parameter's gradient magnitude. For a network being regularized this deliberately, that matters.

### The regularization stack, and reading it as a response to evidence

Four regularizers operate simultaneously: `RandomResizedCrop(scale=(0.6, 1.0))`, `TrivialAugmentWide`, `Dropout(0.5)`, and `label_smoothing=0.1`.

That is a lot of regularization to apply at once, and stacked blindly it would be a red flag — a novice's shotgun. It was not stacked blindly, and the repository contains the receipt: **a matched before/after pair of the same architecture.**

| | [`resnet18_training_curves.png`](resnet18_training_curves.png) — before | [Chart 4](images/chart4.jpeg) — after |
|---|---|---|
| Label smoothing | None | `0.1` |
| Augmentation | Light | `RandomResizedCrop(0.6–1.0)` + `TrivialAugmentWide` |
| Final train accuracy | **~99%** | ~93% |
| Final val accuracy | ~93.7% | **~94.2%** |
| Train/val gap | Wide, and still widening | Narrow, converged |
| Val loss trend | **Rising after epoch 4** | Falling to the end |

The "before" run is textbook overfitting: training loss collapses to 0.03, training accuracy runs away to 99%, and validation *degrades* while it does. The "after" run is the identical architecture under the final protocol — the runaway gap is gone, the curves converge and track together, and validation accuracy is half a point better.

**This is not cargo-culting. It is a diagnosis, a treatment, and a measured outcome, all preserved.** Being able to point at two curves and say "this is why that parameter is there" is the difference between an engineer who applies best practices and one who *earns* them. If I were reviewing this project and could keep only one artifact, it would be this pair.

The augmentation choices are well matched to the domain, too, which is the sort of thing that is easy to get wrong. `RandomHorizontalFlip` is safe here because scenes have no canonical handedness — but a *vertical* flip would be actively harmful, because sky belongs at the top and the glacier/mountain/sea distinction leans on that. Somebody thought about this. The 0.6 lower bound on the crop scale is aggressive relative to torchvision's 0.08 default, and it is right to be: a forest is still recognizably a forest from 60% of the frame, but an 8% crop of a street scene might be nothing but sky. Domain-appropriate, not default-appropriate.

`TrivialAugmentWide` deserves specific praise as an engineering choice: it delivers most of the benefit of a searched augmentation policy with **zero hyperparameters to tune**. On a constrained GPU budget, choosing the tuning-free option that is 95% as good is not laziness — it is spending your search budget where it actually pays.

### Label smoothing, and the trap it sets

`label_smoothing=0.1` improves calibration and regularizes. It also **places a floor of roughly 0.5 under the loss** — a perfect classifier cannot drive the smoothed cross-entropy to zero, because the target distribution itself has entropy.

This is worth flagging loudly because it sets a trap that this very project walked into. The ConvNeXt run's best validation loss is **0.529**; the ResNet baseline's is **~0.18**. Read naively, the "better" model has three times the loss. Those two numbers are not on the same scale and comparing them is meaningless. **Across these runs, compare accuracy and only accuracy.** The original README reported the 0.5304 loss as a headline metric, which is exactly the kind of number that gets misread by a reader who does not know the loss function changed between runs.

### Mixed precision

AMP on a T4 is close to a free 2× throughput win — the tensor cores are roughly 8× faster at fp16 matrix multiplies — and it roughly halves activation memory, which is a large part of why ConvNeXt-Base fits at all. The `GradScaler` is used correctly (scale → backward → step → update), which matters more than it looks: fp16 has a narrow dynamic range, small gradients underflow silently to zero, and a missing scaler does not blow up dramatically — it just quietly learns worse. That is the worst kind of bug.

The `enabled=use_amp` guard degrades gracefully to CPU. The deprecated `torch.cuda.amp.GradScaler` spelling should be updated to `torch.amp.GradScaler('cuda')`, but that is cosmetic.

### Early stopping fused with checkpointing

The `EarlyStopping` class writes the checkpoint in the same branch that resets the patience counter. This is a small structural decision with a large payoff: **the file on disk is always the best model seen so far, by construction.** There is no window in which the stopping logic and the saved weights can disagree. Anyone who has debugged a training script where the "best model" and the "saved model" drifted apart will recognize why this is worth the discipline.

`min_delta=0.001` prevents float noise in the fifth decimal from resetting the counter forever. Selecting on validation *loss* rather than accuracy is also right — loss is the smoother, more sensitive signal, registering degradation before it is severe enough to flip a prediction.

And critically, after the loop:

```python
checkpoint = torch.load(f'{ARCH_NAME}_intel.pth')
model.load_state_dict(checkpoint['model_state_dict'])
```

The best weights are restored before any downstream evaluation or export. Without this, `model` still holds the *last* epoch's weights, and you evaluate — and ship — a model that is not the one your metrics describe. It is a two-line step, it is skipped constantly, and skipping it is a silent quality regression.

### What the checkpoint carries

```python
torch.save({
    'model_state_dict': ..., 'class_names': ..., 'arch': ..., 'img_size': ...,
}, path)
```

Saving the class names, the architecture, and the input resolution alongside the tensors is precisely the right instinct. A bare `state_dict` is an anonymous bag of numbers; six months later nobody remembers whether index 3 was `mountain` or `sea`. This checkpoint is self-describing.

Which makes it genuinely frustrating that **`app.py` reads none of it.** The training side built the safety net. The serving side stepped around it. That is the subject of section 5.

---

## 4. Reading the training run

![ConvNeXt-Base: 11 epochs, validation loss bottoming at epoch 8 then reversing](images/chart1.jpeg)

```text
Epoch  1/15 | train loss 1.052 acc 0.743 | val loss 0.627 acc 0.918 | 231s
Epoch  2/15 | train loss 0.637 acc 0.909 | val loss 0.578 acc 0.937 | 204s
Epoch  3/15 | train loss 0.594 acc 0.930 | val loss 0.553 acc 0.944 | 203s
Epoch  4/15 | train loss 0.572 acc 0.935 | val loss 0.547 acc 0.948 | 203s
Epoch  5/15 | train loss 0.558 acc 0.942 | val loss 0.540 acc 0.949 | 203s
Epoch  6/15 | train loss 0.541 acc 0.950 | val loss 0.535 acc 0.949 | 203s
Epoch  7/15 | train loss 0.552 acc 0.952 | val loss 0.529 acc 0.953 | 203s
   ...        (the notebook's saved output ends here; the real run continued to 11)
```

**91.8% after one epoch.** The value of transfer learning, in a single number. The backbone already knew what foliage, water, masonry, and sky look like; only the six-way boundary was new.

**Validation accuracy exceeds training accuracy until roughly epoch 6, where the curves cross.** This looks alarming and is not. Training accuracy is measured on heavily augmented images — 60% crops, `TrivialAugmentWide` distortions — with dropout active. Validation is measured on clean center crops with dropout off. **The training task is genuinely harder than the validation task.** The inverted gap is confirmation that the regularization is doing real work; its *absence* is what should worry you, because it would mean the augmentation is too weak to matter.

**Validation loss bottoms at ≈0.529 around epoch 8, then reverses.** Training loss keeps descending to ≈0.49 while validation loss drifts back up to ≈0.535. That divergence is the overfitting onset, `EarlyStopping` counted three epochs of no improvement, and the run terminated at 11 with the epoch-8 weights safely on disk. The mechanism did exactly its job.

### The 7-epoch output is a truncated re-run — the real run went to 11

The committed notebook shows 7 epochs with early stopping never firing, which initially looked like an unexplained truncation. **The preserved training curves settle it.** [Chart 1](images/chart1.jpeg) shows the ConvNeXt-Base run going the full **11 epochs**, with validation loss bottoming at ≈0.529 around epoch 8, reversing upward to ≈0.535, and early stopping firing after the three-epoch patience window elapsed.

That is the run that produced the deployed checkpoint, and it matches the original README's claim (11 epochs, 0.5304, 95.4%) exactly. The notebook's saved output is a *different, truncated execution* of the same configuration — a re-run that was interrupted and then committed. The mechanism worked precisely as designed; the notebook artifact simply does not show it.

**This is worth pausing on, because the lesson generalizes past this bug.** For a while, the only evidence in the repository contradicted the documented result, and the reasonable conclusion from that evidence — that the run was cut short and left accuracy on the table — was *wrong*. The model was fine. The artifact was stale. An hour of analysis went into explaining a phenomenon that never happened.

Committing a stale or partial artifact is not a cosmetic problem. It actively manufactures false findings, and it costs reviewer time in the most expensive way possible: by making a careful reader distrust a correct result. **The fix is procedural, not technical — re-export the notebook from the run that actually shipped the model, every time.** An artifact that disagrees with the model is worse than no artifact at all.

The related hazard I flagged is nonetheless real, and the charts confirm it is live: `OneCycleLR` is planned over `EPOCHS = 15`, and early stopping terminated this run at 11. **The learning-rate schedule never completed its cosine annealing.** One-cycle's premise is that the annealing tail is where the model settles into a broad, flat minimum; this model was stopped before the tail finished. The same is true of ConvNeXt-Tiny, halted at 9 of 15.

`OneCycleLR` and early stopping are in structural tension — one assumes a fixed horizon, the other truncates it — and nothing in the code notices when they collide. In this case early stopping made the right call (validation loss really had turned), so the truncation was correct. But it is worth logging a warning whenever a one-cycle run ends before its schedule does, because the *next* time the two disagree, you want to know.

### The cost side

~203 seconds per epoch on a T4; roughly 25 minutes for the full seven-epoch run. Tracking `epoch_times` in the history dictionary alongside the loss and accuracy is a small habit that reflects a mature instinct: **cost is a result, not an afterthought.** It is what lets you say "ConvNeXt-Tiny would have been four times cheaper" with a number instead of a shrug.

### A methodological caveat

The Intel dataset's `seg_test` split is being used as the *validation* set — the set that drives early stopping and model selection. There is no held-out third split. Model selection therefore carries some optimistic bias against this data.

This is the standard convention on this dataset, so the 95.3% remains comparable to other published results, and I am not going to pretend it invalidates anything. But it does mean the number is a **validation** figure, not a clean **test** figure. For an honest generalization estimate you would carve a third split out of the training data and touch it exactly once, at the end. In a report I would always want that distinction made rather than blurred, because the moment someone quotes "95.3% test accuracy" they have said something the experiment did not establish.

---

## 5. The serving layer: an honest assessment

`app.py` is 90 lines and does one job. Within its scope it makes several genuinely good decisions — and it has two defects that I would block a merge over.

### What it gets right

**`map_location='cpu'`.** Deserializes GPU-saved tensors onto CPU. Without it, a checkpoint trained on a T4 cannot even be loaded on a machine with no CUDA. One argument, and it is what makes the model portable off the training box.

**`weights=None` when building the architecture.** Skips a 338 MB ImageNet download on every server start, for weights that are about to be entirely overwritten. Obvious once said, and routinely missed.

**Positionally-agnostic head replacement.** Scanning the `Sequential` for the first `nn.Linear` rather than hard-coding `classifier[2]` is defensive in the good sense — torchvision has shuffled those indices across versions, and hard-coding an index is how you get an `IndexError` on someone else's machine.

**`.convert('RGB')`.** Flattens RGBA, expands grayscale, normalizes palette images. Skip it and a transparent PNG arrives as a 4-channel tensor and dies in the first convolution. It is one method call and it eliminates an entire class of user-reported bug.

**Softmax at serving time, not in the model.** Correct: `CrossEntropyLoss` expects raw logits and applies its own log-softmax internally. Baking softmax into the forward pass would double-apply it — a subtle bug that produces plausible-looking, badly-calibrated numbers.

**`debug=False`.** `debug=True` on a `0.0.0.0` bind exposes the Werkzeug debugger console — remote code execution to anyone on the network. The fact that this is set correctly is not nothing.

### Defect 1 — the server does not stop when the model is missing

```python
if os.path.exists(checkpoint_path):
    ...
    print("Weights loaded successfully!")
else:
    print(f"ERROR: Checkpoint file '{checkpoint_path}' not found!")

model.eval()   # <-- execution continues here regardless
```

The `else` branch prints and **falls through**. The application then calls `model.eval()` on a randomly initialized ConvNeXt-Base, starts Flask, and begins answering requests. Every response is a well-formed HTTP 200 containing six floats that sum to 1.0 and mean absolutely nothing.

This is the failure mode I care most about, and the reason is not that it is hard to notice — it is that **it is hard to notice *in the right way*.** The system does not degrade; it lies. There is no exception, no 500, no malformed response. The UI renders a confident bar chart. A demo could be given, and a conclusion drawn, on the output of an untrained network. The only signal is a `print` on a console the user may well have scrolled past, and which the front end never sees.

A server that cannot do its job should refuse to start. This is a two-line fix:

```python
if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(
        f"Checkpoint '{checkpoint_path}' not found. The server cannot serve "
        f"predictions without trained weights. See the README."
    )
```

**Fail fast, and fail loudly.** A crash at startup is a good outcome; a confident wrong answer is not.

### Defect 2 — `strict=False` guarantees a wrong checkpoint loads silently

```python
model.load_state_dict(new_state_dict, strict=False)
```

The loader is, in fairness, solving a real problem well. The notebook's head is `LayerNorm2d → Flatten → Dropout → Linear` (so the `Linear` lives at `classifier.3`), while the server rebuilds `LayerNorm2d → Flatten → Linear` (`classifier.2`). A naive `load_state_dict` would report both keys as missing *and* unexpected. So the code copies `features.*` verbatim and remaps the classifier tensors by matching on key suffix (`weight`/`bias`) and confirming the shapes agree. That is thoughtful, version-tolerant work.

But `strict=False` is a blunt instrument, and here it is pointed at the wrong target. It does not merely tolerate the *known* head-index difference — it suppresses **every** key mismatch, including the ones that mean disaster.

Concretely: hand this loader a ConvNeXt-**Tiny** checkpoint. Every `features.*` tensor mismatches in shape. `strict=False` swallows all of it. The code prints `Weights loaded successfully!` The server returns 200s. **The predictions are noise, and nothing anywhere says so.**

The right shape is to be strict about what you loaded, and explicit about what you chose to skip:

```python
result = model.load_state_dict(new_state_dict, strict=False)

# The head keys are expected to differ (dropout shifts the index); nothing else is.
unexpected_missing = [k for k in result.missing_keys if not k.startswith('classifier.')]
if unexpected_missing:
    raise RuntimeError(
        f"Checkpoint is incompatible with this architecture. "
        f"{len(unexpected_missing)} backbone weights failed to load, e.g. {unexpected_missing[:3]}. "
        f"Was this checkpoint trained on a different model?"
    )
```

`load_state_dict` already returns the `missing_keys` and `unexpected_keys` you need. The information is right there. The current code throws it away.

### Defect 3 — the class order lives in three files and is checked in none

The canonical ordering is established exactly once, by `ImageFolder`, which sorts directory names alphabetically: `buildings, forest, glacier, mountain, sea, street`. It is then hand-copied into `app.py` and hand-copied again into `index.html`, and the API returns a bare positional array that the front end zips against its own copy.

They agree today. Nothing enforces that they agree tomorrow.

The consequence of a divergence is the worst kind: **every prediction is confidently mislabelled, and no error is raised anywhere in the stack.** A forest is reported as a glacier with 97% confidence, and the system is behaving exactly as written.

The maddening part is that the checkpoint already contains `class_names`. The training code took the trouble to save it. The fix is to read it:

```python
class_names = checkpoint['class_names']   # single source of truth
```

and to return a self-describing response so the front end does not need its own copy at all:

```python
return jsonify({
    "predictions": [
        {"label": name, "probability": p}
        for name, p in zip(class_names, probs.tolist())
    ]
})
```

Three copies collapse to one. An entire category of silent, confident, invisible failure is designed out rather than defended against.

### Defect 4 — an unreachable guard

```python
file = request.files.get('file') or request.files.get('image') or list(request.files.values())[0]
if not file:
    return jsonify({'error': 'No image uploaded'}), 400
```

If no file is uploaded at all, `list(request.files.values())[0]` raises `IndexError` **on the line above the guard**, and outside the `try`. Flask returns a 500 with an HTML stack trace instead of the intended JSON 400.

The guard is unreachable for the exact case it was written to handle. Minor, but it is the kind of thing a single test would have caught — which is itself the finding.

### Scope, stated fairly

The remaining gaps — no upload size limit, no content-type allowlist, no auth, no rate limiting, batch-of-one inference, `CORS(app)` open to all origins, Flask's single-threaded dev server, `except Exception` leaking internal messages to the caller — are all real, and **all appropriate for a local demo.** I am not going to pretend a drag-and-drop demo needs OAuth.

The concern is only this: nothing in the code or the original README said "this is a demo, do not expose it." Code outlives its stated scope. `host='0.0.0.0'` already binds every interface on the machine. The moment this is promoted — and prototypes get promoted, that is what prototypes do — those gaps arrive with it, silently. Documenting the boundary *is* the mitigation, and that is now done in the README.

---

## 6. Risk register

| # | Risk | Impact | Likelihood | Mitigation |
|---|---|---|---|---|
| 1 | Missing checkpoint → server serves a random network | **Critical** — confident, meaningless predictions with no error | High (checkpoint is gitignored; every fresh clone hits this) | Raise `FileNotFoundError` at startup. 2 lines. |
| 2 | `strict=False` hides an architecture mismatch | **Critical** — same failure, harder to diagnose | Medium | Inspect `result.missing_keys`; raise on any non-`classifier.` miss. ~6 lines. |
| 3 | Class order diverges across the three copies | **High** — every prediction confidently mislabelled | Low today, rises with every edit | Read `class_names` from the checkpoint; return a labelled JSON response. |
| 4 | Preprocessing drifts between `eval_tf` and `img_transforms` | **High** — silent accuracy loss, no error | Medium | Extract one shared `transforms.py`; import it from both sides. |
| 5 | `OneCycleLR` truncated by early stopping | Medium — the annealing tail never runs | **Already happened** (Base stopped at 11/15, Tiny at 9/15) | Log a warning when a one-cycle run ends before its schedule does. Here early stopping was right to fire, but nothing checks. |
| 6 | Committed artifacts disagree with the shipped model | Medium — manufactures false findings; costs reviewer trust | **Already happened** (7-epoch notebook vs 11-epoch charts) | Re-export the notebook from the run that produced the checkpoint. Procedural, not technical. |
| 7 | No fixed seed | Medium — results are not exactly reproducible | Certain | Seed `torch`, `numpy`, `random`; set `cudnn.deterministic`. |
| 8 | No held-out test split | Medium — 95.3% is optimistic as a generalization estimate | Certain (by design) | Carve a third split; touch it once. |
| 9 | Unbounded upload size | Low locally, High if exposed | Low | `MAX_CONTENT_LENGTH`. 1 line. |
| 10 | Flask dev server under load | Low locally, High if exposed | Low | Gunicorn. |

---

## 7. What I would do next

Ordered by value per unit of effort. The first group is where all the leverage is.

### Immediate — before anyone else runs this (~half a day)

1. **Fail fast on a missing checkpoint.** Two lines. Turns the project's single most likely failure from a silent lie into a loud, actionable crash. Nothing else on this list matters as much.
2. **Validate `load_state_dict` against `missing_keys`.** Six lines. Closes the other silent-wrong-answer path.
3. **Read `class_names` from the checkpoint and return a labelled JSON response.** Collapses three copies of the class order into one, and lets the front end drop its hard-coded array entirely.
4. **Extract the eval transform into a shared module** imported by both the notebook and `app.py`. The duplication is currently correct, and it is one careless edit away from being a silent accuracy bug.
5. **Fix the unreachable 400 guard** in the file resolver.
6. **Add `MAX_CONTENT_LENGTH`.** One line, and it removes a trivial denial-of-service.

### High-value modelling work (~1 day)

7. **Re-export the notebook from the run that shipped the model.** The committed notebook shows a truncated 7-epoch execution; the deployed checkpoint came from the 11-epoch run in [Chart 1](images/chart1.jpeg). Right now the repository's own evidence contradicts its documentation, which is how a correct result gets doubted. Cheap to fix, and it protects everything else in the project.
8. **Seed everything.** `torch.manual_seed`, `numpy.random.seed`, `random.seed`, `cudnn.deterministic = True`. Reproducibility is not a nicety; it is the precondition for every comparison you make afterwards being meaningful — including item 9.
9. **Re-run the Base-vs-Tiny comparison with three seeds each and report mean ± spread.** This is now the highest-value modelling work available, and [Chart 2](images/chart2.jpeg) is why: Tiny's curve is close to superimposable on Base's, and the ~0.5-point gap between them is inside the noise band for a 3,000-image validation set. The benchmark ranked them; it cannot *distinguish* them. Roughly an hour of GPU time converts a ranking into a decision. **My prior is that ConvNeXt-Tiny wins on the merits** — statistically indistinguishable accuracy at one third of the parameters, four times faster to train, and a checkpoint small enough to actually distribute. Choosing Tiny would also dissolve the "weights are gitignored, download them from somewhere" problem entirely.
10. **Log a warning when `OneCycleLR` is truncated by early stopping.** Both ConvNeXt runs stopped before their schedules completed (11/15 and 9/15), so the cosine annealing tail never ran. Early stopping was right to fire in both cases, but the two mechanisms are in structural tension and nothing currently notices when they collide.
11. **Carve a genuine held-out test split** and evaluate against it exactly once.
12. **Commit the confusion matrix.** The aggregate accuracy hides the structure of the errors. The interesting question on this dataset is how much of the residual ~5% is `glacier`↔`mountain` and `buildings`↔`street` — and how much of *that* is genuine label ambiguity in the data rather than model error. A confusion matrix answers it in one glance; a single accuracy number cannot.

### If this becomes a service (~1 week)

13. **Gunicorn, containerized, with a health check** that verifies weights actually loaded (not merely that the process is up — a liveness probe that a randomly-initialized model would pass is a liveness probe that tells you nothing).
14. **Batch inference.** Currently one image per forward pass, which wastes most of the available throughput.
15. **Export to ONNX or TorchScript.** Decouples serving from the Python training stack, cuts latency, removes the torchvision-version fragility that the entire `state_dict`-remapping dance exists to work around.
16. **Structured logging and basic metrics.** Latency, request volume, and — importantly — the *confidence distribution*, which is the cheapest available early-warning signal for input drift.
17. **Constrain CORS to a known origin**, put a real error taxonomy on the API, and add authentication and rate limiting.
18. **Quantize (INT8) and evaluate the accuracy/latency trade.** ConvNeXt-Base on CPU is not fast, and this is the lever that changes that.

### Worth doing, lower priority

19. **Grad-CAM.** For scene classification specifically, this is more than a nice demo: it is how you find out whether `street` is being predicted from the road surface or from a watermark in the corner of the training images. Shortcut learning is invisible in an accuracy number and obvious in a saliency map.
20. **Test-time augmentation.** Typically 0.3–0.5 points for a linear increase in inference cost.
21. **Any actual tests.** There are currently none. The unreachable-guard defect in section 5 would have been caught by a single test that posted an empty request. That is the whole argument.

---

## 8. What this project got right

It would be a poor report that catalogued only the defects, and it would also be inaccurate. The things below are not consolation prizes — they are the parts that are genuinely harder to get right than the parts I criticized.

**The transfer-learning setup is expert-level.** Discriminative learning rates with a 50× ratio, `AdamW` over `Adam` for the decoupled decay, one-cycle scheduling with per-group `max_lr`, and reading `in_features` from the layer rather than hard-coding it. This is not tutorial code. Someone understood *why* each of these matters, and the 91.8%-after-one-epoch result is the proof.

**The regularization was a response to evidence, not a reflex.** The ResNet-18 baseline overfit; the curves show it plainly; the augmentation, dropout, and label smoothing followed; and [Chart 4](images/chart4.jpeg) shows the same architecture re-run under the fix, with the runaway gap closed and validation accuracy improved. Diagnose, treat, measure. That loop — and the fact that **both halves of it were kept** — is the thing I would most want to see in an engineer's work.

**All four benchmark runs were preserved, including the losers.** Most people keep the winner's curve and discard the rest, which quietly makes their benchmark unauditable. Here, `chart1`–`chart4` mean a reviewer can check the ranking, see *why* each model landed where it did, and — as in the ConvNeXt-Tiny case — reach a conclusion the original author did not. That is what preserved evidence is *for*, and it is worth more than the conclusion it happens to support.

**Early stopping fused with checkpointing, plus best-model restoration.** Structurally correct in a way that is easy to get subtly wrong, and quietly costly when you do.

**The checkpoint is self-describing.** `class_names`, `arch`, `img_size` travel with the weights. The instinct is exactly right. That the serving side then failed to *use* it is a real defect — but it is a defect of follow-through, not of design, and the fix is one line because the foresight was already there.

**The dataset discovery code is load-bearing, not decorative.** The recorded run proves the fallback path was the one that actually resolved. Runtime path resolution over authoring-time assumptions is what separates a notebook that runs from a notebook that ran once, on one machine, in March.

**Cost was tracked as a first-class metric.** `epoch_times` sits in the history dictionary next to loss and accuracy. Engineers who measure only quality end up shipping models nobody can afford to serve.

**The scope of the front end is correct.** No build step, no framework, no `node_modules`. About 160 lines of vanilla JavaScript that does exactly what it needs to. Choosing *not* to over-engineer is a decision, and it was the right one.

**The architecture benchmark happened at all.** Four backbones under an identical protocol, before committing. Most people reach for the biggest model, get a number that satisfies them, and never learn what it cost. My criticism in section 2 is not that the benchmark was run badly — it is that its results deserved to be *listened to* more carefully than they were.

---

*Prepared as a technical review of the repository as committed. All metrics cited are traceable to a preserved artifact — the training curves in `images/chart1.jpeg` through `chart4.jpeg`, the execution output in `training_notebook.ipynb`, or the pre-regularization baseline in `resnet18_training_curves.png`. Where two artifacts disagreed, both are reported and the discrepancy is explained rather than resolved by assumption. Figures read off a chart are given as approximate and marked with ≈.*
