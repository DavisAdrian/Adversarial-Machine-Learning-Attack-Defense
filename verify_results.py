"""
verify_results.py — Re-evaluate adversarial ML claims on CIFAR-10.

New files written:
  <drive_base>/baseline_cifar10.pth      (or verify_models/ locally)
  <drive_base>/adv_trained_cifar10.pth
  verify_results.json

Existing source files are not modified.

Usage
-----
  --estimate          Time real training/attack batches and print runtime estimate, then exit.
                      CIFAR-10 must already be in --data-dir (run once to trigger download).
  --full              Train both models and evaluate all attacks.
  --skip-cw           Skip C&W to save time (~3-4 h on CPU, ~20 min on Colab GPU).
  --drive             Mount Google Drive (Colab only) and save/load checkpoints there.
  --data-dir PATH     Default: ./data
  --ckpt-dir PATH     Override checkpoint directory (ignored when --drive is set).

Colab quick-start
-----------------
  Cell 1 — Get the script:
    !wget -q https://raw.githubusercontent.com/DavisAdrian/Adversarial-Machine-Learning-Attack-Defense/master/verify_results.py

  Cell 2 — Confirm GPU and PyTorch (no installs needed; Colab already has them):
    import torch
    print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

  Cell 3 — Time a few batches and get a runtime estimate:
    !python verify_results.py --estimate --drive

  Cell 4 — Full training + evaluation (with C&W, saving to Drive):
    !python verify_results.py --full --drive
    # Add --skip-cw to skip C&W and save ~20 min on a T4 GPU

  Cell 5 — Download results:
    from google.colab import files
    files.download('verify_results.json')
"""

import os
import sys
import json
import time
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

# ── reproducibility ───────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ── confirmed training settings (epsilon=8/255, Madry et al.) ─────────────────
EPS          = 8  / 255    # Linf epsilon — standard CIFAR-10 robustness benchmark
ALPHA        = 2  / 255    # PGD step size
PGD_STEPS    = 20
PGD_RESTARTS = 5
ADV_TRAIN_STEPS    = 7     # cheaper PGD used during adversarial training
ADV_TRAIN_RESTARTS = 1

CW_C_INIT            = 1e-2
CW_BINARY_SEARCH_STEPS = 5
CW_ITERS             = 200

EPOCHS_BASELINE = 30
EPOCHS_ADV      = 30
LR              = 0.1
BATCH_SIZE      = 128
N_TIMING_BATCHES = 5       # batches timed for the runtime estimate


# ── CIFAR-10 model (fc1 corrected for 32×32 input) ───────────────────────────
# The original src/models/cnn.py has fc1 = Linear(128*3*3, 256), sized for
# MNIST (28×28). After 3 MaxPool(2,2) layers, CIFAR-10 produces 4×4 feature
# maps → 128*4*4 = 2048. This class fixes that without touching the original.
class CIFAR10CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1   = nn.Conv2d(3,   32,  3, padding=1)
        self.conv2   = nn.Conv2d(32,  64,  3, padding=1)
        self.conv3   = nn.Conv2d(64,  128, 3, padding=1)
        self.bn1     = nn.BatchNorm2d(32)
        self.bn2     = nn.BatchNorm2d(64)
        self.bn3     = nn.BatchNorm2d(128)
        self.pool    = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.fc1     = nn.Linear(128 * 4 * 4, 256)  # 2048, not 1152
        self.fc2     = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


# ── Google Drive support ──────────────────────────────────────────────────────
def get_checkpoint_dir(use_drive: bool, override: str = None) -> str:
    """Return the directory where checkpoints are saved/loaded."""
    if override:
        os.makedirs(override, exist_ok=True)
        return override
    if use_drive:
        try:
            from google.colab import drive
            drive.mount('/content/drive', force_remount=False)
            path = '/content/drive/MyDrive/adversarial_ml_verify'
            os.makedirs(path, exist_ok=True)
            print(f"Drive mounted. Checkpoints → {path}")
            return path
        except Exception as e:
            print(f"Drive mount failed ({e}); falling back to local verify_models/")
    path = 'verify_models'
    os.makedirs(path, exist_ok=True)
    return path


def load_checkpoint(model, path, device):
    """Load checkpoint if it exists; return True if loaded."""
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device))
        print(f"Resumed from {path}")
        return True
    return False


def save_checkpoint(model, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(model.state_dict(), path)


# ── data loaders ──────────────────────────────────────────────────────────────
def get_loaders(data_dir='./data', batch_size=BATCH_SIZE):
    """
    Validation split: indices 45000–49999 of the training set.
    Test set: the standard held-out 10,000 CIFAR-10 test images.
    Checkpoint selection uses validation accuracy, not test accuracy.
    """
    t_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    t_test = transforms.Compose([transforms.ToTensor()])

    train_full = torchvision.datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=t_train)
    test_ds    = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=t_test)

    train_ds = Subset(train_full, range(0,     45000))
    val_ds   = Subset(train_full, range(45000, 50000))

    kw = dict(num_workers=2, pin_memory=True)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **kw),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kw),
        DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **kw),
    )


# ── attacks ───────────────────────────────────────────────────────────────────
def fgsm(model, images, labels, eps, device):
    x = images.clone().detach().to(device).requires_grad_(True)
    nn.CrossEntropyLoss()(model(x), labels.to(device)).backward()
    model.zero_grad()
    return torch.clamp(x + eps * x.grad.sign(), 0, 1).detach()


def targeted_fgsm(model, images, true_labels, eps, device):
    targets = (true_labels + 1) % 10
    x = images.clone().detach().to(device).requires_grad_(True)
    tgt = targets.to(device)
    nn.CrossEntropyLoss()(model(x), tgt).backward()
    model.zero_grad()
    adv = torch.clamp(x - eps * x.grad.sign(), 0, 1).detach()
    mask = (tgt != true_labels.to(device))
    return adv, tgt, mask


def pgd(model, images, labels, eps, alpha, steps, restarts, device,
        targeted=False, target_labels=None):
    images = images.to(device)
    labels = labels.to(device)
    if targeted:
        target_labels = target_labels.to(device)

    best_loss = torch.full((images.size(0),), -1e9, device=device)
    best_adv  = images.clone()

    for _ in range(restarts):
        x = torch.clamp(
            images + torch.empty_like(images).uniform_(-eps, eps), 0, 1
        ).detach()

        for _ in range(steps):
            x.requires_grad_(True)
            logits = model(x)
            loss = (
                -nn.CrossEntropyLoss(reduction='none')(logits, target_labels)
                if targeted else
                 nn.CrossEntropyLoss(reduction='none')(logits, labels)
            )
            model.zero_grad()
            loss.sum().backward()
            x = torch.clamp(
                torch.clamp(x + alpha * x.grad.sign() - images, -eps, eps)
                + images, 0, 1
            ).detach()

        with torch.no_grad():
            logits = model(x)
            step_loss = (
                -nn.CrossEntropyLoss(reduction='none')(logits, target_labels)
                if targeted else
                 nn.CrossEntropyLoss(reduction='none')(logits, labels)
            )
        better = step_loss > best_loss
        best_adv[better]  = x[better]
        best_loss[better] = step_loss[better]

    return best_adv


def cw_l2(model, images, labels, device,
          c_init=CW_C_INIT,
          binary_search_steps=CW_BINARY_SEARCH_STEPS,
          num_iter=CW_ITERS,
          kappa=0, lr=1e-2):
    images = images.to(device)
    labels = labels.to(device)
    B = images.size(0)

    best_adv = images.clone()
    best_l2  = torch.full((B,), 1e10, device=device)

    c_lo = torch.zeros(B, device=device)
    c_hi = torch.full((B,), 1e10, device=device)
    c    = torch.full((B,), c_init, device=device)

    for _ in range(binary_search_steps):
        w = torch.atanh((2 * images - 1) * 0.999999).detach().requires_grad_(True)
        opt = optim.Adam([w], lr=lr)

        for _ in range(num_iter):
            adv    = 0.5 * (torch.tanh(w) + 1)
            l2     = ((adv - images) ** 2).sum(dim=[1, 2, 3])
            logits = model(adv)
            oh     = torch.zeros_like(logits).scatter_(1, labels.unsqueeze(1), 1)
            real   = (oh * logits).sum(1)
            other  = ((1 - oh) * logits - oh * 1e4).max(1)[0]
            f_loss = torch.clamp(real - other + kappa, min=0)
            (l2 + c * f_loss).sum().backward()
            opt.step()
            opt.zero_grad()

        with torch.no_grad():
            adv_f   = 0.5 * (torch.tanh(w) + 1)
            l2_f    = ((adv_f - images) ** 2).sum(dim=[1, 2, 3])
            success = model(adv_f).argmax(1) != labels

        improved = success & (l2_f < best_l2)
        best_adv[improved] = adv_f[improved].detach()
        best_l2[improved]  = l2_f[improved].detach()

        c_hi[success]  = torch.min(c_hi[success],  c[success])
        c_lo[~success] = torch.max(c_lo[~success], c[~success])
        unbounded = c_hi == 1e10
        c[unbounded]  = c[unbounded] * 2
        c[~unbounded] = (c_lo[~unbounded] + c_hi[~unbounded]) / 2

    return best_adv


# ── metrics ───────────────────────────────────────────────────────────────────
def eval_clean(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, lbls in loader:
            correct += model(imgs.to(device)).argmax(1).eq(lbls.to(device)).sum().item()
            total   += lbls.size(0)
    return 100.0 * correct / total


def eval_untargeted(model, loader, attack_fn, device):
    model.eval()
    correct_adv = correct_clean = total = 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        with torch.no_grad():
            correct_clean += model(imgs).argmax(1).eq(lbls).sum().item()
        adv = attack_fn(imgs, lbls)
        with torch.no_grad():
            correct_adv += model(adv).argmax(1).eq(lbls).sum().item()
        total += lbls.size(0)
    adv_acc     = 100.0 * correct_adv / total
    success_rate = 100.0 * (correct_clean - correct_adv) / max(correct_clean, 1)
    return adv_acc, success_rate


def eval_targeted(model, loader, attack_fn, device):
    """attack_fn(imgs, lbls) → (adv, target_lbls, valid_mask)"""
    model.eval()
    hit = eligible = 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        adv, tgt, mask = attack_fn(imgs, lbls)
        with torch.no_grad():
            hit      += (model(adv).argmax(1)[mask] == tgt[mask]).sum().item()
        eligible += mask.sum().item()
    return 100.0 * hit / max(eligible, 1)


# ── runtime estimation (times real batches, download excluded) ─────────────────
def estimate_runtime(device, data_dir='./data'):
    """
    Times N_TIMING_BATCHES real batches of each operation using the full
    BATCH_SIZE=128 loader.  Dataset must already be downloaded.
    """
    print("\n" + "="*60)
    print("RUNTIME ESTIMATE — timing real batches (download excluded)")
    print("="*60)

    train_loader, _, test_loader = get_loaders(data_dir)
    model = CIFAR10CNN().to(device)
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    # ── time normal training forward+backward ────────────────────────────────
    model.train()
    times = []
    for i, (imgs, lbls) in enumerate(train_loader):
        if i >= N_TIMING_BATCHES: break
        imgs, lbls = imgs.to(device), lbls.to(device)
        t = time.perf_counter()
        optimizer.zero_grad()
        criterion(model(imgs), lbls).backward()
        optimizer.step()
        if device.type == 'cuda': torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    train_batch_s = sum(times) / len(times)

    # ── time PGD-7×1 (adversarial training) ─────────────────────────────────
    times = []
    for i, (imgs, lbls) in enumerate(train_loader):
        if i >= N_TIMING_BATCHES: break
        imgs, lbls = imgs.to(device), lbls.to(device)
        t = time.perf_counter()
        model.eval()
        pgd(model, imgs, lbls, EPS, ALPHA, ADV_TRAIN_STEPS,
            ADV_TRAIN_RESTARTS, device)
        if device.type == 'cuda': torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    pgd_train_batch_s = sum(times) / len(times)

    # ── time PGD-20×5 (evaluation) ───────────────────────────────────────────
    times = []
    for i, (imgs, lbls) in enumerate(test_loader):
        if i >= N_TIMING_BATCHES: break
        imgs, lbls = imgs.to(device), lbls.to(device)
        t = time.perf_counter()
        model.eval()
        pgd(model, imgs, lbls, EPS, ALPHA, PGD_STEPS, PGD_RESTARTS, device)
        if device.type == 'cuda': torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    pgd_eval_batch_s = sum(times) / len(times)

    # ── time C&W at full settings ─────────────────────────────────────────────
    # C&W is slow; time just 2 batches at full iter count to get a real number
    times = []
    cw_bs = 32  # smaller batch for C&W to match how it'll run in eval_untargeted
    cw_loader = DataLoader(
        torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=False,
            transform=transforms.Compose([transforms.ToTensor()])),
        batch_size=cw_bs, shuffle=False)
    for i, (imgs, lbls) in enumerate(cw_loader):
        if i >= 2: break
        imgs, lbls = imgs.to(device), lbls.to(device)
        t = time.perf_counter()
        model.eval()
        cw_l2(model, imgs, lbls, device,
              binary_search_steps=CW_BINARY_SEARCH_STEPS,
              num_iter=CW_ITERS)
        if device.type == 'cuda': torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    cw_batch_s = sum(times) / len(times)

    # ── extrapolate ──────────────────────────────────────────────────────────
    n_train = 45000 // BATCH_SIZE          # ~351 batches per epoch
    n_test  = 10000 // BATCH_SIZE          # ~78  batches for PGD eval
    n_cw    = 10000 // cw_bs              # ~312 batches for C&W eval

    baseline_total_s     = (train_batch_s) * n_train * EPOCHS_BASELINE
    adv_train_total_s    = (train_batch_s + pgd_train_batch_s) * n_train * EPOCHS_ADV
    pgd_eval_total_s     = pgd_eval_batch_s * n_test * 2  # baseline + adv_trained
    cw_eval_total_s      = cw_batch_s * n_cw * 2

    total_no_cw = baseline_total_s + adv_train_total_s + pgd_eval_total_s
    total_with_cw = total_no_cw + cw_eval_total_s

    def fmt(s): return f"{s/60:.0f} min" if s < 3600 else f"{s/3600:.1f} h"

    print(f"\n  Batch size: {BATCH_SIZE}  |  Device: {device}")
    print(f"  Timing basis: {N_TIMING_BATCHES} real batches each\n")
    print(f"  Normal training batch:    {train_batch_s*1000:.0f} ms")
    print(f"  PGD-{ADV_TRAIN_STEPS}×{ADV_TRAIN_RESTARTS} training batch:  {pgd_train_batch_s*1000:.0f} ms")
    print(f"  PGD-{PGD_STEPS}×{PGD_RESTARTS} eval batch:    {pgd_eval_batch_s*1000:.0f} ms")
    print(f"  C&W-{CW_ITERS}×{CW_BINARY_SEARCH_STEPS}bs eval batch: {cw_batch_s*1000:.0f} ms  "
          f"(bs={cw_bs})\n")
    print(f"  Baseline training   {EPOCHS_BASELINE} epochs: ~{fmt(baseline_total_s)}")
    print(f"  Adversarial training {EPOCHS_ADV} epochs: ~{fmt(adv_train_total_s)}")
    print(f"  PGD eval (both models):         ~{fmt(pgd_eval_total_s)}")
    print(f"  C&W eval (both models):         ~{fmt(cw_eval_total_s)}")
    print(f"\n  Total WITH C&W:    ~{fmt(total_with_cw)}")
    print(f"  Total WITHOUT C&W: ~{fmt(total_no_cw)}")
    print("\nNote: estimates assume uniform batch time and no I/O bottleneck.")
    print("Note: local benchmarks do not predict production or Colab performance.")


# ── training ──────────────────────────────────────────────────────────────────
def train_standard(model, train_loader, val_loader, epochs, lr, device, ckpt_path):
    model = model.to(device)
    opt   = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.CrossEntropyLoss()

    best_val = 0.0
    # Resume from best checkpoint if it exists
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        best_val = eval_clean(model, val_loader, device)
        print(f"Resuming baseline; current best val: {best_val:.2f}%")

    for epoch in range(1, epochs + 1):
        model.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            opt.zero_grad()
            crit(model(imgs), lbls).backward()
            opt.step()
        sched.step()
        val_acc = eval_clean(model, val_loader, device)
        print(f"[Baseline] epoch {epoch}/{epochs}  val={val_acc:.2f}%")
        if val_acc > best_val:
            best_val = val_acc
            save_checkpoint(model, ckpt_path)
            print(f"  → saved best ({best_val:.2f}%)")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


def train_adversarial(model, train_loader, val_loader, epochs, lr, device, ckpt_path):
    model = model.to(device)
    opt   = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.CrossEntropyLoss()

    best_val = 0.0
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        best_val = eval_clean(model, val_loader, device)
        print(f"Resuming adv training; current best val: {best_val:.2f}%")

    for epoch in range(1, epochs + 1):
        model.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            model.eval()
            adv = pgd(model, imgs, lbls, EPS, ALPHA,
                      ADV_TRAIN_STEPS, ADV_TRAIN_RESTARTS, device)
            model.train()
            opt.zero_grad()
            crit(model(adv), lbls).backward()
            opt.step()
        sched.step()
        val_acc = eval_clean(model, val_loader, device)
        print(f"[AdvTrain]  epoch {epoch}/{epochs}  val={val_acc:.2f}%")
        if val_acc > best_val:
            best_val = val_acc
            save_checkpoint(model, ckpt_path)
            print(f"  → saved best ({best_val:.2f}%)")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


# ── full evaluation ────────────────────────────────────────────────────────────
def run_full(device, skip_cw, ckpt_dir, data_dir):
    train_loader, val_loader, test_loader = get_loaders(data_dir)

    results = {
        "settings": {
            "seed": SEED,
            "epsilon_linf": float(EPS),
            "epsilon_linf_over_255": 8,
            "pgd_alpha": float(ALPHA),
            "pgd_steps_eval": PGD_STEPS,
            "pgd_restarts_eval": PGD_RESTARTS,
            "pgd_steps_adv_train": ADV_TRAIN_STEPS,
            "pgd_restarts_adv_train": ADV_TRAIN_RESTARTS,
            "cw_c_init": CW_C_INIT,
            "cw_iters": CW_ITERS,
            "cw_binary_search_steps": CW_BINARY_SEARCH_STEPS,
            "targeted_rule": "(true_label + 1) % 10",
            "test_images": 10000,
            "train_images": 45000,
            "val_images": 5000,
            "checkpoint_selection": "best validation accuracy (val split of train set, not test set)",
            "epochs_baseline": EPOCHS_BASELINE,
            "epochs_adversarial": EPOCHS_ADV,
        }
    }

    # ── baseline ──────────────────────────────────────────────────────────────
    baseline_ckpt = os.path.join(ckpt_dir, 'baseline_cifar10.pth')
    baseline = CIFAR10CNN().to(device)
    if not os.path.exists(baseline_ckpt):
        print("\nTraining baseline model...")
    train_standard(baseline, train_loader, val_loader,
                   EPOCHS_BASELINE, LR, device, baseline_ckpt)
    baseline.eval()
    clean_base = eval_clean(baseline, test_loader, device)
    print(f"\nBaseline test clean accuracy: {clean_base:.2f}%")
    results["baseline"] = {"clean_accuracy": round(clean_base, 2)}

    # ── adversarially trained ─────────────────────────────────────────────────
    adv_ckpt = os.path.join(ckpt_dir, 'adv_trained_cifar10.pth')
    adv_model = CIFAR10CNN().to(device)
    if not os.path.exists(adv_ckpt):
        print("\nAdversarial training...")
    train_adversarial(adv_model, train_loader, val_loader,
                      EPOCHS_ADV, LR, device, adv_ckpt)
    adv_model.eval()
    clean_adv = eval_clean(adv_model, test_loader, device)
    print(f"\nAdv-trained test clean accuracy: {clean_adv:.2f}%")
    results["adv_trained"] = {"clean_accuracy": round(clean_adv, 2)}

    # ── attack evaluation ─────────────────────────────────────────────────────
    for model_name, model in [("baseline", baseline), ("adv_trained", adv_model)]:
        print(f"\n{'='*50}\nEvaluating {model_name}\n{'='*50}")
        model.eval()

        # FGSM untargeted
        def _fgsm(imgs, lbls): return fgsm(model, imgs, lbls, EPS, device)
        fgsm_acc, fgsm_sr = eval_untargeted(model, test_loader, _fgsm, device)
        print(f"  FGSM  — acc: {fgsm_acc:.2f}%  success: {fgsm_sr:.2f}%")

        # FGSM targeted
        def _tfgsm(imgs, lbls): return targeted_fgsm(model, imgs, lbls, EPS, device)
        fgsm_tgt = eval_targeted(model, test_loader, _tfgsm, device)
        print(f"  FGSM targeted success: {fgsm_tgt:.2f}%  (target=(label+1)%10)")

        # PGD untargeted
        def _pgd(imgs, lbls):
            return pgd(model, imgs, lbls, EPS, ALPHA, PGD_STEPS, PGD_RESTARTS, device)
        pgd_acc, pgd_sr = eval_untargeted(model, test_loader, _pgd, device)
        print(f"  PGD-{PGD_STEPS}×{PGD_RESTARTS} — acc: {pgd_acc:.2f}%  success: {pgd_sr:.2f}%")

        # PGD targeted
        def _tpgd(imgs, lbls):
            tgt  = (lbls + 1) % 10
            mask = (tgt != lbls).to(device)
            adv  = pgd(model, imgs, lbls, EPS, ALPHA, PGD_STEPS, PGD_RESTARTS,
                       device, targeted=True, target_labels=tgt)
            return adv, tgt.to(device), mask
        pgd_tgt = eval_targeted(model, test_loader, _tpgd, device)
        print(f"  PGD targeted success: {pgd_tgt:.2f}%  (target=(label+1)%10)")

        entry = {
            "FGSM": {
                "accuracy_under_attack": round(fgsm_acc, 2),
                "untargeted_success_rate": round(fgsm_sr, 2),
                "targeted_success_rate": round(fgsm_tgt, 2),
                "settings": {"epsilon": float(EPS), "norm": "Linf",
                              "type": "untargeted + targeted"},
            },
            "PGD": {
                "accuracy_under_attack": round(pgd_acc, 2),
                "untargeted_success_rate": round(pgd_sr, 2),
                "targeted_success_rate": round(pgd_tgt, 2),
                "settings": {"epsilon": float(EPS), "alpha": float(ALPHA),
                              "steps": PGD_STEPS, "restarts": PGD_RESTARTS,
                              "norm": "Linf",
                              "targeted_rule": "(true_label+1)%10"},
            },
        }

        if not skip_cw:
            def _cw(imgs, lbls): return cw_l2(model, imgs, lbls, device)
            cw_acc, cw_sr = eval_untargeted(model, test_loader, _cw, device)
            print(f"  C&W L2 — acc: {cw_acc:.2f}%  success: {cw_sr:.2f}%")
            entry["CW_L2"] = {
                "accuracy_under_attack": round(cw_acc, 2),
                "untargeted_success_rate": round(cw_sr, 2),
                "settings": {"c_init": CW_C_INIT,
                              "binary_search_steps": CW_BINARY_SEARCH_STEPS,
                              "iterations": CW_ITERS, "norm": "L2"},
            }

        results[model_name].update(entry)

    # ── 6.3× improvement claim ────────────────────────────────────────────────
    b = results["baseline"]["PGD"]["accuracy_under_attack"]
    a = results["adv_trained"]["PGD"]["accuracy_under_attack"]
    results["improvement_ratio_pgd"] = {
        "baseline_pgd_accuracy":    b,
        "adv_trained_pgd_accuracy": a,
        "measured_ratio": round(a / b, 2) if b > 0 else None,
        "claimed_ratio":  6.3,
    }

    out = "verify_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")
    return results


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--estimate", action="store_true",
                   help="Time real batches and print estimate, then exit")
    p.add_argument("--full",     action="store_true",
                   help="Train and evaluate")
    p.add_argument("--skip-cw",  action="store_true",
                   help="Skip C&W evaluation")
    p.add_argument("--drive",    action="store_true",
                   help="Mount Google Drive and save checkpoints there (Colab)")
    p.add_argument("--ckpt-dir", default=None,
                   help="Override checkpoint directory")
    p.add_argument("--data-dir", default="./data")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.estimate:
        estimate_runtime(device, args.data_dir)
    elif args.full:
        ckpt_dir = get_checkpoint_dir(args.drive, args.ckpt_dir)
        run_full(device, args.skip_cw, ckpt_dir, args.data_dir)
    else:
        print("Pass --estimate for a timing estimate, or --full to train and evaluate.")
        print("See the docstring at the top of this file for Colab cells.")


if __name__ == "__main__":
    main()
