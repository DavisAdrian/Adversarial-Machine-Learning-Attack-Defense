"""
rerun_cw.py — Re-evaluate C&W L2 on the saved adversarially trained checkpoint.

No training. The original verify_results.py run used c_init=0.01 with 5 binary
search steps, so the largest c ever tried was 0.01 × 2^5 = 0.32 — far below the
1–100 range a robust model requires. This script fixes that:

  c_init=1.0, binary_search_steps=9
  → values tried (all-fail case): 1, 2, 4, 8, 16, 32, 64, 128, 256
  → c can reach 256, well above 100

Usage
-----
  # Colab: get both files first
  !wget -q https://raw.githubusercontent.com/DavisAdrian/Adversarial-Machine-Learning-Attack-Defense/master/verify_results.py
  !wget -q https://raw.githubusercontent.com/DavisAdrian/Adversarial-Machine-Learning-Attack-Defense/master/rerun_cw.py

  # Quick test on 500 images (from Drive checkpoint):
  !python rerun_cw.py --drive --limit 500

  # Full 10 000-image run:
  !python rerun_cw.py --drive

  # Explicit checkpoint path:
  !python rerun_cw.py --checkpoint verify_models/adv_trained_cifar10.pth

  # Custom output file:
  !python rerun_cw.py --drive --output my_cw_results.json
"""

import os
import sys
import json
import argparse
import time

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

# Import model architecture and attack from verify_results.py so the
# architecture is guaranteed to match the saved checkpoint.
try:
    from verify_results import CIFAR10CNN, cw_l2, get_checkpoint_dir
except ImportError:
    sys.exit(
        "verify_results.py not found in the current directory.\n"
        "Run: wget -q https://raw.githubusercontent.com/DavisAdrian/"
        "Adversarial-Machine-Learning-Attack-Defense/master/verify_results.py"
    )

# ── fixed C&W parameters ──────────────────────────────────────────────────────
# Original: c_init=0.01, steps=5  → max c = 0.32  (too small for robust model)
# Fixed:    c_init=1.0,  steps=9  → max c = 256   (comfortably above 100)
CW_C_INIT_FIX            = 1.0
CW_BINARY_SEARCH_STEPS_FIX = 9
CW_ITERS                 = 200   # same as verify_results.py
CW_BATCH_SIZE            = 32    # same as verify_results.py timing batch


def parse_args():
    p = argparse.ArgumentParser(description="Rerun C&W L2 with fixed c search")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to adv_trained_cifar10.pth. "
                        "Auto-detected when --drive or --ckpt-dir is set.")
    p.add_argument("--drive", action="store_true",
                   help="Mount Google Drive and load checkpoint from there (Colab only)")
    p.add_argument("--ckpt-dir", type=str, default=None,
                   help="Directory containing adv_trained_cifar10.pth "
                        "(ignored when --drive is set)")
    p.add_argument("--data-dir", type=str, default="./data",
                   help="CIFAR-10 data directory (default: ./data)")
    p.add_argument("--limit", type=int, default=None,
                   help="Evaluate on the first N test images only (default: all 10 000)")
    p.add_argument("--output", type=str, default="rerun_cw_results.json",
                   help="Output JSON file (default: rerun_cw_results.json)")
    return p.parse_args()


def resolve_checkpoint(args):
    """Return path to adv_trained_cifar10.pth, or exit with a clear message."""
    if args.checkpoint:
        if not os.path.exists(args.checkpoint):
            sys.exit(f"Checkpoint not found: {args.checkpoint}")
        return args.checkpoint

    ckpt_dir = get_checkpoint_dir(args.drive, args.ckpt_dir)
    path = os.path.join(ckpt_dir, "adv_trained_cifar10.pth")
    if not os.path.exists(path):
        sys.exit(
            f"Checkpoint not found at {path}.\n"
            "Either pass --checkpoint <path> explicitly, or confirm the file "
            "exists in the checkpoint directory."
        )
    return path


def run_cw_eval(model, loader, device, n_total):
    """Run C&W L2 with fixed parameters; return (success_rate, mean_l2, counts)."""
    model.eval()
    n_success = 0
    n_tested  = 0
    l2_successful = []

    for batch_idx, (imgs, lbls) in enumerate(loader):
        imgs, lbls = imgs.to(device), lbls.to(device)
        B = imgs.size(0)

        adv = cw_l2(
            model, imgs, lbls, device,
            c_init=CW_C_INIT_FIX,
            binary_search_steps=CW_BINARY_SEARCH_STEPS_FIX,
            num_iter=CW_ITERS,
        )

        with torch.no_grad():
            preds = model(adv).argmax(1)
            success_mask = preds != lbls

        # L2 distance for successful perturbations
        diff = (adv - imgs).view(B, -1)
        l2   = diff.norm(dim=1)
        l2_successful.extend(l2[success_mask].cpu().tolist())

        n_success += success_mask.sum().item()
        n_tested  += B

        pct = 100.0 * n_success / n_tested
        elapsed = time.perf_counter()
        print(
            f"  batch {batch_idx+1:>4} | tested {n_tested:>5}/{n_total} | "
            f"success {n_success:>5} ({pct:.1f}%)",
            end="\r",
        )

    print()  # newline after \r progress

    success_rate   = 100.0 * n_success / n_tested if n_tested else 0.0
    mean_l2        = sum(l2_successful) / len(l2_successful) if l2_successful else 0.0
    min_l2         = min(l2_successful) if l2_successful else 0.0
    max_l2         = max(l2_successful) if l2_successful else 0.0

    return success_rate, mean_l2, min_l2, max_l2, n_tested, n_success


def main():
    args = parse_args()

    if args.output == "verify_results.json":
        sys.exit("--output cannot be verify_results.json. Choose a different filename.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── load checkpoint ───────────────────────────────────────────────────────
    ckpt_path = resolve_checkpoint(args)
    print(f"Loading checkpoint: {ckpt_path}")
    model = CIFAR10CNN().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print("Checkpoint loaded.")

    # ── build test loader ─────────────────────────────────────────────────────
    test_ds = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=False, download=True,
        transform=transforms.ToTensor(),
    )
    if args.limit is not None:
        test_ds = Subset(test_ds, range(min(args.limit, len(test_ds))))

    n_total = len(test_ds)
    loader  = DataLoader(test_ds, batch_size=CW_BATCH_SIZE, shuffle=False, num_workers=2)

    print(f"\nRunning C&W L2 on {n_total} images")
    print(f"  c_init={CW_C_INIT_FIX}, binary_search_steps={CW_BINARY_SEARCH_STEPS_FIX}, "
          f"iters={CW_ITERS}")
    print(f"  max c if all steps fail: "
          f"{CW_C_INIT_FIX * 2**(CW_BINARY_SEARCH_STEPS_FIX-1):.0f}\n")

    t0 = time.perf_counter()
    success_rate, mean_l2, min_l2, max_l2, n_tested, n_success = run_cw_eval(
        model, loader, device, n_total
    )
    elapsed = time.perf_counter() - t0

    # ── print results ─────────────────────────────────────────────────────────
    print(f"\n{'─'*52}")
    print(f"  Images tested      : {n_tested}")
    print(f"  Successful attacks : {n_success}")
    print(f"  Success rate       : {success_rate:.2f}%")
    if n_success:
        print(f"  Mean L2 (success)  : {mean_l2:.4f}")
        print(f"  Min  L2 (success)  : {min_l2:.4f}")
        print(f"  Max  L2 (success)  : {max_l2:.4f}")
    print(f"  Elapsed            : {elapsed/60:.1f} min")
    print(f"{'─'*52}\n")

    # ── save JSON ─────────────────────────────────────────────────────────────
    out = {
        "note": (
            "C&W L2 re-evaluation with fixed binary search. "
            "Original run used c_init=0.01 / steps=5 (max c=0.32); "
            f"this run uses c_init={CW_C_INIT_FIX} / steps={CW_BINARY_SEARCH_STEPS_FIX} "
            f"(max c={CW_C_INIT_FIX * 2**(CW_BINARY_SEARCH_STEPS_FIX-1):.0f})."
        ),
        "settings": {
            "checkpoint": ckpt_path,
            "c_init": CW_C_INIT_FIX,
            "binary_search_steps": CW_BINARY_SEARCH_STEPS_FIX,
            "max_c_if_all_fail": CW_C_INIT_FIX * 2 ** (CW_BINARY_SEARCH_STEPS_FIX - 1),
            "iterations": CW_ITERS,
            "norm": "L2",
            "images_tested": n_tested,
            "device": str(device),
        },
        "results": {
            "n_tested": n_tested,
            "n_successful": n_success,
            "success_rate": round(success_rate, 2),
            "mean_l2_successful": round(mean_l2, 4) if n_success else None,
            "min_l2_successful":  round(min_l2,  4) if n_success else None,
            "max_l2_successful":  round(max_l2,  4) if n_success else None,
            "elapsed_seconds": round(elapsed, 1),
        },
        "original_verify_results": {
            "c_init": 0.01,
            "binary_search_steps": 5,
            "max_c_if_all_fail": 0.32,
            "success_rate": 2.0,
            "accuracy_under_attack": 58.7,
        },
    }

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
