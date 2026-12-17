"""Carlini-Wagner (C&W) attack."""

import torch
import torch.nn as nn
import torch.optim as optim


def cw_attack(model, images, labels, c=1e-4, kappa=0, num_iter=1000, lr=0.01, device='cuda'):
    """
    Perform Carlini-Wagner L2 attack.

    Args:
        model: Target model
        images: Input images
        labels: True labels
        c: Confidence parameter
        kappa: Confidence margin
        num_iter: Number of optimization iterations
        lr: Learning rate
        device: Computation device

    Returns:
        Adversarial examples
    """
    images = images.clone().detach().to(device)
    labels = labels.clone().detach().to(device)

    # Initialize perturbation in tanh space
    w = torch.zeros_like(images, requires_grad=True)
    optimizer = optim.Adam([w], lr=lr)

    best_adv = images.clone()
    best_l2 = torch.full((images.shape[0],), float('inf'), device=device)

    for _ in range(num_iter):
        # Convert from tanh space
        adv_images = 0.5 * (torch.tanh(w) + 1)

        # L2 distance
        l2_dist = torch.sum((adv_images - images) ** 2, dim=[1, 2, 3])

        # Model output
        outputs = model(adv_images)

        # f(x') = max(Z(x')_y - max{Z(x')_i : i != y}, -kappa)
        one_hot = torch.zeros_like(outputs).scatter_(1, labels.unsqueeze(1), 1)
        real = (one_hot * outputs).sum(dim=1)
        other = ((1 - one_hot) * outputs - one_hot * 1e4).max(dim=1)[0]
        f_loss = torch.clamp(real - other + kappa, min=0)

        # Total loss
        loss = l2_dist.sum() + c * f_loss.sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Update best adversarial examples
        pred = outputs.argmax(dim=1)
        successful = pred != labels
        improved = l2_dist < best_l2
        update_mask = successful & improved

        best_adv[update_mask] = adv_images[update_mask].detach()
        best_l2[update_mask] = l2_dist[update_mask].detach()

    return best_adv
