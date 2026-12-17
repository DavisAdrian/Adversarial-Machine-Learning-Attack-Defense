"""Fast Gradient Sign Method (FGSM) attack."""

import torch
import torch.nn as nn


def fgsm_attack(model, images, labels, epsilon, device='cuda'):
    """
    Perform FGSM attack.

    Args:
        model: Target model
        images: Input images
        labels: True labels
        epsilon: Perturbation magnitude
        device: Computation device

    Returns:
        Adversarial examples
    """
    images = images.clone().detach().to(device)
    labels = labels.clone().detach().to(device)
    images.requires_grad = True

    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)
    model.zero_grad()
    loss.backward()

    # Create adversarial examples
    perturbation = epsilon * images.grad.sign()
    adv_images = images + perturbation
    adv_images = torch.clamp(adv_images, 0, 1)

    return adv_images.detach()


def targeted_fgsm_attack(model, images, target_labels, epsilon, device='cuda'):
    """
    Perform targeted FGSM attack.

    Args:
        model: Target model
        images: Input images
        target_labels: Target labels to misclassify as
        epsilon: Perturbation magnitude
        device: Computation device

    Returns:
        Adversarial examples
    """
    images = images.clone().detach().to(device)
    target_labels = target_labels.clone().detach().to(device)
    images.requires_grad = True

    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, target_labels)
    model.zero_grad()
    loss.backward()

    # Subtract gradient to move toward target class
    perturbation = epsilon * images.grad.sign()
    adv_images = images - perturbation
    adv_images = torch.clamp(adv_images, 0, 1)

    return adv_images.detach()
