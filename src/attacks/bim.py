"""Basic Iterative Method (BIM) attack."""

import torch
import torch.nn as nn


def bim_attack(model, images, labels, epsilon, alpha, num_iter, device='cuda'):
    """
    Perform Basic Iterative Method (BIM) attack.
    Also known as I-FGSM (Iterative FGSM).

    Args:
        model: Target model
        images: Input images
        labels: True labels
        epsilon: Maximum perturbation
        alpha: Step size per iteration
        num_iter: Number of iterations
        device: Computation device

    Returns:
        Adversarial examples
    """
    images = images.clone().detach().to(device)
    labels = labels.clone().detach().to(device)
    original_images = images.clone()
    adv_images = images.clone()

    for _ in range(num_iter):
        adv_images.requires_grad = True
        outputs = model(adv_images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        model.zero_grad()
        loss.backward()

        # FGSM step
        adv_images = adv_images + alpha * adv_images.grad.sign()

        # Clip to epsilon ball around original
        perturbation = torch.clamp(adv_images - original_images, -epsilon, epsilon)
        adv_images = torch.clamp(original_images + perturbation, 0, 1).detach()

    return adv_images


def targeted_bim_attack(model, images, target_labels, epsilon, alpha, num_iter, device='cuda'):
    """
    Perform targeted BIM attack.

    Args:
        model: Target model
        images: Input images
        target_labels: Target labels
        epsilon: Maximum perturbation
        alpha: Step size per iteration
        num_iter: Number of iterations
        device: Computation device

    Returns:
        Adversarial examples
    """
    images = images.clone().detach().to(device)
    target_labels = target_labels.clone().detach().to(device)
    original_images = images.clone()
    adv_images = images.clone()

    for _ in range(num_iter):
        adv_images.requires_grad = True
        outputs = model(adv_images)
        loss = nn.CrossEntropyLoss()(outputs, target_labels)
        model.zero_grad()
        loss.backward()

        # Subtract gradient for targeted attack
        adv_images = adv_images - alpha * adv_images.grad.sign()
        perturbation = torch.clamp(adv_images - original_images, -epsilon, epsilon)
        adv_images = torch.clamp(original_images + perturbation, 0, 1).detach()

    return adv_images
