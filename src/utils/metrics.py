"""Evaluation metrics for adversarial robustness."""

import torch
from sklearn.metrics import confusion_matrix


def accuracy(model, data_loader, device='cuda'):
    """Compute accuracy on a dataset."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return 100. * correct / total


def attack_success_rate(model, clean_images, adv_images, labels, device='cuda'):
    """
    Compute attack success rate.

    Args:
        model: Target model
        clean_images: Original images
        adv_images: Adversarial images
        labels: True labels
        device: Computation device

    Returns:
        Attack success rate (%)
    """
    model.eval()
    clean_images = clean_images.to(device)
    adv_images = adv_images.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        clean_preds = model(clean_images).argmax(dim=1)
        adv_preds = model(adv_images).argmax(dim=1)

    # Attack succeeds if prediction changes from correct to incorrect
    correct_clean = clean_preds == labels
    incorrect_adv = adv_preds != labels
    successful_attacks = correct_clean & incorrect_adv

    return 100. * successful_attacks.sum().item() / correct_clean.sum().item()


def perturbation_metrics(clean_images, adv_images):
    """
    Compute perturbation metrics.

    Args:
        clean_images: Original images
        adv_images: Adversarial images

    Returns:
        Dictionary of metrics (L0, L2, Linf)
    """
    diff = (adv_images - clean_images).view(clean_images.size(0), -1)

    l0 = (diff.abs() > 1e-8).float().sum(dim=1).mean().item()
    l2 = torch.norm(diff, p=2, dim=1).mean().item()
    linf = diff.abs().max(dim=1)[0].mean().item()

    return {
        'L0': l0,
        'L2': l2,
        'Linf': linf
    }


def robustness_curve(model, attack_fn, data_loader, epsilons, device='cuda'):
    """
    Compute accuracy at different epsilon values.

    Args:
        model: Target model
        attack_fn: Attack function (takes model, images, labels, epsilon)
        data_loader: Data loader
        epsilons: List of epsilon values
        device: Computation device

    Returns:
        List of accuracies for each epsilon
    """
    accuracies = []

    for eps in epsilons:
        correct = 0
        total = 0

        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            adv_images = attack_fn(model, images, labels, eps, device)

            with torch.no_grad():
                outputs = model(adv_images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        accuracies.append(100. * correct / total)

    return accuracies


def get_confusion_matrix(model, data_loader, device='cuda'):
    """Get confusion matrix for model predictions."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return confusion_matrix(all_labels, all_preds)
