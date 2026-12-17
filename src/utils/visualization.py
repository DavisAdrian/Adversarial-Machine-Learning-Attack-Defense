"""Visualization utilities for adversarial examples."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_adversarial_examples(clean_images, adv_images, clean_preds, adv_preds,
                              labels, num_examples=5, save_path=None):
    """
    Plot clean vs adversarial examples side by side.

    Args:
        clean_images: Original images
        adv_images: Adversarial images
        clean_preds: Predictions on clean images
        adv_preds: Predictions on adversarial images
        labels: True labels
        num_examples: Number of examples to plot
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(3, num_examples, figsize=(2*num_examples, 6))

    for i in range(num_examples):
        # Clean image
        img = clean_images[i].cpu().numpy()
        if img.shape[0] == 1:
            img = img.squeeze()
        else:
            img = img.transpose(1, 2, 0)

        axes[0, i].imshow(img, cmap='gray' if len(img.shape) == 2 else None)
        axes[0, i].set_title(f'Clean: {clean_preds[i]}')
        axes[0, i].axis('off')

        # Adversarial image
        adv = adv_images[i].cpu().numpy()
        if adv.shape[0] == 1:
            adv = adv.squeeze()
        else:
            adv = adv.transpose(1, 2, 0)

        axes[1, i].imshow(adv, cmap='gray' if len(adv.shape) == 2 else None)
        axes[1, i].set_title(f'Adv: {adv_preds[i]}')
        axes[1, i].axis('off')

        # Perturbation (magnified)
        pert = (adv_images[i] - clean_images[i]).cpu().numpy()
        if pert.shape[0] == 1:
            pert = pert.squeeze()
        else:
            pert = pert.transpose(1, 2, 0)
        pert = (pert - pert.min()) / (pert.max() - pert.min() + 1e-8)

        axes[2, i].imshow(pert, cmap='hot' if len(pert.shape) == 2 else None)
        axes[2, i].set_title(f'True: {labels[i]}')
        axes[2, i].axis('off')

    axes[0, 0].set_ylabel('Clean', fontsize=12)
    axes[1, 0].set_ylabel('Adversarial', fontsize=12)
    axes[2, 0].set_ylabel('Perturbation', fontsize=12)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_robustness_curve(epsilons, accuracies, attack_name='Attack', save_path=None):
    """
    Plot accuracy vs epsilon curve.

    Args:
        epsilons: List of epsilon values
        accuracies: List of accuracies
        attack_name: Name of attack for title
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 6))
    plt.plot(epsilons, accuracies, 'b-o', linewidth=2, markersize=8)
    plt.xlabel('Epsilon', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(f'Model Robustness under {attack_name}', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(cm, class_names=None, save_path=None):
    """
    Plot confusion matrix heatmap.

    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 8))

    if class_names is None:
        class_names = [str(i) for i in range(len(cm))]

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_attack_comparison(results_dict, save_path=None):
    """
    Plot comparison of different attacks.

    Args:
        results_dict: Dictionary {attack_name: {'accuracy': float, 'success_rate': float}}
        save_path: Path to save figure
    """
    attacks = list(results_dict.keys())
    accuracies = [results_dict[a]['accuracy'] for a in attacks]
    success_rates = [results_dict[a]['success_rate'] for a in attacks]

    x = np.arange(len(attacks))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color='steelblue')
    bars2 = ax.bar(x + width/2, success_rates, width, label='Attack Success Rate', color='coral')

    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('Attack Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(attacks)
    ax.legend()
    ax.set_ylim(0, 100)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
