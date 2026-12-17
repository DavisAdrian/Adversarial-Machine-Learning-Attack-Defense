"""Adversarial training defense."""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from ..attacks.fgsm import fgsm_attack
from ..attacks.pgd import pgd_attack


def adversarial_training(model, train_loader, val_loader, epochs=10, lr=0.001,
                         epsilon=0.3, attack_type='fgsm', device='cuda'):
    """
    Train model with adversarial examples.

    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Number of epochs
        lr: Learning rate
        epsilon: Perturbation magnitude for attacks
        attack_type: Type of attack ('fgsm' or 'pgd')
        device: Computation device

    Returns:
        Adversarially trained model
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
            images, labels = images.to(device), labels.to(device)

            # Generate adversarial examples
            model.eval()
            if attack_type == 'fgsm':
                adv_images = fgsm_attack(model, images, labels, epsilon, device)
            else:
                adv_images = pgd_attack(model, images, labels, epsilon,
                                       epsilon/4, 10, device)
            model.train()

            # Combine clean and adversarial examples
            combined_images = torch.cat([images, adv_images], dim=0)
            combined_labels = torch.cat([labels, labels], dim=0)

            # Training step
            optimizer.zero_grad()
            outputs = model(combined_images)
            loss = criterion(outputs, combined_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += combined_labels.size(0)
            correct += predicted.eq(combined_labels).sum().item()

        train_acc = 100. * correct / total
        print(f'Epoch {epoch+1}: Loss={running_loss/len(train_loader):.4f}, '
              f'Train Acc={train_acc:.2f}%')

    return model
