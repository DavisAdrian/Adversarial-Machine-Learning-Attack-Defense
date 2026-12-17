"""Defensive distillation defense."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm


def soft_labels(logits, temperature):
    """Convert logits to soft labels using temperature."""
    return F.softmax(logits / temperature, dim=1)


def distillation_loss(student_logits, teacher_soft_labels, true_labels,
                      temperature, alpha=0.5):
    """
    Compute distillation loss.

    Args:
        student_logits: Student model outputs
        teacher_soft_labels: Soft labels from teacher
        true_labels: Ground truth labels
        temperature: Temperature for softmax
        alpha: Weight for soft label loss

    Returns:
        Combined loss
    """
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        teacher_soft_labels,
        reduction='batchmean'
    ) * (temperature ** 2)

    hard_loss = F.cross_entropy(student_logits, true_labels)

    return alpha * soft_loss + (1 - alpha) * hard_loss


def train_teacher(model, train_loader, epochs=10, lr=0.001, temperature=20.0, device='cuda'):
    """
    Train teacher model with high temperature.

    Args:
        model: Teacher model
        train_loader: Training data
        epochs: Number of epochs
        lr: Learning rate
        temperature: Softmax temperature
        device: Computation device

    Returns:
        Trained teacher model
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for images, labels in tqdm(train_loader, desc=f'Teacher Epoch {epoch+1}'):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images) / temperature
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    return model


def train_student(student_model, teacher_model, train_loader, epochs=10,
                  lr=0.001, temperature=20.0, alpha=0.5, device='cuda'):
    """
    Train student model using teacher's soft labels.

    Args:
        student_model: Student model to train
        teacher_model: Trained teacher model
        train_loader: Training data
        epochs: Number of epochs
        lr: Learning rate
        temperature: Distillation temperature
        alpha: Weight for soft loss
        device: Computation device

    Returns:
        Trained student model
    """
    student_model = student_model.to(device)
    teacher_model = teacher_model.to(device)
    teacher_model.eval()

    optimizer = optim.Adam(student_model.parameters(), lr=lr)

    for epoch in range(epochs):
        student_model.train()
        for images, labels in tqdm(train_loader, desc=f'Student Epoch {epoch+1}'):
            images, labels = images.to(device), labels.to(device)

            # Get teacher soft labels
            with torch.no_grad():
                teacher_logits = teacher_model(images)
                teacher_soft = soft_labels(teacher_logits, temperature)

            # Train student
            optimizer.zero_grad()
            student_logits = student_model(images)
            loss = distillation_loss(student_logits, teacher_soft, labels,
                                    temperature, alpha)
            loss.backward()
            optimizer.step()

    return student_model
