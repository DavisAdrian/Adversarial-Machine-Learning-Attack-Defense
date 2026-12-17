"""Evaluate defense mechanisms."""

import torch
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.cnn import CNN
from src.utils.data_loader import get_mnist_loaders
from src.utils.metrics import accuracy, attack_success_rate
from src.attacks.fgsm import fgsm_attack
from src.attacks.pgd import pgd_attack
from src.defenses.input_transformation import InputTransformDefense


def main():
    parser = argparse.ArgumentParser(description='Evaluate defense mechanisms')
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--adversarial-model-path', type=str, default=None,
                       help='Path to adversarially trained model')
    parser.add_argument('--epsilon', type=float, default=0.3)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load data
    _, test_loader = get_mnist_loaders(batch_size=args.batch_size)

    # Load standard model
    model = CNN(num_classes=10, input_channels=1)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Get test batch
    images, labels = next(iter(test_loader))
    images, labels = images.to(device), labels.to(device)

    print('=== Baseline Model ===')
    clean_acc = accuracy(model, test_loader, device)
    print(f'Clean Accuracy: {clean_acc:.2f}%')

    # Generate adversarial examples
    adv_fgsm = fgsm_attack(model, images, labels, args.epsilon, device)
    adv_pgd = pgd_attack(model, images, labels, args.epsilon, args.epsilon/4, 10, device)

    with torch.no_grad():
        fgsm_acc = (model(adv_fgsm).argmax(1) == labels).float().mean().item() * 100
        pgd_acc = (model(adv_pgd).argmax(1) == labels).float().mean().item() * 100

    print(f'FGSM Accuracy: {fgsm_acc:.2f}%')
    print(f'PGD Accuracy: {pgd_acc:.2f}%')

    # Evaluate input transformations
    print('\n=== Input Transformation Defenses ===')
    transformations = [
        ['gaussian_blur'],
        ['bit_depth_reduction'],
        ['median_filter'],
        ['gaussian_blur', 'bit_depth_reduction'],
    ]

    for transforms in transformations:
        defense = InputTransformDefense(transforms=transforms)

        # Apply defense to adversarial examples
        defended_fgsm = defense(adv_fgsm)
        defended_pgd = defense(adv_pgd)

        with torch.no_grad():
            def_fgsm_acc = (model(defended_fgsm).argmax(1) == labels).float().mean().item() * 100
            def_pgd_acc = (model(defended_pgd).argmax(1) == labels).float().mean().item() * 100

        print(f'\nDefense: {transforms}')
        print(f'  FGSM Accuracy: {def_fgsm_acc:.2f}%')
        print(f'  PGD Accuracy: {def_pgd_acc:.2f}%')

    # Evaluate adversarially trained model if provided
    if args.adversarial_model_path:
        print('\n=== Adversarially Trained Model ===')
        adv_model = CNN(num_classes=10, input_channels=1)
        adv_model.load_state_dict(torch.load(args.adversarial_model_path, map_location=device))
        adv_model = adv_model.to(device)
        adv_model.eval()

        clean_acc = accuracy(adv_model, test_loader, device)
        print(f'Clean Accuracy: {clean_acc:.2f}%')

        # Generate new adversarial examples against the robust model
        adv_fgsm_robust = fgsm_attack(adv_model, images, labels, args.epsilon, device)
        adv_pgd_robust = pgd_attack(adv_model, images, labels, args.epsilon, args.epsilon/4, 10, device)

        with torch.no_grad():
            fgsm_acc = (adv_model(adv_fgsm_robust).argmax(1) == labels).float().mean().item() * 100
            pgd_acc = (adv_model(adv_pgd_robust).argmax(1) == labels).float().mean().item() * 100

        print(f'FGSM Accuracy: {fgsm_acc:.2f}%')
        print(f'PGD Accuracy: {pgd_acc:.2f}%')


if __name__ == '__main__':
    main()
