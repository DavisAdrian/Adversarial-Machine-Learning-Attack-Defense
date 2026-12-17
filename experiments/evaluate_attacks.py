"""Evaluate different adversarial attacks."""

import torch
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.cnn import CNN
from src.utils.data_loader import get_mnist_loaders, get_cifar10_loaders
from src.utils.metrics import accuracy, attack_success_rate, perturbation_metrics
from src.utils.visualization import plot_adversarial_examples, plot_attack_comparison
from src.attacks.fgsm import fgsm_attack
from src.attacks.pgd import pgd_attack
from src.attacks.bim import bim_attack


def main():
    parser = argparse.ArgumentParser(description='Evaluate adversarial attacks')
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10'])
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--epsilon', type=float, default=0.3)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-samples', type=int, default=1000)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load model
    if args.dataset == 'mnist':
        _, test_loader = get_mnist_loaders(batch_size=args.batch_size)
        model = CNN(num_classes=10, input_channels=1)
    else:
        _, test_loader = get_cifar10_loaders(batch_size=args.batch_size)
        model = CNN(num_classes=10, input_channels=3)

    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Get test batch
    images, labels = next(iter(test_loader))
    images, labels = images[:args.num_samples].to(device), labels[:args.num_samples].to(device)

    # Clean accuracy
    clean_acc = accuracy(model, test_loader, device)
    print(f'Clean Accuracy: {clean_acc:.2f}%')

    # Evaluate attacks
    attacks = {
        'FGSM': lambda img, lbl: fgsm_attack(model, img, lbl, args.epsilon, device),
        'PGD': lambda img, lbl: pgd_attack(model, img, lbl, args.epsilon, args.epsilon/4, 10, device),
        'BIM': lambda img, lbl: bim_attack(model, img, lbl, args.epsilon, args.epsilon/4, 10, device),
    }

    results = {}
    for name, attack_fn in attacks.items():
        print(f'\nEvaluating {name}...')
        adv_images = attack_fn(images, labels)

        # Compute metrics
        with torch.no_grad():
            adv_outputs = model(adv_images)
            adv_preds = adv_outputs.argmax(dim=1)
            adv_acc = (adv_preds == labels).float().mean().item() * 100

        success_rate = attack_success_rate(model, images, adv_images, labels, device)
        pert_metrics = perturbation_metrics(images, adv_images)

        results[name] = {
            'accuracy': adv_acc,
            'success_rate': success_rate
        }

        print(f'  Accuracy under attack: {adv_acc:.2f}%')
        print(f'  Attack success rate: {success_rate:.2f}%')
        print(f'  Perturbation L2: {pert_metrics["L2"]:.4f}')
        print(f'  Perturbation Linf: {pert_metrics["Linf"]:.4f}')

    # Visualize
    print('\nGenerating visualizations...')
    adv_images = fgsm_attack(model, images[:5], labels[:5], args.epsilon, device)
    with torch.no_grad():
        clean_preds = model(images[:5]).argmax(dim=1)
        adv_preds = model(adv_images).argmax(dim=1)

    plot_adversarial_examples(
        images[:5], adv_images,
        clean_preds.cpu().numpy(), adv_preds.cpu().numpy(),
        labels[:5].cpu().numpy(),
        save_path='results/adversarial_examples.png'
    )

    plot_attack_comparison(results, save_path='results/attack_comparison.png')
    print('Done!')


if __name__ == '__main__':
    main()
