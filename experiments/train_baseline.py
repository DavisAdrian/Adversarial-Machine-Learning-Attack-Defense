"""Train baseline CNN model."""

import torch
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.cnn import CNN
from src.models.train import train_model, evaluate
from src.utils.data_loader import get_mnist_loaders, get_cifar10_loaders


def main():
    parser = argparse.ArgumentParser(description='Train baseline CNN model')
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10'])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--save-path', type=str, default='models/')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load data
    if args.dataset == 'mnist':
        train_loader, test_loader = get_mnist_loaders(batch_size=args.batch_size)
        model = CNN(num_classes=10, input_channels=1)
    else:
        train_loader, test_loader = get_cifar10_loaders(batch_size=args.batch_size)
        model = CNN(num_classes=10, input_channels=3)

    # Train model
    print(f'Training on {args.dataset.upper()}...')
    model = train_model(model, train_loader, test_loader,
                       epochs=args.epochs, lr=args.lr, device=device)

    # Evaluate
    test_acc = evaluate(model, test_loader, device)
    print(f'Final Test Accuracy: {test_acc:.2f}%')

    # Save model
    os.makedirs(args.save_path, exist_ok=True)
    save_file = os.path.join(args.save_path, f'cnn_{args.dataset}.pth')
    torch.save(model.state_dict(), save_file)
    print(f'Model saved to {save_file}')


if __name__ == '__main__':
    main()
