"""DeepFool attack."""

import torch
import torch.nn as nn


def deepfool_attack(model, images, num_classes=10, max_iter=50, overshoot=0.02, device='cuda'):
    """
    Perform DeepFool attack.

    Args:
        model: Target model
        images: Input images
        num_classes: Number of classes
        max_iter: Maximum iterations
        overshoot: Overshoot parameter
        device: Computation device

    Returns:
        Adversarial examples
    """
    images = images.clone().detach().to(device)
    batch_size = images.shape[0]
    adv_images = images.clone()

    for idx in range(batch_size):
        x = images[idx:idx+1].clone()
        x.requires_grad = True

        output = model(x)
        original_pred = output.argmax(dim=1).item()

        for _ in range(max_iter):
            output = model(x)
            current_pred = output.argmax(dim=1).item()

            if current_pred != original_pred:
                break

            # Compute gradients for all classes
            gradients = []
            for k in range(num_classes):
                model.zero_grad()
                if x.grad is not None:
                    x.grad.zero_()
                output[0, k].backward(retain_graph=True)
                gradients.append(x.grad.clone())

            # Find minimum perturbation
            min_pert = float('inf')
            w_opt = None

            f_0 = output[0, original_pred]
            grad_0 = gradients[original_pred]

            for k in range(num_classes):
                if k == original_pred:
                    continue

                f_k = output[0, k]
                grad_k = gradients[k]

                w_k = grad_k - grad_0
                f_k_diff = (f_k - f_0).abs()

                pert = f_k_diff / (torch.norm(w_k.flatten()) + 1e-8)

                if pert < min_pert:
                    min_pert = pert
                    w_opt = w_k

            # Update image
            r = (min_pert + 1e-4) * w_opt / (torch.norm(w_opt.flatten()) + 1e-8)
            x = x + (1 + overshoot) * r
            x = torch.clamp(x, 0, 1).detach()
            x.requires_grad = True

        adv_images[idx] = x.detach()

    return adv_images
