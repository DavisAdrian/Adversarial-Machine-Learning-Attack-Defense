"""Input transformation defenses."""

import torch
import torch.nn.functional as F
import numpy as np


def jpeg_compression(images, quality=75):
    """
    Apply JPEG compression as defense.
    Note: Requires PIL for actual JPEG compression.
    This is a differentiable approximation.

    Args:
        images: Input images (B, C, H, W)
        quality: JPEG quality (1-100)

    Returns:
        Compressed images
    """
    # Simplified differentiable approximation
    factor = (100 - quality) / 100.0
    noise = torch.randn_like(images) * factor * 0.1
    compressed = images + noise
    return torch.clamp(compressed, 0, 1)


def gaussian_blur(images, kernel_size=3, sigma=1.0):
    """
    Apply Gaussian blur as defense.

    Args:
        images: Input images (B, C, H, W)
        kernel_size: Size of Gaussian kernel
        sigma: Standard deviation

    Returns:
        Blurred images
    """
    channels = images.shape[1]

    # Create Gaussian kernel
    x = torch.arange(kernel_size) - kernel_size // 2
    x = x.float()
    kernel_1d = torch.exp(-x**2 / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d.unsqueeze(0) * kernel_1d.unsqueeze(1)
    kernel = kernel_2d.expand(channels, 1, kernel_size, kernel_size)
    kernel = kernel.to(images.device)

    padding = kernel_size // 2
    blurred = F.conv2d(images, kernel, padding=padding, groups=channels)

    return blurred


def bit_depth_reduction(images, bits=4):
    """
    Reduce bit depth of images.

    Args:
        images: Input images (0-1 range)
        bits: Target bit depth

    Returns:
        Quantized images
    """
    levels = 2 ** bits
    quantized = torch.round(images * (levels - 1)) / (levels - 1)
    return quantized


def random_resizing(images, scale_range=(0.9, 1.1)):
    """
    Apply random resizing as defense.

    Args:
        images: Input images (B, C, H, W)
        scale_range: Range of scaling factors

    Returns:
        Resized images (back to original size)
    """
    B, C, H, W = images.shape
    scale = np.random.uniform(*scale_range)
    new_H, new_W = int(H * scale), int(W * scale)

    # Resize down/up then back to original
    resized = F.interpolate(images, size=(new_H, new_W), mode='bilinear',
                           align_corners=False)
    restored = F.interpolate(resized, size=(H, W), mode='bilinear',
                            align_corners=False)

    return restored


def median_filter(images, kernel_size=3):
    """
    Apply median filter as defense.

    Args:
        images: Input images (B, C, H, W)
        kernel_size: Filter kernel size

    Returns:
        Filtered images
    """
    B, C, H, W = images.shape
    padding = kernel_size // 2

    # Unfold to get patches
    unfolded = F.unfold(images, kernel_size, padding=padding)
    unfolded = unfolded.view(B, C, kernel_size**2, H, W)

    # Take median
    filtered = unfolded.median(dim=2)[0]

    return filtered


class InputTransformDefense:
    """Wrapper class for combining multiple input transformations."""

    def __init__(self, transforms=None):
        """
        Args:
            transforms: List of transformation names to apply
        """
        self.transforms = transforms or ['gaussian_blur', 'bit_depth_reduction']
        self.transform_fns = {
            'jpeg_compression': jpeg_compression,
            'gaussian_blur': gaussian_blur,
            'bit_depth_reduction': bit_depth_reduction,
            'random_resizing': random_resizing,
            'median_filter': median_filter,
        }

    def __call__(self, images):
        """Apply all transforms sequentially."""
        for transform_name in self.transforms:
            if transform_name in self.transform_fns:
                images = self.transform_fns[transform_name](images)
        return images
