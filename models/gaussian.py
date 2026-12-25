import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Union, Optional


def gaussian_smooth_1d(sequence: Union[np.ndarray, torch.Tensor], 
                       sigma: float = 1.0,
                       kernel_size: Optional[int] = None,
                       preserve_range: bool = True,
                       keep_bf16: bool = True) -> Union[np.ndarray, torch.Tensor]:
    """
    Apply Gaussian smoothing to 1D sequences with bf16 optimization.
    
    Args:
        sequence: Input 1D or 2D tensor/array to smooth (L) or (B, L)
        sigma: Standard deviation for Gaussian kernel
        kernel_size: Size of the kernel (auto-calculated if None)
        preserve_range: Whether to clamp output to input range
        keep_bf16: Whether to keep bf16 precision throughout computation
    
    Returns:
        Smoothed tensor/array of same type as input
    """
    if isinstance(sequence, np.ndarray):
        # Convert to tensor, process, then convert back
        tensor_input = torch.from_numpy(sequence).float()
        result = _gaussian_smooth_1d(tensor_input, sigma, kernel_size, preserve_range, keep_bf16=False)
        return result.numpy()
    else:
        return _gaussian_smooth_1d(sequence, sigma, kernel_size, preserve_range, keep_bf16)


def _gaussian_smooth_1d(x: torch.Tensor,
                        sigma: float, 
                        kernel_size: Optional[int], 
                        preserve_range: bool,
                        keep_bf16: bool = True) -> torch.Tensor:
    """Internal PyTorch implementation for 1D sequences with bf16 optimization."""
    
    original_device = x.device
    original_dtype = x.dtype
    is_bf16 = original_dtype == torch.bfloat16
    
    if is_bf16 and keep_bf16:
        compute_dtype = torch.bfloat16
        kernel_size_multiplier = 4
    else:
        compute_dtype = torch.float32
        kernel_size_multiplier = 6
        if x.dtype != torch.float32:
            x = x.float()
    
    original_shape = x.shape
    if preserve_range:
        if is_bf16:
            orig_min, orig_max = x.float().min(), x.float().max()
        else:
            orig_min, orig_max = x.min(), x.max()
    
    # Ensure input is 3D: (B, C, L)
    if x.dim() == 1:  # (L) -> (1, 1, L)
        x = x.unsqueeze(0).unsqueeze(0)
        squeeze_dims = [0, 1]
    elif x.dim() == 2:  # (B, L) -> (B, 1, L)
        x = x.unsqueeze(1)
        squeeze_dims = [1]
    elif x.dim() == 3:
        squeeze_dims = []
    else:
        raise ValueError(f"Input tensor must be 1D, 2D, or 3D, got {x.dim()}D")
    
    # Build 1D Gaussian kernel
    if kernel_size is None:
        kernel_size = int(kernel_size_multiplier * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
    
    if is_bf16 and keep_bf16:
        kernel_size = min(kernel_size, 15)
    
    # Validate kernel size
    if kernel_size % 2 == 0:
        raise ValueError("Kernel size must be odd")
    
    kernel = _create_gaussian_kernel_1d_mixed_precision(
        kernel_size, sigma, x.device, compute_dtype
    )
    kernel = kernel.repeat(x.shape[1], 1, 1)
    
    # Apply convolution
    # # reflect padding
    # padding = kernel_size // 2
    # x_padded = F.pad(x, (padding, padding), mode='reflect')
    # smoothed = F.conv1d(x_padded, kernel, groups=x.shape[1])

    # # replicate padding
    # padding = kernel_size // 2
    # x_padded = F.pad(x, (padding, padding), mode='replicate')
    # smoothed = F.conv1d(x_padded, kernel, groups=x.shape[1])

    # self padding: each position uses its own value for padding
    padding = kernel_size // 2
    batch_size, channels, length = x.shape
    # Create window indices for each position: [i-padding, ..., i+padding]
    offsets = torch.arange(-padding, padding + 1, device=x.device)  # [kernel_size]
    center_indices = torch.arange(length, device=x.device)  # [length]
    window_indices = center_indices.unsqueeze(1) + offsets.unsqueeze(0)  # [length, kernel_size]
    # Replace out-of-bound indices with center index (self-padding)
    window_indices = torch.where((window_indices >= 0) & (window_indices < length),
                                  window_indices, center_indices.unsqueeze(1))
    # Gather values and apply kernel
    x_gathered = x[:, :, window_indices]  # [B, C, length, kernel_size]
    smoothed = (x_gathered * kernel.view(1, channels, 1, kernel_size)).sum(dim=-1)  # [B, C, length]
    
    # Restore original dimensions
    for dim in reversed(squeeze_dims):
        smoothed = smoothed.squeeze(dim)
    
    if preserve_range and orig_min < orig_max:
        if is_bf16 and keep_bf16:
            # Clamping in bf16 can lose precision; cast to float32 first
            smoothed_float = smoothed.float()
            smoothed_float = torch.clamp(smoothed_float, orig_min.float(), orig_max.float())
            smoothed = smoothed_float.to(compute_dtype)
        else:
            smoothed = torch.clamp(smoothed, orig_min, orig_max)
    
    # Restore original dtype
    if smoothed.dtype != original_dtype:
        smoothed = smoothed.to(original_dtype)
    
    return smoothed


def _create_gaussian_kernel_1d_mixed_precision(kernel_size: int,
                                             sigma: float,
                                             device: torch.device,
                                             target_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Create a 1D Gaussian kernel with mixed precision support."""
    if sigma <= 0:
        raise ValueError("Sigma must be positive")
    
    coords = torch.arange(kernel_size, dtype=torch.float32, device=device) - kernel_size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    
    # Normalize
    kernel_1d = kernel_1d / kernel_1d.sum()
    
    kernel_1d = kernel_1d.to(target_dtype)
    
    return kernel_1d.unsqueeze(0).unsqueeze(0)