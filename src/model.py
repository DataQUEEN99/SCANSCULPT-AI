"""Configurable 2D U-Net architecture for masked MRI slice reconstruction."""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 convolutions with optional BatchNorm and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm)
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

        layers.append(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm)
        )
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Encoder stage: 2x2 max pooling followed by DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels, use_batchnorm=use_batchnorm),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class UpBlock(nn.Module):
    """Decoder stage: upsampling or transposed convolution, skip concatenation, and DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        bilinear: bool = True,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
            )
            conv_in_channels = out_channels + skip_channels
        else:
            self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
            conv_in_channels = out_channels + skip_channels

        self.conv = DoubleConv(conv_in_channels, out_channels, use_batchnorm=use_batchnorm)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet2D(nn.Module):
    """Configurable 2D U-Net for MRI inpainting/reconstruction.

    By default, accepts a 2-channel input tensor `[masked_mri_1ch, binary_mask_1ch]`
    and predicts a 1-channel normalized grayscale reconstruction in [0, 1] via Sigmoid.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        base_filters: int = 32,
        depth: int = 4,
        bilinear: bool = True,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError(f"U-Net depth must be at least 2, got {depth}.")
        if base_filters < 4:
            raise ValueError(f"base_filters must be at least 4, got {base_filters}.")
        if in_channels < 1 or out_channels < 1:
            raise ValueError("in_channels and out_channels must be >= 1.")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_filters = int(base_filters)
        self.depth = int(depth)
        self.bilinear = bool(bilinear)
        self.use_batchnorm = bool(use_batchnorm)

        # Encoder pathway
        self.inc = DoubleConv(self.in_channels, self.base_filters, use_batchnorm=self.use_batchnorm)
        self.encoders = nn.ModuleList()
        encoder_channels: List[int] = [self.base_filters]

        cur_ch = self.base_filters
        for _ in range(self.depth - 1):
            next_ch = cur_ch * 2
            self.encoders.append(DownBlock(cur_ch, next_ch, use_batchnorm=self.use_batchnorm))
            encoder_channels.append(next_ch)
            cur_ch = next_ch

        # Bottleneck
        bottleneck_ch = cur_ch * 2
        self.bottleneck = DownBlock(cur_ch, bottleneck_ch, use_batchnorm=self.use_batchnorm)

        # Decoder pathway (mirroring encoder skip connections in reverse)
        self.decoders = nn.ModuleList()
        dec_in_ch = bottleneck_ch
        for skip_ch in reversed(encoder_channels):
            self.decoders.append(
                UpBlock(
                    in_channels=dec_in_ch,
                    skip_channels=skip_ch,
                    out_channels=skip_ch,
                    bilinear=self.bilinear,
                    use_batchnorm=self.use_batchnorm,
                )
            )
            dec_in_ch = skip_ch

        self.out_conv = nn.Conv2d(self.base_filters, self.out_channels, kernel_size=1)
        self.output_activation = nn.Sigmoid()

    def validate_input(self, x: torch.Tensor) -> None:
        """Validate 4D tensor dimensions, channel count, spatial resolution, and finiteness."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor input, got {type(x).__name__}.")
        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input tensor (B, C, H, W), got {x.ndim}D tensor with shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Model expects {self.in_channels} input channel(s), got {x.shape[1]} (shape {tuple(x.shape)})."
            )
        min_spatial = 2 ** self.depth
        if x.shape[2] < min_spatial or x.shape[3] < min_spatial:
            raise ValueError(
                f"Input spatial dimensions ({x.shape[2]}x{x.shape[3]}) must be at least "
                f"{min_spatial}x{min_spatial} for U-Net depth={self.depth}."
            )
        if not torch.isfinite(x).all():
            raise ValueError("Input tensor contains NaN or Inf values.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.validate_input(x)
        skips: List[torch.Tensor] = []
        feat = self.inc(x)
        skips.append(feat)

        for enc in self.encoders:
            feat = enc(feat)
            skips.append(feat)

        feat = self.bottleneck(feat)

        for dec, skip in zip(self.decoders, reversed(skips)):
            feat = dec(feat, skip)

        logits = self.out_conv(feat)
        return self.output_activation(logits)

    def get_model_config(self) -> Dict[str, Any]:
        """Return serializable architecture hyperparameters."""
        return {
            "architecture": "UNet2D",
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "base_filters": self.base_filters,
            "depth": self.depth,
            "bilinear": self.bilinear,
            "use_batchnorm": self.use_batchnorm,
        }


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total and trainable parameters in a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": int(total), "trainable_parameters": int(trainable)}


def build_model_from_config(config: Dict[str, Any]) -> UNet2D:
    """Instantiate UNet2D from the project configuration dictionary."""
    m_cfg = config.get("model", {})
    return UNet2D(
        in_channels=int(m_cfg.get("in_channels", 2)),
        out_channels=int(m_cfg.get("out_channels", 1)),
        base_filters=int(m_cfg.get("base_filters", 32)),
        depth=int(m_cfg.get("depth", 4)),
        bilinear=bool(m_cfg.get("bilinear", True)),
        use_batchnorm=bool(m_cfg.get("use_batchnorm", True)),
    )
