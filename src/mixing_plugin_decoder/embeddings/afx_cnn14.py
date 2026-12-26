# Adapted from https://github.com/csteinmetz1/st-ito (st_ito/models/panns.py)
# which adapts https://github.com/qiuqiangkong/audioset_tagging_cnn (MIT).
"""Cnn14 encoder used by AFx-Rep / ST-ITO parameter embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.augmentation import SpecAugmentation
from torchlibrosa.stft import LogmelFilterBank, Spectrogram


def init_layer(layer: nn.Module) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, "bias") and layer.bias is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn: nn.Module) -> None:
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_batchnorm: bool = True):
        super().__init__()
        self.use_batchnorm = use_batchnorm
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        self.bn2 = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        init_layer(self.conv1)
        init_layer(self.conv2)
        if use_batchnorm:
            init_bn(self.bn1)
            init_bn(self.bn2)

    def forward(self, x: torch.Tensor, pool_size=(2, 2), pool_type: str = "avg") -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == "max":
            return F.max_pool2d(x, kernel_size=pool_size)
        if pool_type == "avg":
            return F.avg_pool2d(x, kernel_size=pool_size)
        raise ValueError(f"Incorrect pool_type {pool_type!r}")


class Cnn14(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        sample_rate: float,
        window_size: int,
        hop_size: int,
        mel_bins: int,
        fmin: float,
        fmax: float,
        use_batchnorm: bool = False,
        input_norm: str = "batchnorm",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.input_norm = input_norm
        self.spectrogram_extractor = Spectrogram(
            n_fft=window_size,
            hop_length=hop_size,
            win_length=window_size,
            window="hann",
            center=True,
            pad_mode="reflect",
            freeze_parameters=True,
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=sample_rate,
            n_fft=window_size,
            n_mels=mel_bins,
            fmin=fmin,
            fmax=fmax,
            ref=1.0,
            amin=1e-10,
            top_db=None,
            freeze_parameters=True,
        )
        self.spec_augmenter = SpecAugmentation(
            time_drop_width=64, time_stripes_num=2, freq_drop_width=8, freq_stripes_num=2
        )
        self.bn0 = nn.BatchNorm2d(mel_bins)
        self.conv_block1 = ConvBlock(1, 64, use_batchnorm=use_batchnorm)
        self.conv_block2 = ConvBlock(64, 128, use_batchnorm=use_batchnorm)
        self.conv_block3 = ConvBlock(128, 256, use_batchnorm=use_batchnorm)
        self.conv_block4 = ConvBlock(256, 512, use_batchnorm=use_batchnorm)
        self.conv_block5 = ConvBlock(512, 1024, use_batchnorm=use_batchnorm)
        self.conv_block6 = ConvBlock(1024, 2048, use_batchnorm=use_batchnorm)
        self.fc_mid = nn.Linear(2048, embed_dim, bias=True)
        self.fc_side = nn.Linear(2048, embed_dim, bias=True)
        init_bn(self.bn0)
        init_layer(self.fc_mid)
        init_layer(self.fc_side)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Waveform (batch, channels, samples) → (mid_embed, side_embed)."""
        batch_size, chs, seq_len = x.size()
        if chs == 2:
            x_mid = (x[:, 0, :] + x[:, 1, :]) / 2
            x_side = (x[:, 0, :] - x[:, 1, :]) / 2
            x = torch.stack([x_mid, x_side], dim=1)
        elif chs != 1:
            raise ValueError(f"Invalid number of channels: {chs}")

        x = x.view(batch_size * chs, seq_len)
        x = self.spectrogram_extractor(x)
        x = self.logmel_extractor(x)

        if self.input_norm == "batchnorm":
            x = x.transpose(1, 3)
            x = self.bn0(x)
            x = x.transpose(1, 3)
        elif self.input_norm == "minmax":
            x = x.clamp(-80, 40.0)
            x = (x + 80) / 120
            x = (x * 2) - 1
        elif self.input_norm != "none":
            raise ValueError(f"Invalid input_norm: {self.input_norm}")

        if self.training:
            x = self.spec_augmenter(x)

        x = self.conv_block1(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block5(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block6(x, pool_size=(1, 1), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = torch.mean(x, dim=3)
        x1, _ = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = x.view(batch_size, chs, -1)

        if chs == 1:
            mid_embed = self.fc_mid(x[:, 0, :])
            return mid_embed, mid_embed
        mid_embed = self.fc_mid(x[:, 0, :])
        side_embed = self.fc_side(x[:, 1, :])
        return mid_embed, side_embed
