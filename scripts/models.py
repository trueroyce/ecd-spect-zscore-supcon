"""3D ResNet-18 encoder and 512-to-256-to-128 projection head."""

import torch.nn as nn
import torch.nn.functional as F

__all__ = ["BasicBlock3D", "ResNet3D18", "SupConModel", "build_model", "ENCODER_DIM"]

ENCODER_DIM = 512


class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet3D18(nn.Module):
    """3D ResNet-18: (B, C, D, H, W) input to (B, 512) features."""

    def __init__(self, in_channels=1):
        super().__init__()
        self.in_ch = 64
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d(1)

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, out_ch, num_blocks, stride):
        downsample = None
        if stride != 1 or self.in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch),
            )
        layers = [BasicBlock3D(self.in_ch, out_ch, stride, downsample)]
        self.in_ch = out_ch
        for _ in range(1, num_blocks):
            layers.append(BasicBlock3D(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.avgpool(x).flatten(1)


class SupConModel(nn.Module):
    """Encoder and projection head with L2-normalized projections."""

    def __init__(self, encoder, encoder_dim=ENCODER_DIM, feature_dim=128):
        super().__init__()
        self.encoder = encoder
        self.projection_head = nn.Sequential(
            nn.Linear(encoder_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, feature_dim),
        )

    def forward(self, x):
        return F.normalize(self.projection_head(self.encoder(x)), dim=1)


_ENCODERS = {"resnet18": (ResNet3D18, ENCODER_DIM)}


def build_model(name="resnet18", in_channels=1, feature_dim=128):
    """Build a 3D ResNet-18 SupCon model for the specified channel count."""
    key = name.lower()
    if key not in _ENCODERS:
        raise ValueError(f"Unknown model {name}; supported: {sorted(_ENCODERS)}.")
    cls, dim = _ENCODERS[key]
    return SupConModel(cls(in_channels=in_channels), encoder_dim=dim, feature_dim=feature_dim)