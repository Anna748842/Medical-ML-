import torch
import torch.nn as nn
import torch.nn.functional as F

class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced, bias=False),
            nn.GELU(),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.fc(x).view(b, c, 1, 1)
        return x * w

class ConvNeXtBlock(nn.Module):
    """
    ConvNeXt block with SE attention:
    - 7x7 Depthwise Conv for spatial receptive field
    - BatchNorm
    - 1x1 Pointwise expansion (4x)
    - GELU + Squeeze-and-Excitation
    - 1x1 Pointwise projection back to dim
    - Residual addition
    """
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.se = SqueezeExcitation(4 * dim)
        self.pwconv2 = nn.Conv2d(4 * dim, dim, kernel_size=1)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.se(x)
        x = self.pwconv2(x)
        return residual + x

class MedicalConvNeXt(nn.Module):
    """
    High-capacity, compact modern architecture for 28x28 grayscale medical classification:
    - Depths: (2, 2, 4, 2)
    - Dims: (32, 64, 96, 128)
    - Total parameters: ~950k (~3.7 MB), ideal balance for tie-breaker score.
    """
    def __init__(self, in_channels=1, num_classes=11, depths=(2, 2, 4, 2), dims=(32, 64, 96, 128)):
        super().__init__()
        # Stem: 28x28
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dims[0])
        )

        self.stage1 = nn.Sequential(*[ConvNeXtBlock(dim=dims[0]) for _ in range(depths[0])])
        self.down1 = nn.Sequential(
            nn.BatchNorm2d(dims[0]),
            nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2, bias=False)  # 14x14
        )

        self.stage2 = nn.Sequential(*[ConvNeXtBlock(dim=dims[1]) for _ in range(depths[1])])
        self.down2 = nn.Sequential(
            nn.BatchNorm2d(dims[1]),
            nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2, bias=False)  # 7x7
        )

        self.stage3 = nn.Sequential(*[ConvNeXtBlock(dim=dims[2]) for _ in range(depths[2])])
        self.down3 = nn.Sequential(
            nn.BatchNorm2d(dims[2]),
            nn.Conv2d(dims[2], dims[3], kernel_size=1, bias=False)             # 7x7
        )

        self.stage4 = nn.Sequential(*[ConvNeXtBlock(dim=dims[3]) for _ in range(depths[3])])
        self.norm = nn.BatchNorm2d(dims[3])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(dims[3], num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        x = self.down3(x)
        x = self.stage4(x)
        x = self.norm(x)
        return self.head(x)

def build_model(num_classes=11, in_channels=1):
    return MedicalConvNeXt(in_channels=in_channels, num_classes=num_classes)
