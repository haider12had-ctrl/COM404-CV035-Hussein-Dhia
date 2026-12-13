import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


CLASS_NAMES = ["CNV", "DME", "Drusen", "Normal"]


class BaselineCNN(nn.Module):
    """3-block CNN built from scratch for 1-channel 28x28 OCTMNIST images."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: (B, 1, 28, 28) -> (B, 32, 14, 14)
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: (B, 32, 14, 14) -> (B, 64, 7, 7)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: (B, 64, 7, 7) -> (B, 128, 3, 3) -> GAP (B, 128, 1, 1)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class PretrainedResNet18(nn.Module):
    """Fine-tuned ResNet-18 pretrained on ImageNet, adapted for 1-channel OCTMNIST."""

    def __init__(self, num_classes: int = 4, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Repeat single grayscale channel to 3 channels for ImageNet-pretrained stem
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.backbone(x)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    dummy = torch.randn(2, 1, 28, 28)

    baseline = BaselineCNN(num_classes=4)
    out_b = baseline(dummy)
    print(
        f"BaselineCNN        | trainable params: {count_trainable_params(baseline):,} "
        f"(total: {count_total_params(baseline):,}) | output shape: {tuple(out_b.shape)}"
    )

    resnet = PretrainedResNet18(num_classes=4, pretrained=True)
    out_r = resnet(dummy)
    print(
        f"PretrainedResNet18 | trainable params: {count_trainable_params(resnet):,} "
        f"(total: {count_total_params(resnet):,}) | output shape: {tuple(out_r.shape)}"
    )
