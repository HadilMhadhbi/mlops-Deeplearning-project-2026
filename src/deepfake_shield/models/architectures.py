"""Les trois architectures comparées : un CNN de base et deux modèles pré-entraînés.

Chaque modèle reçoit un lot d'images normalisées ``(N, 3, H, W)`` et renvoie un
logit par image ``(N, 1)`` : une valeur positive penche vers « fake ».
"""

from __future__ import annotations

from torch import nn
from torchvision import models

MODEL_NAMES = ("cnn", "mobilenet_v2", "efficientnet_b0")


class BaselineCNN(nn.Module):
    """CNN de référence entraîné de zéro : 3 blocs convolutifs et une tête linéaire."""

    def __init__(self) -> None:
        super().__init__()
        blocks = []
        channels = [3, 32, 64, 128]
        for in_channels, out_channels in zip(channels, channels[1:]):
            blocks += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(channels[-1], 1))

    def forward(self, x):  # noqa: D102 (signature imposée par nn.Module)
        return self.head(self.pool(self.features(x)))


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Construit un modèle de classification binaire.

    Args:
        name: ``cnn``, ``mobilenet_v2`` ou ``efficientnet_b0``.
        pretrained: Charge les poids ImageNet (transfer learning). Sans effet pour ``cnn``.

    Returns:
        Le modèle, avec une sortie à un seul logit.

    Raises:
        ValueError: Si le nom de modèle est inconnu.
    """
    if name == "cnn":
        return BaselineCNN()
    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.last_channel, 1)
        return model
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        return model
    raise ValueError(f"Modèle inconnu : {name}. Choix possibles : {', '.join(MODEL_NAMES)}")
