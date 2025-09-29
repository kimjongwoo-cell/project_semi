import torch
import torch.nn as nn
import torchvision.models as models


class BeamClassifier(nn.Module):

    def __init__(self, encoder, num_features, num_classes):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x):
        x = self.encoder(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def build_model(encoder_name: str, num_classes: int, in_channels: int = 1, pretrained: bool = True, freeze_encoder: bool = True):
    encoder = None
    num_features = 0
    weights = 'DEFAULT' if pretrained else None

    if encoder_name == 'resnet18':
        encoder = models.resnet18(weights=weights)
        num_features = encoder.fc.in_features
        encoder.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        encoder.maxpool = nn.Identity()
        encoder.fc = nn.Identity()

    elif encoder_name == 'efficientnet_b0':
        encoder = models.efficientnet_b0(weights=weights)
        num_features = encoder.classifier[1].in_features
        encoder.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        encoder.classifier = nn.Identity()

    elif encoder_name == 'mobilenet_v3_small':
        encoder = models.mobilenet_v3_small(weights=weights)
        num_features = encoder.classifier[0].in_features
        encoder.features[0][0] = nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False)
        encoder.classifier = nn.Identity()
        encoder = nn.Sequential(
            encoder.features,
            encoder.avgpool
        )

    else:
        raise ValueError(f"Unknown encoder: {encoder_name}")

    if freeze_encoder:
        for param in encoder.parameters():
            param.requires_grad = False

    model = BeamClassifier(encoder, num_features, num_classes)
    return model

def get_encoder_feature_dim(encoder_name: str) -> int:
    if encoder_name == 'resnet18':
        return 512
    elif encoder_name == 'efficientnet_b0':
        return 1280
    elif encoder_name == 'mobilenet_v3_small':
        return 576
    else:
        raise ValueError(f"Unknown encoder: {encoder_name}")

class FeatureClassifier(nn.Module):
    def __init__(self, num_features: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.classifier(x)