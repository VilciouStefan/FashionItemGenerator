"""MobileNetV3 Small architecture and image normalization."""
import torch
from torch import nn
from torchvision import models, transforms

from config import CLASSES, IMAGE_SIZE


def make_model(pretrained=False):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    # Freeze convolutional features; train only the small classifier.
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model


def image_transform(training=False):
    operations = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if training:
        operations.append(transforms.RandomHorizontalFlip())
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(operations)


def get_device(force_cpu=False):
    return torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != CLASSES:
        raise ValueError("Model classes do not match config.py. Retrain the model.")
    model = make_model()
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
