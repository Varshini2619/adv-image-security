"""Shared helpers: model, data loaders, device.

Normalisation lives INSIDE the model so that attacks work on raw [0,1] pixels.
This keeps epsilon = 8/255 meaningful and is what torchattacks expects.
"""
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms, datasets

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def make_model():
    """ResNet-18 adapted for 32x32 images (3x3 stem, no max-pool)."""
    m = torchvision.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return nn.Sequential(Normalize(), m)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_loaders(batch_size=256, root="data", workers=2):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),          # pixels in [0,1]; no normalisation here
    ])
    test_tf = transforms.ToTensor()
    train = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    test = datasets.CIFAR10(root, train=False, download=True, transform=test_tf)
    kw = dict(num_workers=workers, pin_memory=torch.cuda.is_available())
    return (
        torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True, **kw),
        torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False, **kw),
    )


@torch.no_grad()
def accuracy(model, loader, device, max_batches=None):
    model.eval()
    correct = total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total
