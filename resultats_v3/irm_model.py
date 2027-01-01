import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision import models

IMG = 224

def chest_wall_row(a):
    """Première ligne où le corps devient nettement plus étroit que le thorax."""
    fg = a[:, :226] > 18
    width = np.array([np.ptp(r.nonzero()[0]) / 225 if r.sum() > 3 else 0 for r in fg])
    for y in range(20, 200):
        if np.median(width[y:y + 15]) < 0.80:
            return y
    return 0

def preprocess(img, crop=True):
    img = img.convert("L")
    if img.height != 311:
        img = img.resize((227, 311))
    a = np.array(img)
    a[297:, :140] = 0                      # texte en bas à gauche
    a[278:, 145:] = 0                      # texte en bas à droite
    top = max(0, chest_wall_row(a) - 25) if crop else 0
    part = Image.fromarray(a[top:, :226])
    side = max(part.size)
    square = Image.new("L", (side, side), 0)
    square.paste(part, ((side - part.width) // 2, (side - part.height) // 2))
    return np.array(square.resize((IMG, IMG), Image.BILINEAR))

def to_tensor(arrays):
    return torch.from_numpy(np.stack(arrays)).float().unsqueeze(1) / 255

def small_cnn():
    """CNN from scratch. GroupNorm : même comportement en entraînement et en évaluation."""
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o),
                             nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 128))

class Encoder(nn.Module):
    """EfficientNet-B0 gelé : 1 canal, normalisation ImageNet."""
    def __init__(self, pretrained=False):
        super().__init__()
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = models.efficientnet_b0(weights=w).features.eval()
        self.features.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.features((x.repeat(1, 3, 1, 1) - self.mean) / self.std)

    def train(self, mode=True):
        return super().train(False)          # BatchNorm toujours gelé

    def unfreeze_last(self):
        """Dégèle le dernier bloc MBConv et la convolution finale."""
        self.features[7:].requires_grad_(True)

class LinearHead(nn.Module):
    def __init__(self, dim, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(drop), nn.Linear(dim, 4))

    def forward(self, z):
        return self.net(z)

class AttentionMIL(nn.Module):
    """Un sein = un sac de coupes ; l'attention apprend quelles coupes comptent."""
    def __init__(self, dim=1280, hidden=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.5))
        self.v, self.u = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.w, self.out = nn.Linear(hidden, 1), nn.Linear(hidden, 4)

    def forward(self, z):
        h = self.proj(z)
        a = torch.softmax(self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))), dim=0)
        return self.out((a * h).sum(0, keepdim=True)), a.squeeze(1)

def build(name, pretrained=False):
    if name == "cnn":
        return small_cnn(), LinearHead(128)
    encoder = Encoder(pretrained)
    return encoder, (AttentionMIL() if name == "mil" else LinearHead(1280))

def bag_probs(name, head, z):
    """Probabilités d'un sein à partir des vecteurs de ses coupes."""
    if name == "mil":
        return head(z)[0].softmax(1)[0]
    return head(z).softmax(1).mean(0)

def gradcam(name, encoder, head, x):
    """x : coupes d'un même sein. Retourne probabilités et cartes d'activation."""
    maps = encoder(x.requires_grad_(True))
    probs = bag_probs(name, head, maps.mean((2, 3)))
    grad = torch.autograd.grad(probs[probs.argmax()], maps)[0]
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * maps).sum(1, keepdim=True))
    cam = nn.functional.interpolate(cam, size=(IMG, IMG), mode="bilinear")[:, 0]
    cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
    return probs.detach().cpu().numpy(), cam.detach().cpu().numpy()
