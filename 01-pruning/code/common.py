"""Shared helpers for the pruning labs: data, model, training, evaluation, counting.

Everything here is deliberately small so the labs run on a laptop CPU / Apple GPU
in a few minutes. The model is a tiny CNN for Fashion-MNIST (28x28 grayscale, 10 classes).
"""
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 01-pruning/
REPO = os.path.dirname(ROOT)
DATA_DIR = os.path.join(REPO, "data")
FIG_DIR = os.path.join(ROOT, "figures")
CKPT = os.path.join(REPO, "data", "baseline.pt")


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_loaders(batch_size=256):
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.2860,), (0.3530,))])
    train = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=tf)
    return (DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0),
            DataLoader(test, batch_size=1024, shuffle=False, num_workers=0))


class SmallCNN(nn.Module):
    """conv(1->c1) -> BN -> ReLU -> pool -> conv(c1->c2) -> BN -> ReLU -> pool -> fc -> fc

    Channel counts are arguments so lab 2 can build a physically smaller (pruned) copy.
    """

    def __init__(self, c1=32, c2=64, hidden=128):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)   # 14 -> 7
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def prunable_layers(model):
    """(name, module) for every conv / linear layer: the weights we prune."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def train(model, loader, device, epochs=1, lr=1e-3, masks=None, log=True):
    """Standard training loop.

    If `masks` is given ({layer_name: 0/1 tensor}), pruned weights are kept at zero:
    the gradient is multiplied by the mask (so dead weights get no update) and the
    weights are re-masked after each step (so optimizer momentum cannot revive them).
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    layers = dict(prunable_layers(model))
    model.train()
    for ep in range(epochs):
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            if masks:
                for name, m in masks.items():
                    layers[name].weight.grad.mul_(m)          # dL/dW = M ⊙ dL/dW'
            opt.step()
            if masks:
                with torch.no_grad():
                    for name, m in masks.items():
                        layers[name].weight.mul_(m)           # W = M ⊙ W
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        if log:
            print(f"  epoch {ep + 1}/{epochs}: loss {loss_sum / total:.4f}, train acc {100 * correct / total:.2f}%")
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def count_params(model, nonzero_only=False):
    tot = 0
    for _, m in prunable_layers(model):
        w = m.weight
        tot += int((w != 0).sum()) if nonzero_only else w.numel()
    return tot


def count_macs(model, input_size=(1, 1, 28, 28)):
    """Multiply-accumulates of conv/linear layers for one image, via forward hooks.

    conv:   MACs = C_out * C_in * K_h * K_w * H_out * W_out   (groups = 1)
    linear: MACs = in_features * out_features
    """
    macs = [0]

    def conv_hook(m, inp, out):
        macs[0] += m.out_channels * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1] \
                   * out.shape[2] * out.shape[3]

    def lin_hook(m, inp, out):
        macs[0] += m.in_features * m.out_features

    hooks = []
    for _, m in prunable_layers(model):
        hooks.append(m.register_forward_hook(conv_hook if isinstance(m, nn.Conv2d) else lin_hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_size, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    return macs[0]


@torch.no_grad()
def latency_ms(model, batch=1, runs=300):
    """Median CPU latency for one batch. CPU on purpose: it behaves like an edge device
    (no sparse acceleration), which is exactly why unstructured pruning gives no speed-up."""
    model = model.to("cpu").eval()
    x = torch.randn(batch, 1, 28, 28)
    for _ in range(30):
        model(x)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return times[len(times) // 2]


def get_baseline(device, train_loader, epochs=4):
    """Train the dense baseline once and cache it, so every lab starts from the same model."""
    model = SmallCNN().to(device)
    if os.path.exists(CKPT):
        model.load_state_dict(torch.load(CKPT, map_location=device))
        return model
    print(f"Training dense baseline ({epochs} epochs)...")
    torch.manual_seed(0)
    train(model, train_loader, device, epochs=epochs)
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save(model.state_dict(), CKPT)
    return model
