"""
train_efficientnet.py — Step 4c: transfer learning with a pretrained EfficientNet-B0.

What this file does:
1. Loads an EfficientNet-B0 that was already trained on ImageNet (1,000 classes).
2. Replaces its last layer with a new one that has 5 outputs (our weather classes).
3. Phase 1: trains ONLY the classifier for 5 epochs (the rest is frozen).
4. Phase 2: unfreezes the whole network and fine-tunes it for 10 more
   epochs with a smaller learning rate.
5. Saves the best weights (highest validation accuracy) as best_efficientnet.pth.

Why EfficientNet-B0?
EfficientNet is a family of networks that grows depth, width and image
size together in a balanced way. B0 is the smallest of the family, so
it is fast on a CPU — and it still gets very good accuracy for its size.

Why two phases?
The pretrained network already knows how to see edges, shapes and
textures. In phase 1 we keep that knowledge and only teach the new
classifier what our 5 weather classes look like. In phase 2 we let
the whole network adjust a little, with a small learning rate so it
does not forget what it already knows.

How to run it (from cmd, inside the WEATHER folder):
    python code/train_efficientnet.py

You must run prepare_data.py first, so the prepared/ folder exists.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# New torchvision (0.13+) uses weights=..., old versions use pretrained=...
# This try/except keeps the code working with both.
try:
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    _USE_NEW_API = True
except ImportError:
    from torchvision.models import efficientnet_b0
    _USE_NEW_API = False

# The WEATHER folder: this script lives in WEATHER/code/, so the
# project folder is the parent of the code/ folder. All paths below
# are built from it, so the scripts work no matter where you put
# the WEATHER folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The 5 weather classes, alphabetical (same as in every other file).
CLASSES = ["cloudy", "foggy", "rainy", "snowy", "sunny"]
NUM_CLASSES = len(CLASSES)

DATA_DIR = PROJECT_ROOT / "prepared"
BATCH_SIZE = 32
PHASE1_EPOCHS = 5
PHASE2_EPOCHS = 10
PHASE1_LR = 0.001
PHASE2_LR = 0.0001
# The best weights go into the model/ folder, next to the other models.
BEST_MODEL_PATH = PROJECT_ROOT / "model" / "best_efficientnet.pth"

# ImageNet mean and std (same as in train_cnn.py).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_efficientnet(pretrained=True):
    """Build an EfficientNet-B0 with 5 outputs instead of 1,000.

    If pretrained=True, the network starts with the ImageNet weights.
    If pretrained=False, it starts with random weights (used by
    evaluate.py, which loads our saved weights right after).
    """
    if _USE_NEW_API:
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
    else:
        model = efficientnet_b0(pretrained=pretrained)
    # The classifier is [Dropout, Linear(1280, 1000)]. Its last layer is
    # the Linear layer with 1,000 outputs. Replace it with 5 outputs.
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, NUM_CLASSES)
    return model


def get_data_loaders():
    """Load the photos and return the train and validation loaders."""
    # Same augmentation as in train_cnn.py (see the comment there).
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_data = datasets.ImageFolder(DATA_DIR / "train", transform=train_transform)
    val_data = datasets.ImageFolder(DATA_DIR / "val", transform=val_transform)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch. Returns (average loss, accuracy)."""
    model.train()
    correct = 0
    total = 0
    running_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    """Measure the model without training. Returns (average loss, accuracy)."""
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return running_loss / total, correct / total


def run_epochs(model, train_loader, val_loader, criterion, optimizer,
               device, num_epochs, start_epoch, best_val_accuracy):
    """Train for some epochs, saving the model when validation improves."""
    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {start_epoch + epoch + 1} — "
              f"train loss: {train_loss:.4f}, train acc: {train_acc:.2%} | "
              f"val loss: {val_loss:.4f}, val acc: {val_acc:.2%}")
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  -> new best model saved to {BEST_MODEL_PATH}")
    return best_val_accuracy


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    train_loader, val_loader = get_data_loaders()
    print("Train photos:", len(train_loader.dataset))
    print("Validation photos:", len(val_loader.dataset))

    model = build_efficientnet(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    best_val_accuracy = 0.0

    # Make sure the model/ folder exists before we save anything into it.
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # ---- Phase 1: train only the classifier (5 epochs) ----
    print("\nPhase 1: training only the classifier (backbone frozen)")
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True
    optimizer = optim.Adam(model.classifier.parameters(), lr=PHASE1_LR)
    best_val_accuracy = run_epochs(
        model, train_loader, val_loader, criterion, optimizer, device,
        PHASE1_EPOCHS, start_epoch=0, best_val_accuracy=best_val_accuracy)

    # ---- Phase 2: fine-tune the whole network (10 epochs, smaller LR) ----
    print("\nPhase 2: fine-tuning the whole network (smaller learning rate)")
    for param in model.parameters():
        param.requires_grad = True
    optimizer = optim.Adam(model.parameters(), lr=PHASE2_LR)
    best_val_accuracy = run_epochs(
        model, train_loader, val_loader, criterion, optimizer, device,
        PHASE2_EPOCHS, start_epoch=PHASE1_EPOCHS,
        best_val_accuracy=best_val_accuracy)

    print(f"\nDone! Best validation accuracy: {best_val_accuracy:.2%}")
    print(f"The best weights are saved in {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
