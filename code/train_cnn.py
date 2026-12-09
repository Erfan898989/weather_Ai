"""
train_cnn.py — Step 3: train a small CNN from scratch.

What this file does:
1. Loads the photos from prepared/train/ and prepared/val/.
2. Builds a small CNN (3 convolutional blocks + fully connected layers).
3. Trains it for 10 epochs and prints the train/validation accuracy.
4. Saves the best weights (highest validation accuracy) as best_cnn.pth.

How to run it (from cmd, inside the WEATHER folder):
    python code/train_cnn.py

You must run prepare_data.py first, so the prepared/ folder exists.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# The WEATHER folder: this script lives in WEATHER/code/, so the
# project folder is the parent of the code/ folder. All paths below
# are built from it, so the scripts work no matter where you put
# the WEATHER folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The 5 weather classes. ImageFolder reads the folders in alphabetical
# order, so this list must be alphabetical too:
# cloudy, foggy, rainy, snowy, sunny.
CLASSES = ["cloudy", "foggy", "rainy", "snowy", "sunny"]
NUM_CLASSES = len(CLASSES)

DATA_DIR = PROJECT_ROOT / "prepared"
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
# The best weights go into the model/ folder, next to the other models.
BEST_MODEL_PATH = PROJECT_ROOT / "model" / "best_cnn.pth"

# ImageNet mean and std. We subtract the mean and divide by the std,
# so every photo has roughly the same brightness and contrast.
# This is the standard way to feed photos into a neural network.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_data_loaders():
    """Load the photos and return the train and validation loaders."""
    # Training photos get augmentation (see the comment below).
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    # Validation photos get no augmentation — we want to measure
    # the model on clean, unchanged photos.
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


# WHY AUGMENTATION?
# We only have about 1,500 photos, which is a small dataset.
# If the model sees the exact same photos every epoch, it memorises
# them instead of learning what "rainy" or "foggy" really looks like.
# Augmentation makes a slightly different copy of each photo every time:
# flipped, a little rotated, a little cropped, a little brighter/darker.
# Weather photos vary a lot in light (sunny noon vs. cloudy dusk), so
# changing the brightness teaches the model to look at the weather,
# not at the light. We only do this for training, never for validation.


class SimpleCNN(nn.Module):
    """A small CNN built from scratch: 3 conv blocks + 2 fully connected layers."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # Block 1: 3 (RGB) -> 32 channels
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Block 2: 32 -> 64 channels
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Block 3: 64 -> 128 channels
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # After 3 max-pools, a 224x224 photo is 28x28 with 128 channels.
        # AdaptiveAvgPool shrinks it to 1x1, so the size never depends
        # on the input size.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),  # 5 outputs, one per weather class
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    train_loader, val_loader = get_data_loaders()
    print("Train photos:", len(train_loader.dataset))
    print("Validation photos:", len(val_loader.dataset))

    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Make sure the model/ folder exists before we save anything into it.
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = 0.0
    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} — "
              f"train loss: {train_loss:.4f}, train acc: {train_acc:.2%} | "
              f"val loss: {val_loss:.4f}, val acc: {val_acc:.2%}")
        # Save the weights only when the validation accuracy improves.
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  -> new best model saved to {BEST_MODEL_PATH}")

    print(f"\nDone! Best validation accuracy: {best_val_accuracy:.2%}")
    print(f"The best weights are saved in {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
