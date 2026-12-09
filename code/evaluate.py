"""
evaluate.py — Steps 5 and 6: test all four models, compare them, and look at mistakes.

What this file does:
1. Loads best_cnn.pth, best_resnet.pth, best_mobilenet.pth and
   best_efficientnet.pth and tests each on prepared/test/.
2. Prints Accuracy, Precision, Recall and F1-score per class,
   plus the overall accuracy (sklearn classification_report).
3. Saves a confusion matrix image for each model
   (confusion_matrix_cnn.png, confusion_matrix_resnet.png,
   confusion_matrix_mobilenet.png, confusion_matrix_efficientnet.png).
4. Prints a small table comparing the four models and says which is best.
5. Saves the 10 worst mistakes of each model as one image
   (wrong_predictions_cnn.png, wrong_predictions_resnet.png,
   wrong_predictions_mobilenet.png, wrong_predictions_efficientnet.png),
   with the true label and the predicted label written on each photo.
6. Copies every trained model into the model/ folder and saves the
   best one (highest test accuracy) as model/best_model.pth.
7. Writes the results table into results/results.txt.
8. Writes the final results into docs/README.md and docs/README-fa.md,
   with the best model marked with a star.

If a model's .pth file does not exist yet, the script prints a clear
message telling you which file is missing and which train command to
run, and skips that model instead of crashing.

How to run it (from cmd, inside the WEATHER folder):
    python code/evaluate.py

You must run train_cnn.py, train_resnet.py, train_mobilenet.py and
train_efficientnet.py first, so the .pth files exist in model/.
(Use the commands python code/train_cnn.py and so on.)
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no window needed, we only save images
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train_cnn import SimpleCNN
from train_efficientnet import build_efficientnet
from train_mobilenet import build_mobilenet
from train_resnet import build_resnet

# The WEATHER folder: this script lives in WEATHER/code/, so the
# project folder is the parent of the code/ folder. All paths below
# are built from it, so the scripts work no matter where you put
# the WEATHER folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where the trained models live (the train scripts save them here).
MODEL_DIR = PROJECT_ROOT / "model"
# Where the pictures and the results table go.
RESULTS_DIR = PROJECT_ROOT / "results"
# Where the READMEs live.
DOCS_DIR = PROJECT_ROOT / "docs"

# The 5 weather classes, alphabetical (same as in every other file).
CLASSES = ["cloudy", "foggy", "rainy", "snowy", "sunny"]

DATA_DIR = PROJECT_ROOT / "prepared"
BATCH_SIZE = 32

# ImageNet mean and std (same as in train_cnn.py).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_cnn():
    """Build the small CNN (it has no pretrained weights)."""
    return SimpleCNN()


def build_resnet_model():
    """Build a ResNet18 with 5 outputs (weights are loaded after)."""
    return build_resnet(pretrained=False)


def build_mobilenet_model():
    """Build a MobileNetV3-Small with 5 outputs (weights are loaded after)."""
    return build_mobilenet(pretrained=False)


def build_efficientnet_model():
    """Build an EfficientNet-B0 with 5 outputs (weights are loaded after)."""
    return build_efficientnet(pretrained=False)


# One line per model: (name, how to build it, weights file, train command,
#                      confusion matrix file, wrong predictions file)
# The weights files live in model/; the pictures go to results/.
MODELS = [
    ("Custom CNN", build_cnn, "best_cnn.pth", "python code/train_cnn.py",
     "confusion_matrix_cnn.png", "wrong_predictions_cnn.png"),
    ("ResNet18", build_resnet_model, "best_resnet.pth", "python code/train_resnet.py",
     "confusion_matrix_resnet.png", "wrong_predictions_resnet.png"),
    ("MobileNetV3", build_mobilenet_model, "best_mobilenet.pth",
     "python code/train_mobilenet.py",
     "confusion_matrix_mobilenet.png", "wrong_predictions_mobilenet.png"),
    ("EfficientNet-B0", build_efficientnet_model, "best_efficientnet.pth",
     "python code/train_efficientnet.py",
     "confusion_matrix_efficientnet.png", "wrong_predictions_efficientnet.png"),
]


def find_weights(pth_file):
    """Find a trained model's weights file.

    First we look in model/, where the train scripts save now.
    If it is not there, we also look in the WEATHER folder itself,
    where older runs saved the .pth files. Returns the path, or
    None when the file is nowhere to be found.
    """
    in_model = MODEL_DIR / pth_file
    if in_model.is_file():
        return in_model
    in_root = PROJECT_ROOT / pth_file
    if in_root.is_file():
        return in_root
    return None


def get_test_loader():
    """Load the test photos. No augmentation here — clean photos only."""
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    test_data = datasets.ImageFolder(DATA_DIR / "test", transform=test_transform)
    # shuffle=False, so the predictions stay in the same order as the photos.
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    return test_data, test_loader


def predict_all(model, loader, device):
    """Run the model on the whole test set.

    Returns (true labels, predicted labels) as two lists of numbers.
    """
    model.eval()
    all_true = []
    all_pred = []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            _, predicted = outputs.max(1)
            all_true.extend(labels.tolist())
            all_pred.extend(predicted.cpu().tolist())
    return all_true, all_pred


def save_confusion_matrix(y_true, y_pred, model_name, filename):
    """Draw the confusion matrix and save it as an image.

    Each row is the true class, each column is the predicted class.
    A perfect model has numbers only on the diagonal.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    img = ax.imshow(cm, cmap="Blues")
    fig.colorbar(img, ax=ax)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES)
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix — {model_name}")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)
    print(f"  Confusion matrix saved to {filename}")


def save_wrong_predictions(model_name, test_data, y_true, y_pred, filename, n=10):
    """Save the worst 10 mistakes as one image.

    Each photo gets two lines of text: the true label and the model's
    (wrong) prediction. Looking at these photos tells you what the
    model finds hard — for example, foggy photos that look cloudy.
    """
    wrong = [(i, t, p) for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != p]
    wrong = wrong[:n]
    if not wrong:
        print(f"  {model_name}: no mistakes on the test set!")
        return

    # WHICH TWO CLASSES GET CONFUSED MOST?
    # Foggy and cloudy. Both are grey, low-contrast scenes with a pale
    # sky and no strong shadows. In fog the scene fades into a white haze,
    # in clouds the sky is grey but the ground is still clear — a small
    # difference, and even humans mix them up sometimes. Rainy and snowy
    # are easier, because rain and snow leave visible marks on the ground
    # and on the camera lens.

    cols = 5
    rows = (len(wrong) + cols - 1) // cols
    cell = 224
    label_height = 40
    grid = Image.new("RGB", (cols * cell, rows * (cell + label_height)), "white")
    draw = ImageDraw.Draw(grid)
    for k, (idx, true_label, pred_label) in enumerate(wrong):
        path, _ = test_data.samples[idx]
        photo = Image.open(path).convert("RGB").resize((cell, cell))
        row, col = divmod(k, cols)
        x, y = col * cell, row * (cell + label_height)
        grid.paste(photo, (x, y))
        draw.text((x + 5, y + cell + 5), f"True: {CLASSES[true_label]}", fill="black")
        draw.text((x + 5, y + cell + 22), f"Pred: {CLASSES[pred_label]}", fill="red")
    grid.save(filename)
    print(f"  {len(wrong)} wrong predictions saved to {filename}")


def evaluate_model(model_name, model, test_loader, device, cm_file, wrong_file):
    """Test one model: print the report, save the pictures, return accuracy."""
    print(f"\n===== {model_name} =====")
    y_true, y_pred = predict_all(model, test_loader, device)
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    print(f"Overall accuracy: {accuracy:.2%}")
    print()
    print("Per-class report (Precision / Recall / F1-score):")
    print(classification_report(y_true, y_pred, target_names=CLASSES))
    save_confusion_matrix(y_true, y_pred, model_name, cm_file)
    return accuracy, y_true, y_pred


def build_results_section(results, best_name, english=True):
    """Build the final-results section text for a README.

    One table row per model, with a star on the best model.
    Model names stay in English in both READMEs.
    """
    if english:
        lines = [
            "## Final results",
            "",
            "Test accuracy on the test set:",
            "",
            "| Model | Test accuracy |",
            "| --- | --- |",
        ]
    else:
        lines = [
            "## نتایج نهایی",
            "",
            "دقت تست روی مجموعه تست:",
            "",
            "| مدل | دقت تست |",
            "| --- | --- |",
        ]
    for name, accuracy in results.items():
        star = " ⭐ BEST" if name == best_name else ""
        lines.append(f"| {name} | {accuracy:.2%}{star} |")
    lines.append("")
    if english:
        lines.append(f"Best model: {best_name} — saved as model/best_model.pth")
    else:
        lines.append(f"بهترین مدل: {best_name} — ذخیره شده به اسم model/best_model.pth")
    return "\n".join(lines) + "\n"


def update_readme(path, marker, section_text):
    """Replace the final-results section in a README, or add it at the end.

    If the marker line already exists, everything from the marker to the
    end of the file is replaced, so running this twice never duplicates
    the section. If the marker is missing, the section is added at the
    end of the file. If the file is missing, warn and keep going.
    """
    if not path.is_file():
        print(f"  WARNING: {path} not found, skipping it.")
        return
    text = path.read_text(encoding="utf-8")
    if marker in text:
        # Keep everything before the marker, drop the old section.
        text = text[:text.index(marker)].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    path.write_text(text + section_text, encoding="utf-8")
    print(f"  Updated {path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    test_data, test_loader = get_test_loader()
    print("Test photos:", len(test_data))

    # Make sure the results/ folder exists before we save pictures into it.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Test every model in the MODELS list, skipping any model whose
    # weights file does not exist yet.
    results = {}  # model name -> test accuracy
    for name, builder, pth_file, train_command, cm_file, wrong_file in MODELS:
        weights_path = find_weights(pth_file)
        if weights_path is None:
            print(f"\n===== {name} =====")
            print(f"  Skipping: {pth_file} not found (looked in model/ and WEATHER/).")
            print(f"  Run this first: {train_command}")
            continue
        model = builder().to(device)
        model.load_state_dict(torch.load(weights_path, map_location=device))
        accuracy, y_true, y_pred = evaluate_model(
            name, model, test_loader, device,
            RESULTS_DIR / cm_file, RESULTS_DIR / wrong_file)
        save_wrong_predictions(name, test_data, y_true, y_pred,
                               RESULTS_DIR / wrong_file)
        results[name] = accuracy

    if not results:
        print("\nNo model was tested — no .pth files were found.")
        print("Train at least one model first, then run this script again.")
        return

    # --- Compare all tested models ---
    print("\n===== Comparison =====")
    print(f"{'Model':<18} {'Accuracy':>10}")
    for name, accuracy in results.items():
        print(f"{name:<18} {accuracy:>10.2%}")
    print()
    best_name = max(results, key=results.get)
    print(f"{best_name} is the best.")
    if best_name == "Custom CNN":
        print("Why? With such a small dataset, the big pretrained networks")
        print("can overfit (memorise) the training photos, while the small")
        print("CNN stays simple. Try both a few times — small test sets")
        print("are noisy, so a small difference may not mean much.")
    else:
        print("Why? It does not start from zero: it was already trained on")
        print("ImageNet (1.4 million photos), so it already knows how to see")
        print("edges, shapes and textures. The small CNN has to learn all of")
        print("that from only about 1,050 training photos, which is not much.")

    # --- Organise the models ---
    # The train scripts already save into model/, but a model trained
    # with the old layout has its .pth file in the WEATHER folder.
    # Copy those into model/ too, so all models live in one place.
    # (Copy, not move — the originals stay where they are.)
    MODEL_DIR.mkdir(exist_ok=True)
    in_model = []
    for _name, _builder, pth_file, _cmd, _cm, _wrong in MODELS:
        target = MODEL_DIR / pth_file
        if target.is_file():
            in_model.append(pth_file)  # already in model/
        elif (PROJECT_ROOT / pth_file).is_file():
            shutil.copy2(PROJECT_ROOT / pth_file, target)
            in_model.append(pth_file)
    print("\n===== Organising the models =====")
    print("Models in model/:")
    for pth_file in in_model:
        print(f"  {pth_file}")

    # 2. The best model (highest test accuracy) also gets the name
    #    best_model.pth, so it is easy to find and use later.
    #    On a tie, max() keeps the first model in the MODELS order.
    best_accuracy = results[best_name]
    best_pth = next(pth for n, _b, pth, _c, _cm, _w in MODELS if n == best_name)
    shutil.copy2(MODEL_DIR / best_pth, MODEL_DIR / "best_model.pth")
    print(f"\nBest model: {best_name} ({best_accuracy:.2%})")
    print("Saved as model/best_model.pth")

    # 3. Write the results table into results/results.txt.
    results_path = RESULTS_DIR / "results.txt"
    with results_path.open("w", encoding="utf-8") as f:
        f.write("Weather classification — test results\n")
        for name, accuracy in results.items():
            f.write(f"{name}: {accuracy:.2%}\n")
        f.write(f"\nBest model: {best_name} ({best_accuracy:.2%})\n")
    print(f"Results written to {results_path}")

    # 4. Write the same results into the READMEs.
    update_readme(DOCS_DIR / "README.md", "## Final results",
                  build_results_section(results, best_name, english=True))
    update_readme(DOCS_DIR / "README-fa.md", "## نتایج نهایی",
                  build_results_section(results, best_name, english=False))

    # 5. Short summary of everything this script did.
    print("\n===== Summary =====")
    print(f"Models in model/: {', '.join(in_model)}")
    print(f"Best model: {best_name} ({best_accuracy:.2%}) -> model/best_model.pth")
    print("Results written to results/results.txt, docs/README.md and docs/README-fa.md.")


if __name__ == "__main__":
    main()
