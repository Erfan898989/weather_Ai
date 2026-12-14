"""
app.py — دمو استریم‌لیت برای طبقه‌بندی نوع آب‌وهوا از روی تصویر.

عکس را آپلود کنید؛ مدل می‌گوید هوا آفتابی، ابری، بارانی، برفی یا مه‌آلود است.

مدل‌ها (هر چهار مدل آموزش‌دیده در پوشهٔ model/):
- EfficientNet-B0 (بهترین مدل) — دقت آزمون ۸۸٫۳۱٪
- ResNet18 — دقت آزمون ۸۶٫۵۸٪
- MobileNetV3-Small — دقت آزمون ۸۶٫۵۸٪
- CNN ساده — دقت آزمون ۷۱٫۴۳٪

معماری مدل‌ها دقیقاً همان چیزی است که در code/train_*.py آموزش دیده است،
پس فایل‌های وزن model/*.pth بدون هیچ تغییری لود می‌شوند.

اجرا (از پوشهٔ اصلی پروژه):
    streamlit run app.py
"""

from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# New torchvision (0.13+) uses weights=..., old versions use pretrained=...
# This try/except keeps the code working with both (same as train_*.py).
try:
    from torchvision.models import (
        EfficientNet_B0_Weights,
        MobileNet_V3_Small_Weights,
        ResNet18_Weights,
        efficientnet_b0,
        mobilenet_v3_small,
        resnet18,
    )

    _USE_NEW_API = True
except ImportError:
    from torchvision.models import (
        efficientnet_b0,
        mobilenet_v3_small,
        resnet18,
    )

    _USE_NEW_API = False


# =========================================================
# تنظیمات
# =========================================================

# The 5 weather classes, alphabetical (same as in every train file).
CLASSES = ["cloudy", "foggy", "rainy", "snowy", "sunny"]
NUM_CLASSES = len(CLASSES)

# Persian names + emoji for each class.
FA_NAMES = {
    "sunny": "آفتابی ☀️",
    "cloudy": "ابری ⛅",
    "rainy": "بارانی 🌧️",
    "snowy": "برفی ❄️",
    "foggy": "مه‌آلود 🌫️",
}

# ImageNet mean and std (same as in every train file).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Folder of this file (the project root); the weights live in model/.
BASE_DIR = Path(__file__).resolve().parent


# =========================================================
# معماری مدل‌ها (کپی دقیق از code/train_*.py)
# =========================================================

def build_efficientnet():
    """EfficientNet-B0 with 5 outputs instead of 1,000."""
    if _USE_NEW_API:
        model = efficientnet_b0(weights=None)
    else:
        model = efficientnet_b0(pretrained=False)
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, NUM_CLASSES)
    return model


def build_resnet():
    """ResNet18 with 5 outputs instead of 1,000."""
    if _USE_NEW_API:
        model = resnet18(weights=None)
    else:
        model = resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def build_mobilenet():
    """MobileNetV3-Small with 5 outputs instead of 1,000."""
    if _USE_NEW_API:
        model = mobilenet_v3_small(weights=None)
    else:
        model = mobilenet_v3_small(pretrained=False)
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, NUM_CLASSES)
    return model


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


# =========================================================
# مدل‌ها و فایل‌های وزن
# =========================================================

# (label shown in the app, builder, weights file, test accuracy)
MODELS = {
    "EfficientNet-B0 (بهترین)": (
        build_efficientnet,
        BASE_DIR / "model" / "best_model.pth",
        "۸۸٫۳۱٪",
    ),
    "ResNet18": (
        build_resnet,
        BASE_DIR / "model" / "best_resnet.pth",
        "۸۶٫۵۸٪",
    ),
    "MobileNetV3-Small": (
        build_mobilenet,
        BASE_DIR / "model" / "best_mobilenet.pth",
        "۸۶٫۵۸٪",
    ),
    "CNN ساده": (
        SimpleCNN,
        BASE_DIR / "model" / "best_cnn.pth",
        "۷۱٫۴۳٪",
    ),
}


def get_transform():
    """Same preprocessing as validation in the train files: resize + normalize."""
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


# =========================================================
# بارگذاری مدل
# =========================================================

@st.cache_resource
def load_model(model_label):
    """Build the chosen model and load its saved weights."""
    _builder, weights_path, _accuracy = MODELS[model_label]

    if not weights_path.exists():
        raise FileNotFoundError(
            f"فایل وزن مدل پیدا نشد:\n{weights_path}"
            "\nاول مدل را آموزش دهید (code/train_*.py) "
            "یا مطمئن شوید پوشهٔ model/ کنار app.py است."
        )

    model = _builder()
    state_dict = torch.load(
        weights_path,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


# =========================================================
# پیش‌بینی
# =========================================================

@torch.inference_mode()
def predict(model, image):
    """Return (predicted class, confidence, probabilities for all 5 classes)."""
    tensor = get_transform()(image).unsqueeze(0).to(DEVICE)
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0].cpu()
    confidence, index = probabilities.max(dim=0)
    return CLASSES[int(index)], float(confidence), probabilities


# =========================================================
# رابط کاربری
# =========================================================

if __name__ == "__main__":
    st.set_page_config(
        page_title="تشخیص آب‌وهوا",
        page_icon="🌤️",
        layout="centered",
    )

    st.title("🌤️ تشخیص نوع آب‌وهوا از روی عکس")

    st.caption(
        "مدل: EfficientNet-B0 (بهترین) — دقت آزمون ۸۸٫۳۱٪ | "
        "عکس یک صحنه را بدهید تا مدل بگوید هوا آفتابی، ابری، بارانی، برفی یا مه‌آلود است."
    )

    # ---- انتخاب مدل ----
    model_label = st.selectbox(
        "مدل",
        options=list(MODELS.keys()),
        index=0,
        help="هر چهار مدل آموزش‌دیده را می‌توانید امتحان کنید؛ "
        "EfficientNet-B0 بالاترین دقت آزمون را دارد.",
    )

    _, _, test_accuracy = MODELS[model_label]
    st.caption(f"دقت آزمون این مدل: {test_accuracy}")

    # ---- بارگذاری مدل ----
    try:
        model = load_model(model_label)
    except Exception as error:
        st.error("❌ خطا در بارگذاری مدل")
        st.code(str(error))
        st.stop()

    # ---- آپلود عکس ----
    st.markdown("### 📷 یک عکس انتخاب کنید")

    st.info("عکس یک صحنه (جاده، شهر، طبیعت...) را انتخاب کنید تا مدل نوع هوا را تشخیص دهد.")

    uploaded_file = st.file_uploader(
        "📷 تصویر را انتخاب کنید",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        # Phone photos can be huge (tens of megapixels); shrink before
        # converting/display/predict so Streamlit Cloud does not run
        # out of memory on a large upload.
        image.thumbnail((1024, 1024))
        image = image.convert("RGB")

        st.image(
            image,
            caption="تصویر ورودی",
            width="stretch",
        )

        with st.spinner("در حال تشخیص..."):
            predicted, confidence, probabilities = predict(model, image)

        st.divider()

        st.subheader("🎯 نتیجه")

        st.markdown(f"### {FA_NAMES[predicted]}")

        st.metric(
            "اطمینان مدل",
            f"{confidence * 100:.2f}%",
        )

        st.divider()

        st.subheader("🔎 اطمینان مدل برای هر نوع هوا")

        # Best first, then the rest.
        order = torch.argsort(probabilities, descending=True).tolist()
        for index in order:
            name = CLASSES[index]
            value = float(probabilities[index])
            st.write(f"**{FA_NAMES[name]}** — {value * 100:.2f}%")
            st.progress(value)
