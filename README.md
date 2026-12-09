# Weather Classification — Recognise the Weather Type from a Photo

A beginner-friendly image classification project in Python (PyTorch).
It looks at a photo and tells you the weather: **sunny, cloudy,
rainy, snowy or foggy**.

The application is **smart city systems**: traffic management,
street lighting, and weather alerts for a city.

## What you need

- Windows, Python 3.10–3.12
- A free Kaggle account (only for downloading the dataset)

## Folder layout

Everything lives in one folder, `WEATHER`, where cmd runs.
The code is in `code/`, the guides are in `docs/`:

```
WEATHER/
    code/
        download_data.py      <- downloads the dataset from cmd
        prepare_data.py       <- sorts the photos and splits train/val/test
        train_cnn.py          <- trains a small CNN from scratch
        train_resnet.py       <- trains a pretrained ResNet18
        train_mobilenet.py    <- trains a pretrained MobileNetV3-Small
        train_efficientnet.py <- trains a pretrained EfficientNet-B0
        evaluate.py           <- tests all four models and compares them
        requirements.txt      <- the Python packages to install
    docs/
        README.md             <- this file (English)
        README-fa.md          <- same guide in Persian
    DATA/                 <- the Kaggle download (created by download_data.py)
        datasets/
            Cloudy/     <- 312 photos
            Fog/        <- 300 photos
            Rainy/      <- 431 photos
            Sand/       <- 323 photos (ignored)
            Shine/      <- 259 photos
            Snow/       <- 204 photos
            Sunrise/    <- 376 photos (ignored)
    prepared/             <- created by prepare_data.py (sorted photos)
        train/ val/ test/       <- one folder per class in each
    model/                <- the trained models (created by the train scripts)
        best_cnn.pth
        best_resnet.pth
        best_mobilenet.pth
        best_efficientnet.pth
        best_model.pth    <- a copy of the best model (created by evaluate.py)
    results/              <- created by evaluate.py
        confusion_matrix_cnn.png / confusion_matrix_resnet.png
        confusion_matrix_mobilenet.png / confusion_matrix_efficientnet.png
        wrong_predictions_cnn.png / wrong_predictions_resnet.png
        wrong_predictions_mobilenet.png / wrong_predictions_efficientnet.png
        results.txt       <- the test accuracy of every model
```

Note the two similar folders: `DATA` (uppercase) is the original Kaggle
download — never change it. `prepared` (lowercase) is the sorted copy
that the scripts create — that is the one the models train on. (Do not
call the output folder `data`: on Windows, `data` and `DATA` are the
same folder, so an output folder called `data` would be the download
folder.)

## Full flow — everything from cmd

Do every step in **cmd** (Windows Command Prompt). No browser download
of the dataset is needed.

### Step 0 — One-time Kaggle setup (only once)

kagglehub (the Python package that downloads from Kaggle) needs an
API token before it can download anything. A free Kaggle account is
enough — the dataset is public.

1. Make a free account on https://www.kaggle.com and sign in.
2. Click your profile picture → Settings → API. Under
   **"API Tokens (Recommended)"**, click **"Generate New Token"**.
   Kaggle shows the token once — copy it and save it somewhere safe.
   Never paste the token in a chat or share it with anyone.
   (Do not use "Create Legacy API Key" below it: that is the old way.)
3. In the same cmd window where you will run the download, type:
   ```
   set KAGGLE_API_TOKEN=<the token you just copied>
   ```
   (On Windows cmd the command is `set`; the Kaggle page shows
   `export`, which is the same thing for Linux/Mac. This line only
   works in that cmd window, so run the download in the same window.)
   Alternative: instead of the line above, save the token in a file
   with these two cmd commands (replace `<your name>` with your
   Windows user name):
   ```
   mkdir C:\Users\<your name>\.kaggle
   echo <the token> > C:\Users\<your name>\.kaggle\access_token
   ```
4. You only do this once. After that, every download works from cmd.

### Step 1 — Create the project folder and open cmd there

In cmd:

```
mkdir F:\py\teknosharif\ML-Lesson\WEATHER
cd F:\py\teknosharif\ML-Lesson\WEATHER
```

`mkdir` makes the folder, `cd` moves into it. From now on, every
command below runs in this folder — the cmd prompt should show
`F:\py\teknosharif\ML-Lesson\WEATHER>`.

Put all the project files in this folder — the zip already has the
right folders inside it (`code/` with the Python files and
`docs/` with the two READMEs). From now on, every command below
runs in this folder — the cmd prompt should show
`F:\py\teknosharif\ML-Lesson\WEATHER>`.

### Step 2 — Install the packages

```
pip install -r code/requirements.txt
```

This installs torch, torchvision, scikit-learn, matplotlib, pillow
and kagglehub (for downloading the dataset from Kaggle).

### Step 3 — Download the dataset from cmd

```
python code/download_data.py
```

This downloads the dataset with kagglehub — three lines of Python:
```python
import kagglehub
path = kagglehub.dataset_download("vijayvkb98/ds-dataset")
print("Path to dataset files:", path)
```
kagglehub saves the files in its own cache folder, so the script
then copies them into `DATA/` here in the WEATHER folder.

It downloads the dataset "DS Dataset"
(about 243 MB, 2,205 photos) and unzips it into `DATA/`.

The download contains one folder, `datasets/`, with 7 subfolders,
one per weather class — the photos are already sorted by class,
there is no labels file:

| Folder in the download | Photos | Our class |
|---|---|---|
| `Cloudy/` | 312 | cloudy |
| `Fog/` | 300 | foggy |
| `Rainy/` | 431 | rainy |
| `Shine/` | 259 | sunny |
| `Snow/` | 204 | snowy |
| `Sand/` | 323 | ignored |
| `Sunrise/` | 376 | ignored |

We use only 5 of the 7 classes — 1,506 photos in total. `Sand` and
`Sunrise` are extra classes we do not need, so `prepare_data.py`
skips them and prints how many photos they had.

**If you downloaded the old road dataset before:** delete its
`DATA/` folder first, so the two datasets do not mix. In cmd:
```
rmdir /s /q DATA
```
Then run `python code/download_data.py` again.

### Step 4 — Prepare the data

```
python code/prepare_data.py
```

This reads the folder name of every photo (the folder name is the
weather label — the photos are already sorted by class), copies
each photo into `prepared/<weather>/`, deletes broken/corrupt photos, prints
how many photos each class has, and splits the data into train / val /
test (70% / 15% / 15%), stratified so each class keeps the same share
in every split. It also deletes the old `prepared/` folder first, so no
photo from an older dataset can stay behind. (The folder is called
`prepared`, not `data`: on Windows, `data` and `DATA` are the same
folder, so an output folder called `data` would be the download folder.)

You should see something like:
```
Photos folder: DATA\datasets
  Cloudy/ -> cloudy: 312 photos
  Fog/ -> foggy: 300 photos
  Rainy/ -> rainy: 431 photos
  Shine/ -> sunny: 259 photos
  Snow/ -> snowy: 204 photos
  Skipped folder Sand/: 323 photos (not used)
  Skipped folder Sunrise/: 376 photos (not used)
Photos per class (after checks):
  cloudy: 312
  foggy: 300
  rainy: 431
  snowy: 204
  sunny: 259
  Total: 1506

Final split:
  train:
    cloudy: 218
    foggy: 210
    rainy: 301
    snowy: 142
    sunny: 181
  val:
    cloudy: 46
    foggy: 45
    rainy: 64
    snowy: 30
    sunny: 38
  test:
    cloudy: 48
    foggy: 45
    rainy: 66
    snowy: 32
    sunny: 40
```

Resizing to 224x224 and normalising with the ImageNet mean and std
happens when the model loads the photos (in the transforms), not by
rewriting the files here.

### Step 5 — Train the small CNN

```
python code/train_cnn.py
```

A small CNN built from scratch (3 convolutional blocks + fully
connected layers, 5 outputs). Adam, CrossEntropyLoss, 10 epochs,
batch size 32. It prints train and validation accuracy each epoch and
saves the best weights as `model/best_cnn.pth`.

### Step 6 — Train ResNet18 (transfer learning)

```
python code/train_resnet.py
```

A pretrained ResNet18 from torchvision, with its final layer replaced
by 5 outputs. First it trains only the final layer for 5 epochs
(backbone frozen), then it unfreezes the whole network and fine-tunes
for 10 more epochs with a smaller learning rate. The best weights are
saved as `model/best_resnet.pth`.

### Step 7 — Train MobileNetV3 (transfer learning)

```
python code/train_mobilenet.py
```

A pretrained MobileNetV3-Small from torchvision, with its final layer
replaced by 5 outputs. It is a small, fast network made for phones,
so it trains quickly on a CPU. Same recipe as ResNet18: first it
trains only the classifier for 5 epochs (backbone frozen), then it
unfreezes the whole network and fine-tunes for 10 more epochs with a
smaller learning rate. The best weights are saved as
`model/best_mobilenet.pth`.

### Step 8 — Train EfficientNet-B0 (transfer learning)

```
python code/train_efficientnet.py
```

A pretrained EfficientNet-B0 from torchvision, with its final layer
replaced by 5 outputs. EfficientNet grows depth, width and image size
together in a balanced way; B0 is the smallest of the family, so it
is fast on a CPU and still gets very good accuracy for its size. Same
recipe: 5 epochs classifier-only, then 10 epochs fine-tuning with a
smaller learning rate. The best weights are saved as
`model/best_efficientnet.pth`.

### Step 9 — Evaluate and compare

```
python code/evaluate.py
```

It tests all four models on the test set, prints Accuracy, Precision,
Recall and F1-score per class plus overall accuracy, saves a confusion
matrix image per model (`results/confusion_matrix_cnn.png`,
`results/confusion_matrix_resnet.png`,
`results/confusion_matrix_mobilenet.png`,
`results/confusion_matrix_efficientnet.png`), compares the four models
in a small table, and saves the 10 worst mistakes of each model
(`results/wrong_predictions_cnn.png`,
`results/wrong_predictions_resnet.png`,
`results/wrong_predictions_mobilenet.png`,
`results/wrong_predictions_efficientnet.png`).

It also puts every trained model in the `model/` folder, saves the
best model (highest test accuracy) as `model/best_model.pth`, writes
the results table into `results/results.txt`, and writes the final
results (with the best model marked) at the end of this README and
of `docs/README-fa.md`.

If a model's `.pth` file does not exist yet (because you have not
trained that model), `evaluate.py` tells you which file is missing
and which train command to run, and skips that model.

## What each file does

| File | What it does |
|---|---|
| `code/download_data.py` | Downloads the Kaggle dataset into `DATA/` from cmd |
| `code/prepare_data.py` | Reads the class folders, sorts photos by class, checks them, splits train/val/test |
| `code/train_cnn.py` | Trains a small CNN from scratch (10 epochs) |
| `code/train_resnet.py` | Transfer learning with pretrained ResNet18 (5 + 10 epochs) |
| `code/train_mobilenet.py` | Transfer learning with pretrained MobileNetV3-Small (5 + 10 epochs) |
| `code/train_efficientnet.py` | Transfer learning with pretrained EfficientNet-B0 (5 + 10 epochs) |
| `code/evaluate.py` | Tests all four models, confusion matrices, error analysis |
| `code/requirements.txt` | The packages to install |

## Augmentation (training only)

The training photos get `RandomHorizontalFlip`, `RandomRotation`
(up to 15°), `RandomResizedCrop` and `ColorJitter` (brightness).
Why? The dataset is small (about 1,500 photos), and weather photos
vary a lot in light. Augmentation makes a slightly different copy of
each photo every time, so the model learns the weather instead of
memorising the photos. Validation and test photos are never augmented.

## Honest limits

- **Small dataset.** About 1,500 photos is not much for deep learning.
  The models can memorise the training photos instead of really
  learning the weather.
- **Outdoor scenes only.** The photos are outdoor scenes, so the model may
  fail on other scenes (an indoor photo, a close-up, a night photo).
- **Foggy vs cloudy is genuinely hard, even for humans.** Both are grey
  and low-contrast. Expect most mistakes to be between these two classes.

## What would make it better

- **More data.** More photos, and photos from different places and
  cameras.
- **A stronger model.** Try a bigger model, such as EfficientNet-B3
  or ResNet50.
- **Test on photos from your own city.** Take photos in your own city
  in different weather and see how the model does on them.
- **More epochs and tuning.** Try a different learning rate, or train
  longer and watch the validation accuracy.

## Final results

Test accuracy on the test set:

| Model | Test accuracy |
| --- | --- |
| Custom CNN | 71.43% |
| ResNet18 | 86.58% |
| MobileNetV3 | 86.58% |
| EfficientNet-B0 | 88.31% ⭐ BEST |

Best model: EfficientNet-B0 — saved as model/best_model.pth
