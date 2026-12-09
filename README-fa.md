# تشخیص نوع هوا — تشخیص آب‌وهوا از روی عکس

یک پروژه ساده طبقه‌بندی عکس با پایتون (PyTorch) برای مبتدی‌ها.
به یک عکس نگاه می‌کند و نوع هوا را می‌گوید: **آفتابی، ابری،
بارانی، برفی یا مه‌آلود**.

کاربردش **سیستم‌های شهر هوشمند** است: مدیریت ترافیک، روشنایی خیابان‌ها
و هشدارهای آب‌وهوا برای یک شهر.

## چه چیزی لازم داری

- ویندوز، پایتون ۳٫۱۰ تا ۳٫۱۲
- یک حساب رایگان کاگل (فقط برای دانلود دیتاست)

## ساختار پوشه‌ها

همه‌چیز در یک پوشه است، `WEATHER`، همان جایی که cmd اجرا می‌شود.
کدها در پوشه `code/` و راهنماها در پوشه `docs/` هستند:

```
WEATHER/
    code/
        download_data.py      <- دانلود دیتاست از cmd
        prepare_data.py       <- مرتب کردن عکس‌ها و تقسیم train/val/test
        train_cnn.py          <- آموزش یک CNN کوچک از صفر
        train_resnet.py       <- آموزش ResNet18 آماده
        train_mobilenet.py    <- آموزش MobileNetV3-Small آماده
        train_efficientnet.py <- آموزش EfficientNet-B0 آماده
        evaluate.py           <- تست هر چهار مدل و مقایسه‌شان
        requirements.txt      <- پکیج‌های پایتون که باید نصب شوند
    docs/
        README.md             <- همین راهنما به انگلیسی
        README-fa.md          <- همین راهنما به فارسی
    DATA/                 <- دانلود کاگل (download_data.py می‌سازدش)
        datasets/
            Cloudy/     <- ۳۱۲ عکس
            Fog/        <- ۳۰۰ عکس
            Rainy/      <- ۴۳۱ عکس
            Sand/       <- ۳۲۳ عکس (نادیده گرفته می‌شود)
            Shine/      <- ۲۵۹ عکس
            Snow/       <- ۲۰۴ عکس
            Sunrise/    <- ۳۷۶ عکس (نادیده گرفته می‌شود)
    prepared/             <- prepare_data.py می‌سازدش (عکس‌های مرتب‌شده)
        train/ val/ test/       <- در هر کدام یک پوشه برای هر کلاس
    model/                <- مدل‌های آموزش‌داده‌شده (اسکریپت‌های آموزش می‌سازندش)
        best_cnn.pth
        best_resnet.pth
        best_mobilenet.pth
        best_efficientnet.pth
        best_model.pth    <- کپی بهترین مدل (evaluate.py می‌سازدش)
    results/              <- evaluate.py می‌سازدش
        confusion_matrix_cnn.png / confusion_matrix_resnet.png
        confusion_matrix_mobilenet.png / confusion_matrix_efficientnet.png
        wrong_predictions_cnn.png / wrong_predictions_resnet.png
        wrong_predictions_mobilenet.png / wrong_predictions_efficientnet.png
        results.txt       <- دقت تست هر مدل
```

دو پوشه شبیه هم هست: `DATA` (با حروف بزرگ) دانلود اصلی کاگل است —
هیچ‌وقت تغییرش نده. `prepared` (با حروف کوچک) کپی مرتب‌شده‌ای است که
اسکریپت‌ها می‌سازند — مدل‌ها روی همین آموزش می‌بینند. (اسم پوشه خروجی
را `data` نگذار: روی ویندوز `data` و `DATA` یک پوشه‌اند، پس پوشه خروجی
اگر `data` بود همان پوشه دانلود می‌شد.)

## کل مراحل — همه‌چیز از cmd

همه مراحل را در **cmd** (Command Prompt ویندوز) انجام بده. دانلود دیتاست
هم از cmd است، نیازی به دانلود از مرورگر نیست.

### قدم ۰ — تنظیم یک‌باره کاگل (فقط یک بار)

ابزار kagglehub قبل از دانلود به یک توکن API نیاز دارد. حساب رایگان
کاگل کافی است — دیتاست عمومی است.

۱. در https://www.kaggle.com یک حساب رایگان بساز و وارد شو.
۲. روی عکس پروفایلت کلیک کن → Settings → API. زیر بخش
   **"API Tokens (Recommended)"** روی **"Generate New Token"** کلیک کن.
   کاگل توکن را یک بار نشان می‌دهد — کپیش کن و جایی امن نگهش دار.
   توکن را هیچ‌وقت در چت نفرست و با کسی به اشتراک نگذار.
   (روی "Create Legacy API Key" پایینش کلیک نکن: آن روش قدیمی است.)
۳. در همان پنجره cmd که می‌خواهی دانلود را اجرا کنی، این خط را بزن:
   ```
   set KAGGLE_API_TOKEN=<توکنی که کپی کردی>
   ```
   (در cmd ویندوز دستور `set` است؛ صفحه کاگل `export` نشان می‌دهد که
   همان چیز برای لینوکس/مک است. این خط فقط در همان پنجره cmd کار
   می‌کند، پس دانلود را هم در همان پنجره اجرا کن.)
   راه دیگر: به‌جای خط بالا، توکن را با این دو دستور cmd در یک فایل
   ذخیره کن (به‌جای `<your name>` نام کاربری ویندوزت را بنویس):
   ```
   mkdir C:\Users\<your name>\.kaggle
   echo <توکن> > C:\Users\<your name>\.kaggle\access_token
   ```
۴. این کار فقط یک بار لازم است. بعد از آن همه دانلودها از cmd کار می‌کنند.

### قدم ۱ — ساخت پوشه پروژه و باز کردن cmd در آن

در cmd:

```
mkdir F:\py\teknosharif\ML-Lesson\WEATHER
cd F:\py\teknosharif\ML-Lesson\WEATHER
```

`mkdir` پوشه را می‌سازد، `cd` وارد آن می‌شود. از این به بعد همه دستورهای
زیر در همین پوشه اجرا می‌شوند — بالای cmd باید بنویسد
`F:\py\teknosharif\ML-Lesson\WEATHER>`.

همه فایل‌های پروژه را در همین پوشه بگذار — زیپ از قبل پوشه‌های درست
را دارد (`code/` با فایل‌های پایتون و `docs/` با دو README). از این به
بعد همه دستورهای زیر در همین پوشه اجرا می‌شوند — بالای cmd باید بنویسد
`F:\py\teknosharif\ML-Lesson\WEATHER>`.

### قدم ۲ — نصب پکیج‌ها

```
pip install -r code/requirements.txt
```

این دستور torch و torchvision و scikit-learn و matplotlib و pillow و
kagglehub (برای دانلود دیتاست از کاگل) را نصب می‌کند.

### قدم ۳ — دانلود دیتاست از cmd

```
python code/download_data.py
```

این اسکریپت دیتاست را با kagglehub دانلود می‌کند — فقط سه خط پایتون:
```python
import kagglehub
path = kagglehub.dataset_download("vijayvkb98/ds-dataset")
print("Path to dataset files:", path)
```
kagglehub فایل‌ها را در پوشه کش خودش ذخیره می‌کند، پس اسکریپت بعدش
آن‌ها را در پوشه `DATA/` اینجا در پوشه WEATHER کپی می‌کند.

دیتاست «DS Dataset» (حدود ۲۴۳ مگابایت، ۲۲۰۵ عکس) را دانلود می‌کند
و در پوشه `DATA/` باز می‌کند.

در دانلود، یک پوشه به اسم `datasets/` هست با ۷ زیرپوشه، هر کدام برای
یک نوع هوا — عکس‌ها از قبل بر اساس کلاس مرتب شده‌اند و فایل برچسب
(مثل train.json) وجود ندارد:

| پوشه در دانلود | عکس | کلاس ما |
|---|---|---|
| `Cloudy/` | ۳۱۲ | cloudy (ابری) |
| `Fog/` | ۳۰۰ | foggy (مه‌آلود) |
| `Rainy/` | ۴۳۱ | rainy (بارانی) |
| `Shine/` | ۲۵۹ | sunny (آفتابی) |
| `Snow/` | ۲۰۴ | snowy (برفی) |
| `Sand/` | ۳۲۳ | نادیده گرفته می‌شود |
| `Sunrise/` | ۳۷۶ | نادیده گرفته می‌شود |

فقط از ۵ کلاس از ۷ کلاس استفاده می‌کنیم — در مجموع ۱۵۰۶ عکس.
`Sand` و `Sunrise` کلاس‌های اضافه‌ای هستند که لازمشان نداریم، پس
`prepare_data.py` ردشان می‌کند و تعداد عکس‌هایشان را چاپ می‌کند.

**اگر قبلاً دیتاست قدیمی جاده را دانلود کرده‌ای:** اول پوشه `DATA/`
قدیمی را پاک کن تا دو دیتاست با هم قاطی نشوند. در cmd:
```
rmdir /s /q DATA
```
بعد دوباره `python code/download_data.py` را اجرا کن.

### قدم ۴ — آماده کردن داده

```
python code/prepare_data.py
```

این اسکریپت اسم پوشه هر عکس را می‌خواند (اسم پوشه همان برچسب هواست —
عکس‌ها از قبل بر اساس کلاس مرتب شده‌اند)، هر عکس را در
`prepared/<weather>/` کپی می‌کند، عکس‌های خراب را پاک می‌کند، تعداد عکس هر
کلاس را چاپ می‌کند و داده را به train و val و test تقسیم می‌کند
(۷۰٪ / ۱۵٪ / ۱۵٪)، به‌صورت طبقه‌بندی‌شده (stratified) تا سهم هر کلاس
در هر سه قسمت یکی باشد. اول هم پوشه قدیمی `prepared/` را پاک می‌کند تا
هیچ عکسی از دیتاست قبلی جا نماند. (اسم پوشه `prepared` است نه `data`:
روی ویندوز `data` و `DATA` یک پوشه‌اند، پس پوشه خروجی اگر `data` بود
همان پوشه دانلود می‌شد.)

باید چیزی شبیه این ببینی:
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

تغییر اندازه به 224x224 و نرمال‌سازی با میانگین و انحراف معیار ImageNet
موقعی انجام می‌شود که مدل عکس‌ها را می‌خواند (در transforms)، نه با
بازنویسی فایل‌ها در اینجا.

### قدم ۵ — آموزش CNN کوچک

```
python code/train_cnn.py
```

یک CNN کوچک که از صفر ساخته شده (۳ بلوک کانولوشن + لایه‌های fully
connected، با ۵ خروجی). Adam و CrossEntropyLoss، ۱۰ epoch، batch size
۳۲. در هر epoch دقت train و validation را چاپ می‌کند و بهترین وزن‌ها را
در `model/best_cnn.pth` ذخیره می‌کند.

### قدم ۶ — آموزش ResNet18 (transfer learning)

```
python code/train_resnet.py
```

یک ResNet18 آماده از torchvision که لایه آخرش با ۵ خروجی جایگزین شده
است. اول فقط لایه آخر را ۵ epoch آموزش می‌دهد (بقیه شبکه قفل است)، بعد
کل شبکه را باز می‌کند و ۱۰ epoch دیگر با learning rate کوچک‌تر fine-tune
می‌کند. بهترین وزن‌ها در `model/best_resnet.pth` ذخیره می‌شوند.

### قدم ۷ — آموزش MobileNetV3 (transfer learning)

```
python code/train_mobilenet.py
```

یک MobileNetV3-Small آماده از torchvision که لایه آخرش با ۵ خروجی
جایگزین شده است. شبکه‌ای کوچک و سریع است که برای موبایل ساخته شده، پس
روی CPU سریع آموزش می‌بیند. همان روش ResNet18: اول فقط classifier را
۵ epoch آموزش می‌دهد (بقیه شبکه قفل است)، بعد کل شبکه را باز می‌کند و
۱۰ epoch دیگر با learning rate کوچک‌تر fine-tune می‌کند. بهترین وزن‌ها
در `model/best_mobilenet.pth` ذخیره می‌شوند.

### قدم ۸ — آموزش EfficientNet-B0 (transfer learning)

```
python code/train_efficientnet.py
```

یک EfficientNet-B0 آماده از torchvision که لایه آخرش با ۵ خروجی
جایگزین شده است. EfficientNet یک خانواده شبکه است که عمق و عرض و اندازه
عکس را با هم و به‌صورت متعادل بزرگ می‌کند؛ B0 کوچک‌ترین عضو خانواده
است، پس روی CPU سریع است و با این حال دقت خیلی خوبی برای اندازه‌اش دارد.
همان روش: ۵ epoch فقط classifier، بعد ۱۰ epoch fine-tune با learning
rate کوچک‌تر. بهترین وزن‌ها در `model/best_efficientnet.pth` ذخیره می‌شوند.

### قدم ۹ — ارزیابی و مقایسه

```
python code/evaluate.py
```

هر چهار مدل را روی test set تست می‌کند، Accuracy و Precision و Recall و
F1-score هر کلاس و دقت کلی را چاپ می‌کند، برای هر مدل یک عکس ماتریس
درهم‌ریختگی (confusion matrix) ذخیره می‌کند
(`results/confusion_matrix_cnn.png`، `results/confusion_matrix_resnet.png`،
`results/confusion_matrix_mobilenet.png` و
`results/confusion_matrix_efficientnet.png`)،
چهار مدل را در یک جدول کوچک مقایسه می‌کند و ۱۰ اشتباه بد هر مدل را در یک
عکس ذخیره می‌کند (`results/wrong_predictions_cnn.png`،
`results/wrong_predictions_resnet.png`،
`results/wrong_predictions_mobilenet.png` و
`results/wrong_predictions_efficientnet.png`).

همچنین همه مدل‌های آموزش‌داده‌شده را در پوشه `model/` می‌گذارد، بهترین
مدل (بیشترین دقت تست) را به اسم `model/best_model.pth` ذخیره می‌کند،
جدول نتایج را در `results/results.txt` می‌نویسد و نتایج نهایی را (با
علامت بهترین مدل) آخر این README و آخر `docs/README.md` می‌نویسد.

اگر فایل `.pth` یک مدل هنوز وجود نداشته باشد (چون آن مدل را آموزش
نداده‌ای)، `evaluate.py` می‌گوید کدام فایل نیست و کدام دستور آموزش را
باید بزنی، و آن مدل را رد می‌کند.

## هر فایل چه کار می‌کند

| فایل | کارش |
|---|---|
| `code/download_data.py` | دانلود دیتاست کاگل در پوشه `DATA/` از cmd |
| `code/prepare_data.py` | خواندن پوشه‌های کلاس، مرتب کردن عکس‌ها بر اساس کلاس، چک کردن، تقسیم train/val/test |
| `code/train_cnn.py` | آموزش CNN کوچک از صفر (۱۰ epoch) |
| `code/train_resnet.py` | transfer learning با ResNet18 آماده (۵ + ۱۰ epoch) |
| `code/train_mobilenet.py` | transfer learning با MobileNetV3-Small آماده (۵ + ۱۰ epoch) |
| `code/train_efficientnet.py` | transfer learning با EfficientNet-B0 آماده (۵ + ۱۰ epoch) |
| `code/evaluate.py` | تست هر چهار مدل، ماتریس درهم‌ریختگی، تحلیل خطاها |
| `code/requirements.txt` | پکیج‌هایی که باید نصب شوند |

## Augmentation (فقط برای آموزش)

عکس‌های آموزش `RandomHorizontalFlip` و `RandomRotation` (تا ۱۵ درجه) و
`RandomResizedCrop` و `ColorJitter` (روشنایی) می‌گیرند.
چرا؟ دیتاست کوچک است (حدود ۱۵۰۰ عکس) و عکس‌های هوا از نظر نور خیلی با
هم فرق می‌کنند. augmentation در هر epoch یک نسخه کمی متفاوت از هر عکس
می‌سازد، پس مدل به‌جای حفظ کردن عکس‌ها، خود هوا را یاد می‌گیرد.
عکس‌های validation و test هیچ‌وقت augmentation نمی‌گیرند.

## محدودیت‌ها — راستش را بگویم

- **دیتاست کوچک است.** حدود ۱۵۰۰ عکس برای deep learning کم است.
  مدل‌ها ممکن است عکس‌های آموزش را حفظ کنند به‌جای اینکه واقعاً هوا را یاد بگیرند.
- **فقط صحنه‌های فضای باز هستند.** پس مدل ممکن است روی صحنه‌های دیگر
  (عکس داخل خانه، نمای نزدیک، عکس شب) خوب کار نکند.
- **مه‌آلود و ابری واقعاً سخت است، حتی برای انسان.** هر دو خاکستری و
  کم‌کنتراست هستند. انتظار داشته باش بیشتر اشتباه‌ها بین این دو کلاس باشد.

## چه چیزی بهترش می‌کند

- **داده بیشتر.** عکس‌های بیشتر، از جاهای مختلف و دوربین‌های مختلف.
- **مدل قوی‌تر.** یک مدل بزرگ‌تر را امتحان کن، مثل EfficientNet-B3
  یا ResNet50.
- **تست با عکس‌های شهر خودت.** در شهر خودت در هواهای مختلف عکس بگیر و
  ببین مدل روی آن‌ها چطور کار می‌کند.
- **epoch بیشتر و تنظیم دقیق‌تر.** learning rate دیگری را امتحان کن یا
  بیشتر آموزش بده و دقت validation را زیر نظر بگیر.

## نتایج نهایی

دقت تست روی مجموعه تست:

| مدل | دقت تست |
| --- | --- |
| Custom CNN | 71.43% |
| ResNet18 | 86.58% |
| MobileNetV3 | 86.58% |
| EfficientNet-B0 | 88.31% ⭐ BEST |

بهترین مدل: EfficientNet-B0 — ذخیره شده به اسم model/best_model.pth
