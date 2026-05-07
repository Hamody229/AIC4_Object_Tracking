# ORTrack — AIC4 Guide

**Team:** Aquaphoton Academy  
**Task:** Single-Object Aerial Tracking  
**Model:** ORTrack (DeiT-tiny backbone)

---

## How It Works (Simple Version)

1. You train the model on Colab using the AIC4 + GOT-10k datasets → get a `.pth` weights file
2. You run the model locally using Docker → it reads your test videos and outputs `submission.csv`

---

## Important Links

| What                             | Link                                                                     |
| -------------------------------- | ------------------------------------------------------------------------ |
| Custom ORTrack code              | https://drive.google.com/drive/folders/1Rqqg3Xg4GpUo89G32Wa8QEzw7iwM6w0d |
| Training notebook                | `ORTrack_Training.ipynb` (in this repo)                                  |
| Original ORTrack repo            | https://github.com/wuyou3474/ORTrack                                     |

---

## Part 1 — Training on Google Colab

> **Use the notebook `ORTrack_Training_Script.ipynb`** — just open it in Colab and run cells top to bottom.  
> The steps below explain what each cell does.

### Step 1 — Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

---

### Step 2 — Install Dependencies

```bash
pip install -q timm==0.9.12 einops thop lmdb jpeg4py tb-nightly
pip install -q scipy pandas shapely albumentations tqdm easydict pyyaml sympy==1.12
```

---

### Step 3 — Load the Custom ORTrack

custom ORTrack (with DeiT-tiny edits) is saved at:  
https://drive.google.com/drive/folders/1Rqqg3Xg4GpUo89G32Wa8QEzw7iwM6w0d

The notebook loads it automatically from `ORTrack_backup` in Drive.  
If not found, it clones the original from GitHub (you would need to re-apply the edits).

---

### Step 4 — Download Base Pretrained Weights

The notebook downloads the pretrained ORTrack weights automatically using `gdown`.  
File ID: `1jeUE9ba5uT8AX2GgYAGY4vxZWYMm_Ywb`

---

### Step 5 — Download AIC4 Dataset

The dataset is downloaded directly from Google Drive using `gdown`:

```python
import gdown, zipfile
from tqdm import tqdm

file_id = '1BCn15tLG6vNuFt2JtdTcMde5lk_Nkhd3'
gdown.download(f'https://drive.google.com/uc?id={file_id}', '/content/content_release.zip', quiet=False)

with zipfile.ZipFile('/content/content_release.zip', 'r') as z:
    for f in tqdm(z.namelist()):
        z.extract(f, '/content/raw_data')
```

> Direct link: https://drive.google.com/file/d/1BCn15tLG6vNuFt2JtdTcMde5lk_Nkhd3/view

---

### Step 6 — Download GOT-10k Dataset

The model trains on **85% AIC4 + 15% GOT-10k** for better generalization.

The notebook will look for `got10k.zip` in your Drive at `/content/drive/MyDrive/AIC4/got10k.zip`.  
If not found there, it tries to download it automatically via `gdown`.  
If both fail, manually upload `got10k.zip` to `/content/` in Colab.

> Official GOT-10k site: http://got-10k.aitestunion.com/downloads

---

### Step 6 — Write local.py (The Only Config File You Edit)

The notebook writes this automatically. It tells ORTrack where your datasets are:

```
ORTrack/lib/train/admin/local.py   ← dataset paths for training
ORTrack/lib/test/evaluation/local.py  ← dataset paths for evaluation
```

> **This is the only file you need to edit for training.**

---

### Step 7 — Run Training

```python
!python tracking/train.py \
    --script ortrack \
    --config deit_tiny_patch16_224 \
    --save_dir /content/drive/MyDrive/AIC4/checkpoints \
    --use_wandb 0
```

> Saves checkpoints to Google Drive automatically.  
> If Colab disconnects, re-run setup cells and re-run training — it resumes from the last checkpoint.

---

### Step 8 — Convert the Checkpoint

After training finishes, convert the raw checkpoint to a clean weights file:

```python
import torch

raw = '/content/drive/MyDrive/AIC4/checkpoints/ORTrack_ep0300.pth.tar'
out = '/content/drive/MyDrive/AIC4/checkpoints/model_final.pth'

ckpt = torch.load(raw, map_location='cpu', weights_only=False)
sd   = ckpt.get('net', ckpt.get('model', ckpt))
sd   = {k.replace('module.', ''): v for k, v in sd.items()}
torch.save(sd, out)
print('Saved to', out)
```

Then copy `model_final.pth` to your local machine:

```
D:\AIC4\data\weights\model_final.pth
```

---

### Step 9 — Back Up Your Custom ORTrack to Drive

Run this any time you edit the ORTrack code so you don't lose changes on Colab reset:

```python
import shutil, os
source = '/content/ORTrack'
backup = '/content/drive/MyDrive/ORTrack_backup'
if os.path.exists(backup):
    shutil.rmtree(backup)
shutil.copytree(source, backup)
print('Backed up.')
```

---

## Part 2 — Running Inference with Docker

### Step 1 — Your Local Folder Structure

```
D:\AIC4\
├── Dockerfile
├── main.py
├── processing_utils.py
├── requirements.txt
├── ORTrack_Training_Script.ipynb
├── ORTrack\                    ← custom ORTrack code
└── data\
    ├── metadata\
    │   └── contestant_manifest.json
    ├── dataset1\
    │   ├── basketball\
    |   |   ├── basketball.mp4
    |   |   └── anottation.txt
    |   ├──
    |   .........
    |
    |── dataset2\
    │   ├── Animal1\
    |   |   ├── Animal1_30.mp4
    |   |   └── anottation.txt
    |   ├──
    |   .........
    |
    └── weights\
        └── model_final.pth
```

---

### Step 2 — The Manifest File

For a quick test with your own video, `contestant_manifest.json` should look like:

```json
{
  "public_lb": {
    "test_seq_001": {
      "video_path": "videos/test.mp4",
      "annotation_path": "metadata/test_bbox.txt",
      "n_frames": 300
    }
  }
}
```

> For the real data, replace this with the official manifest.

---

### Step 3 — The Annotation File

`test_bbox.txt` contains the bounding box of your target in frame 0.

---

### Step 4 — Build the Docker Image

```powershell
cd D:\AIC4
docker build -t ortrack-aic4:latest .
```

> First build takes 10–20 minutes. Rebuilds are much faster.

---

### Step 5 — Run Inference

```powershell
docker run --rm --gpus all `
  -v D:\AIC4\data:/workspace/data `
  -e CONFIG_NAME=deit_tiny_patch16_224 `
  ortrack-aic4:latest
```

Output is saved to:

```
D:\AIC4\data\submission.csv
```

> This CSV is your final competition submission.

---

## Output Format

```
id,x,y,w,h
test_seq_001_0,120,45,80,60
test_seq_001_1,122,46,80,60
...
```

| Column | Meaning                                   |
| ------ | ----------------------------------------- |
| `id`   | sequence name + frame number              |
| `x, y` | top-left corner of bounding box (pixels)  |
| `w, h` | width and height of bounding box (pixels) |

---

## Model Details

| Property            | Value                        |
| ------------------- | ---------------------------- |
| Architecture        | ORTrack                      |
| Backbone            | DeiT-tiny patch16 224         |
| Training Data       | AIC4 (85%) + GOT-10k (15%)   |
| Base Pretrain       | GOT-10k + Lasot + Coco +     |
|                     | TrackingNet (ORTrack_ep0300) |
| Training Platform   | Google Colab                 |
| Input Template Size | 128 × 128                    |
| Input Search Size   | 256 × 256                    |

---

## Troubleshooting

**Docker daemon not running:**

```
ERROR: failed to connect to the docker API
```

→ Open Docker Desktop and wait until the whale icon stops animating.

**No GPU found inside container:**

```
device: cpu
```

→ Make sure you passed `--gpus all` and nvidia-container-toolkit is installed.

**Missing weights file:**

```
FileNotFoundError: No checkpoint found
```

→ Place `model_final.pth` in `D:\AIC4\data\weights\`

**numpy import error on container start:**
→ Rebuild with `--no-cache` flag:

```powershell
docker build --no-cache -t ortrack-aic4:latest .
```

**Colab disconnected during training:**
→ Re-run cells 1, 4, 5, 9 then re-run the training cell. It resumes automatically from the last saved checkpoint.
