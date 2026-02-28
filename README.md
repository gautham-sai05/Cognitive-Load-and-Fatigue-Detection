# Cognitive Load & Fatigue Detection

Real-time face-based classifier for **LOW / MEDIUM / HIGH** cognitive load with drowsy/look-away safeguards. Uses MobileNetV2 fine-tuning on 96×96 RGB inputs and Haar cascades for lightweight runtime checks.

## Quick Start
1) **Activate env**
   - `source .venv/bin/activate`
2) **Install deps**
   - `pip install -r requirements.txt`
3) **Run inference** (webcam)
   - `python predict.py`
   - Press `ESC` to exit.
4) **Train** (expects `dataset_final/{low,medium,high}`)
   - `python train.py`
   - Outputs: `model.h5` (and `class_indices.json`).

## Dataset (sources & mapping)
- Smiling vs Non-Smiling Face Dataset — neutral/non-smile → **LOW**; smiles for variation. Source: https://www.kaggle.com/datasets/chazzer/smiling-or-not-face-data
- Drowsiness Detection Dataset — eye closure/fatigue cues for **DROWSY** heuristics. Source: https://doi.org/10.1007/978-981-33-6893-4_6
- FER2013 — neutral → **LOW**; angry/disgust mapped toward **MEDIUM/HIGH**. Source: https://www.kaggle.com/datasets/msambare/fer2013

## Data Prep
- Images resized to 96×96, RGB, normalized to [0,1].
- Augmentations: rotation, brightness/zoom/shift, horizontal flip.
- Balancing: LOW expanded (~6000), MEDIUM/HIGH ~1000 each; class weights used in training.


## Training Details (train.py)
- Base: MobileNetV2 (include_top=False), fine-tune last ~30 layers.
- Head: GlobalAveragePooling2D → Dense(128, relu) → Dropout(0.4) → Dense(num_classes, softmax).
- Loss: categorical crossentropy with label smoothing.
- Optimizer: Adam (1e-4); callbacks: ReduceLROnPlateau, EarlyStopping, ModelCheckpoint.
- Validation split: 0.2 from training generator.

## Inference Logic (predict.py)
- Preprocess: 96×96 RGB, normalized.
- Quality gates: face size check, histogram equalization.
- Cascades: face, eyes; look-away via face position; drowsy via eyes-missing frames with hold.
- Decision: confidence + gap thresholding to stabilize MEDIUM; MEDIUM→LOW fallback for weak confidence; HIGH requires strong confidence.
- Smoothing: deque history for stable labels; FPS + label overlay.

## Paths & Artifacts
- Model: `model.h5`
- Labels: `class_indices.json`
- Data: `dataset_final/{low,medium,high}`

## Troubleshooting
- **No webcam / prediction fails:** ensure camera access, and `opencv-python(-headless)` is installed.
- **Imports missing:** `pip install -r requirements.txt` inside `.venv`.
- **Class bias:** adjust thresholds in `predict.py` (`CONF_THRESHOLD`, `MEDIUM_TO_LOW`, `GAP_THRESHOLD`, drowsy hold frames).
- **Slow inference:** ensure using CPU-optimized wheels; reduce history length if needed.

## Notes
- Labels are derived interpretations from combined datasets; intended for research/demo use, not medical or safety-critical deployment.
