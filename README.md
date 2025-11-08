
# 🎥 Human Action Recognition (3D-CNN & CNN+LSTM)

This repository contains a demo web app and training artifacts for human action recognition.
You can upload a short video and get a predicted action class using one of two models included:

- 3D-CNN (PyTorch) — end-to-end 3D convolutional model
- CNN + LSTM (TensorFlow/Keras) — MobileNetV2 feature extractor + LSTM sequence classifier

The demo UI is implemented with `streamlit` in `app.py`.

---

## Table of contents

- [Project status](#project-status)
- [Repository structure](#repository-structure)
- [Quick start (run demo)](#quick-start-run-demo)
- [How the demo works](#how-the-demo-works)
- [Model artifacts](#model-artifacts)
- [Training notebooks](#training-notebooks)
- [Dataset layout](#dataset-layout)
- [Dependencies](#dependencies)
- [Notes, caveats & tips](#notes-caveats--tips)
- [Next steps](#next-steps)
- [License & contact](#license--contact)


## Project status

- Demo app present and ready to run locally (CPU supported; GPU optional).
- Pretrained model files included (`3dcnn.pth`, `convolstm.h5`).
- Training notebooks are provided but cells are un-executed — use them as starting points to retrain or fine-tune.


## Repository structure

Key files and folders:

- `app.py` — Streamlit demo UI and inference code (choose model, upload video).
- `requirements.txt` — Python dependencies used by the project.
- `3dcnn.pth` — Saved PyTorch 3D-CNN model weights (inference-ready).
- `convolstm.h5` — Saved Keras model for CNN+LSTM approach.
- `3dcnn.ipynb` — Notebook with 3D-CNN training/experiments.
- `convolstm.ipynb` — Notebook for CNN+LSTM training (MobileNetV2 features + LSTM).
- `data/` — Dataset folder (contains `train/`, `val/`, `test/` folders and CSV manifests).
- `extracted_frames.zip` — (optional) pre-extracted frames archive used for training experiments.


## Quick start (run demo)

These steps assume you're on Windows PowerShell (default for this workspace). Adapt commands for other shells.

1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. Run the Streamlit app:

```powershell
streamlit run app.py
```

4. In the browser UI you'll be able to choose a model ("3D CNN (PyTorch)" or "CNN + LSTM (TensorFlow)") and upload an MP4/AVI/MOV video. The app will return a predicted action label.


## How the demo works

- `app.py` provides a minimal UI and inference pipeline. High-level flow:
	- Load model artifact depending on the selected option:
		- PyTorch: `torch.load('3dcnn.pth', map_location=torch.device('cpu'))`
		- TensorFlow: `tf.keras.models.load_model('convolstm.h5')`
	- Read uploaded video frames with `cv2.VideoCapture` and resize/pad to a fixed number of frames.
	- For the CNN+LSTM model, MobileNetV2 (Keras) extracts per-frame features (pooled 1280-d embeddings) which are fed to the LSTM classifier.
	- For the 3D-CNN model, the raw frame tensor is preprocessed and passed into the PyTorch model directly.
	- The code maps model outputs to action labels listed in `app.py` (`CLASS_NAMES`).


## Model artifacts

- `3dcnn.pth` — PyTorch checkpoint. The app uses `torch.load(..., map_location='cpu')` so it will run on CPU if a GPU is not available. If you want GPU inference, load to the appropriate device.
- `convolstm.h5` — Keras HDF5 model. The TensorFlow model expects MobileNetV2 features with shape `(1, SEQ_LEN, 1280)` where `SEQ_LEN` in `app.py` is 20.

Model details (from the repo):
- Image input size (raw frames): 64x64 (see `IMG_SIZE` in `app.py`).
- MobileNet input for feature extraction: 224x224 (internally handled in `app.py`).
- Maximum frames processed from the uploaded video: 40 (`MAX_FRAMES`), then truncated/padded to `SEQ_LEN=20` for the sequence model.


## Training notebooks

- `3dcnn.ipynb` — (PyTorch) contains model architecture and training loop for the 3D-CNN approach. Use this notebook to retrain or adapt the 3D model.
- `convolstm.ipynb` — (Keras/TensorFlow) shows feature extraction with MobileNetV2 and LSTM training for sequence classification.

Notes:
- The notebooks in this repository are present but cells are currently unexecuted. They are intended as starting points rather than turnkey training scripts.
- If you plan to retrain, ensure you have a GPU and the appropriate CUDA/CuDNN versions for your installed PyTorch/TensorFlow.


## Dataset layout

The `data/` folder contains three CSV files at the top-level and the `train/`, `val/`, `test/` directories organized by action class. Typical layout:

- `data/train/<class_name>/...` — training videos/frames
- `data/val/<class_name>/...` — validation set
- `data/test/<class_name>/...` — test set
- `data/train.csv`, `data/val.csv`, `data/test.csv` — optional manifest CSVs listing examples and labels used by the notebooks


## Dependencies

Primary dependencies are captured in `requirements.txt`:

- numpy
- pandas
- torch
- torchvision
- opencv-python-headless
- tensorflow
- streamlit

Note: TensorFlow and PyTorch versions can be sensitive to your platform and GPU drivers. If you run into install issues, prefer installing TensorFlow and PyTorch from their official installation guides (choose suitable CUDA versions), then install the remaining packages with `pip`.


## Notes, caveats & tips

- CPU vs GPU: The demo will run on CPU but will be slower — feature extraction with MobileNetV2 and any large model inference can be relatively slow on CPU. For training you likely need a GPU.
- TensorFlow compatibility: The included `convolstm.h5` was saved with a Keras/TensorFlow version compatible with the model code. If you hit `load_model` errors, try matching your TensorFlow minor version or re-exporting the model using saved_model format.
- PyTorch checkpoints: `torch.load(..., map_location='cpu')` is used in the app for portability. If you plan to load the model class and state dict instead, adapt the notebook accordingly.
- Video length: The app limits frames to `MAX_FRAMES=40` and sequence length to `SEQ_LEN=20`. If you upload very short videos, they’ll be zero-padded; very long videos are truncated.


## Next steps / Improvements

- Add a lightweight CLI script for batch inference.
- Add unit tests for preprocessing and a small test video to validate end-to-end behavior.
- Containerize the app (Docker) with GPU support for easier deployment.
- Convert notebooks into reproducible training scripts with CLI args and configuration files.


---
