# MaskCheck

MaskCheck is a local web application for detecting whether faces in an uploaded image are wearing a mask. It combines the existing Keras mask classifier with OpenCV's face detector.

## Structure

`backend/app.py` contains the Flask API and inference logic. `frontend/` contains the web page, styles, and browser JavaScript. The existing mask model is loaded from `mask_detector.h5`; it is a compatibility copy of the original `mask_detector.model` file for Keras 3.

There is no database because predictions are stateless: images are processed in memory and not saved. A database can be added later for accounts, prediction history, or analytics.

## Run locally

From the `mini_Project` directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
python backend\app.py
```

Open http://127.0.0.1:5000, choose an image, and click **Analyze image**.

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` and activate again. TensorFlow installation may take a few minutes and requires a compatible Python version.
