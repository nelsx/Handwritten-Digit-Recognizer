# Handwritten Digit Recognizer

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit 1.67.0](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B?logo=streamlit&logoColor=white)
![TensorFlow 2.21.0](https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?logo=tensorflow&logoColor=white)

A Streamlit app that recognizes one handwritten digit (**0–9**) from a drawing or uploaded image. Choose the ANN or CNN model and view the predicted digit, confidence score, and probability chart.

> [!NOTE]
> This repository contains the runtime files and saved models for the app. Training data, model-training notebooks, and evaluation reports are part of the full project, but are not needed to run predictions.

## Contents

- [Features](#features)
- [Prediction flow](#prediction-flow)
- [Project structure](#project-structure)
- [Models](#models)
- [Run locally](#run-locally)
- [Deploy to Streamlit Community Cloud](#deploy-to-streamlit-community-cloud)
- [Troubleshooting](#troubleshooting)

## Features

- Draw a digit on the canvas or upload a picture.
- Switch between the ANN and CNN; the CNN is selected by default.
- See the predicted digit, confidence, probabilities for digits 0–9, and the processed 28 × 28 image.
- Undo the last stroke or clear the canvas.
- Upload PNG, JPG, JPEG, BMP, or WEBP images.
- Clean uploaded photos to reduce shadows, ruled lines, and small marks.

The app predicts **one digit per image**. A large, clear, centered digit usually works best.

## Prediction flow

1. The app receives a drawing or uploaded image.
2. Uploaded photos are corrected for orientation and cleaned up. Canvas drawings go directly to preprocessing.
3. The shared preprocessing function converts the image to grayscale, adjusts contrast and polarity, crops and centers the digit, and resizes it to 28 × 28 pixels.
4. Pixel values are normalized to 0–1. The app formats the image for the selected model.
5. The model returns probabilities for digits 0–9. The app displays the most likely digit and its confidence.

The ANN expects 784 flattened pixel values. The CNN expects a 28 × 28 image with one grayscale channel. The app selects the input format from the loaded model's input shape.

Uploaded images are processed in memory; the app code does not save them to disk. Confidence is a model estimate and does not guarantee a correct prediction.

## Project structure

Keep these paths and filenames unchanged so the app can import its helpers and locate both models:

```text
repository-root/
├── app.py
├── photo_cleanup.py
├── requirements.txt
├── README.md
├── models/
│   ├── ann_mnist_model.keras
│   └── cnn_final.keras
└── src/
    ├── __init__.py
    └── preprocessing/
        ├── __init__.py
        └── image_preprocessing_110527.py
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit app entry point, model selection, prediction, and result display. |
| `photo_cleanup.py` | Extra cleanup for uploaded photographs. |
| `src/preprocessing/image_preprocessing_110527.py` | Prepares a drawing or cleaned photo for model input. |
| `models/ann_mnist_model.keras` | Saved ANN model. |
| `models/cnn_final.keras` | Saved CNN model. |
| `requirements.txt` | Python packages needed to run the app. |

The app uses a model from `models/retrained/` if a matching file is present; otherwise, it uses the saved model in `models/`.

## Models

| Model | File | Input | Validation accuracy reported by the project |
|---|---|---|---:|
| ANN | `models/ann_mnist_model.keras` | 784 values | 97.80% |
| CNN | `models/cnn_final.keras` | 28 × 28 × 1 | 99.52% |

The evaluation compared both models on the same 8,400-image validation set and recommended the CNN. These results describe that validation set; accuracy can differ for individual handwriting styles and photos.

## Run locally

Use Python 3.12, the version specified for the application. Open a terminal in the repository root—the folder containing `app.py`—and run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit in your browser.

## Deploy to Streamlit Community Cloud

### 1. Upload the app files to GitHub

Create a GitHub repository. Extract the deployment package and upload the **contents** of its `streamlit-deployment` folder to the repository root. Keep `models/` and `src/` as folders, with `app.py` and `requirements.txt` at the root. Upload the extracted files rather than the ZIP itself.

The model files fit within GitHub's browser upload limit. The larger CSV datasets are not included here because the deployed app uses the saved models to make predictions; it does not train from those CSVs.

See [GitHub's instructions for adding files](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository).

### 2. Deploy the repository

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect your GitHub account.
2. Select **Create app**.
3. Choose your repository, the `main` branch, and `app.py` as the app file.
4. In **Advanced settings**, select Python 3.12 if it is not already selected.
5. Select **Deploy**.

Community Cloud installs dependencies from `requirements.txt`. Keep it beside `app.py` at the repository root. See Streamlit's [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

After deployment, Streamlit provides a shareable app address. Commits to the connected GitHub repository update the deployed app. You need admin access to the repository; see Streamlit's [GitHub connection guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account).

## Troubleshooting

### Model file not found

Check that both `.keras` files are in `models/` and their filenames match the project structure above.

### Helper module not found

Check that `photo_cleanup.py` is beside `app.py` and `image_preprocessing_110527.py` is in `src/preprocessing/`. Preserve the folder names.

### Dependency installation fails

Check the deployment logs and confirm that `requirements.txt` is at the repository root and has its original filename.

### Predictions seem incorrect

Try one clear digit per image. Faint, crowded, unusually shaped, or poorly lit digits can be misclassified, and high confidence does not guarantee correctness.
