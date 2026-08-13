# Fire Detection Using Deep Learning Image Classification

## What the project does

This beginner-level computer vision project classifies one uploaded image as **Fire** or **No Fire**. It does not locate fire with boxes and it is not a real emergency alarm system.

## Technologies

- **Python** runs the project scripts.
- **TensorFlow/Keras** trains and loads the neural network.
- **MobileNetV2** provides visual features learned from ImageNet.
- **Pillow and NumPy** prepare uploaded images.
- **Scikit-learn** calculates test metrics.
- **Matplotlib** creates the training graphs and confusion matrix.
- **Streamlit** provides the simple upload interface.

## Dataset

The project uses the [FIRE Dataset on Kaggle](https://www.kaggle.com/datasets/phylake1337/fire-dataset). The downloaded archive contains 755 Fire images and 244 No Fire images. The preparation script checks all images, removes exact duplicates, and creates separate training, validation, and test sets.

The classes are imbalanced, so training uses class weights. In simple terms, mistakes on the smaller No Fire class are given more importance during learning.

## How the system works

```text
Image -> resize to 224 x 224 -> MobileNetV2 preprocessing
      -> frozen MobileNetV2 features -> binary classifier -> result
```

The model output is the probability of **Fire**. A probability of 0.5 or above is Fire; otherwise it is No Fire. The displayed confidence comes directly from this output.

## Installation

Open PowerShell in this project folder and run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Prepare the dataset

```powershell
python prepare_dataset.py --archive "E:\Ravensbourne\July 2026\Fire detection Dataset\archive.zip"
```

This creates `dataset/train`, `dataset/validation`, and `dataset/test`. Seed 42 makes the split reproducible.

## Training and evaluation

```powershell
python train.py
```

Training and evaluation are intentionally combined in one clear script. The unseen test set is loaded only after training. The trained model is saved at `models/fire_detector.keras`.

Evaluation evidence is saved in `results`, including:

- `metrics.json` - accuracy, precision, recall, F1-score, and detailed results
- `training_accuracy.png` and `training_loss.png` - learning graphs
- `confusion_matrix.png` - correct and incorrect test predictions
- `test_cases.csv` - ten unseen example cases
- `final_results.txt` - a short record of final results

## Run the application

```powershell
streamlit run app.py
```

Open the local address shown in the terminal, upload a PNG or JPEG image, and read the prediction and confidence.

## Project documents

- `docs/report.md` - approximately 500 words of university documentation
- `docs/test_report.md` - predefined tests and actual outcomes
- `docs/fire_detection_presentation.pptx` - editable eight-slide presentation
- `docs/presentation_outline.md` - presentation structure
- `docs/presentation_script.md` - beginner-friendly speaking script
- `docs/viva_notes.md` - simple explanations and likely questions
- `ASSIGNMENT_CHECKLIST.md` - final comparison with the official brief

## Limitations

- This is an educational prototype, not a certified fire safety system.
- It classifies the whole image and does not locate fire with bounding boxes.
- The dataset mostly contains outdoor scenes and is relatively small.
- Unusual lighting or scenes unlike the training data can cause mistakes.
- The system must never replace smoke detectors, alarms, or emergency services.

## GitHub

GitHub repository: **[ADD FINAL REPOSITORY LINK]**
