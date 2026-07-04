# Cats vs Dogs Image Classifier — Transfer Learning (MobileNetV2 & ResNet18)

## Overview
This project implements and compares two transfer-learning-based image classifiers that distinguish cats from dogs — one using a **MobileNetV2** backbone and one using **ResNet18**, both pretrained on ImageNet. Only the classifier head is trained, making the approach fast and efficient even on CPU-only hardware, while the pretrained convolutional layers provide strong, transferable feature extraction.

## Methodology
- **Backbones:** MobileNetV2 and ResNet18 (ImageNet-pretrained, frozen feature extractors)
- **Custom classifier head:** Dropout → Linear(64) → ReLU → Dropout → Linear(2)
- **Framework:** PyTorch
- **Data augmentation:** random horizontal flip, random rotation (±15°), color jitter (brightness/contrast/saturation)
- **Optimization:** Adam optimizer, ReduceLROnPlateau LR scheduler, early stopping on validation loss (patience = 3)
- **Evaluation:** confusion matrix, precision/recall/F1 per class, accuracy/loss curves, qualitative sample-prediction grids

## Dataset
This project trains on **real cat and dog photographs**, sourced from a public GitHub-hosted mirror of the classic Kaggle Dogs vs. Cats dataset (150 images per class, split 80/20 into train/validation — 120 train and 30 validation images per class).

## Project Structure
```
cats-vs-dogs-classifier/
├── data_real/                     # raw downloaded images
├── data_real_split/
│   ├── train/{cats,dogs}/
│   └── val/{cats,dogs}/
├── outputs/
│   ├── mobilenet_v2_catsdogs.pth
│   ├── resnet18_catsdogs.pth
│   ├── training_curves_mobilenet_v2.png
│   ├── training_curves_resnet18.png
│   ├── confusion_matrix_mobilenet_v2.png
│   ├── confusion_matrix_resnet18.png
│   ├── sample_predictions_mobilenet_v2.png
│   ├── sample_predictions_resnet18.png
│   └── results_summary.json
├── download_real_data.py
├── split_real_data.py
├── train.py
└── README.md
```

## Results

| Model         | Val Accuracy | Precision (Cats) | Recall (Cats) | F1 (Cats) | Precision (Dogs) | Recall (Dogs) | F1 (Dogs) |
|---------------|:------------:|:-----------------:|:--------------:|:----------:|:------------------:|:---------------:|:----------:|
| MobileNetV2   | 0.967        | 0.97               | 0.97            | 0.97       | 0.97                | 0.97             | 0.97       |
| ResNet18      | 0.983        | 1.00               | 0.97            | 0.98       | 0.97                | 1.00             | 0.98       |

Both models converge within 5-6 epochs on real photographs, with realistic (non-trivial) learning curves — validation loss decreases with occasional fluctuation, and the LR scheduler triggers a learning-rate drop for MobileNetV2 mid-training. ResNet18 achieves slightly higher accuracy, consistent with its larger capacity, at the cost of roughly 2x longer training time per epoch on CPU.

Full accuracy/loss curves, confusion matrices, and sample prediction grids for both models are available in `outputs/`.

## How to Run
```bash
python -m venv venv
venv\Scripts\Activate.ps1
pip install torch torchvision numpy matplotlib pillow scikit-learn seaborn

python download_real_data.py   # downloads real cat/dog images
python split_real_data.py      # splits into train/val folders
python train.py                # trains + evaluates both models, saves all artifacts
```

## Key Engineering Decisions
- **Frozen backbones:** since only the classifier head is trained, both models train efficiently on CPU without a GPU.
- **LR scheduling + early stopping:** prevents overfitting and wasted compute once validation loss plateaus.
- **Two-architecture comparison:** demonstrates the ability to benchmark and reason about architecture trade-offs (accuracy vs. inference cost vs. model size) rather than relying on a single model.
- **Resilient data pipeline:** the download script validates each image (rejecting broken/HTML-error responses), handles missing files gracefully, and enforces a hard time cutoff, making the pipeline robust against flaky network conditions.

## Limitations & Future Work
- Trained on a relatively small sample (150 images/class); a larger training set (the full 25,000-image Kaggle dataset) would likely improve robustness and generalization further.
- Next steps: scale to the full dataset, add Grad-CAM visual explanations for model interpretability, and benchmark inference latency and model size trade-offs across architectures for deployment scenarios.