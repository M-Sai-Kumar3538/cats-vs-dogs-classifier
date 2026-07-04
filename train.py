import os
import time
import copy
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

torch.manual_seed(42)
device = torch.device("cpu")
os.makedirs("outputs", exist_ok=True)

# ---------- Data ----------
IMG_SIZE = 224
BATCH_SIZE = 16

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder("data_real_split/train", transform=train_tf)
val_ds = datasets.ImageFolder("data_real_split/val", transform=val_tf)
val_ds_raw = datasets.ImageFolder("data_real_split/val", transform=val_tf)  # for sample grid

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

class_names = train_ds.classes
print("Classes:", class_names)
print("Train size:", len(train_ds), "Val size:", len(val_ds))


def build_model(arch="mobilenet_v2"):
    if arch == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        for p in model.features.parameters():
            p.requires_grad = False
        in_feats = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_feats, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )
    elif arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for p in model.parameters():
            p.requires_grad = False
        in_feats = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_feats, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )
    return model.to(device)


def get_trainable_params(model, arch):
    if arch == "mobilenet_v2":
        return model.classifier.parameters()
    else:
        return model.fc.parameters()


def train_model(arch, epochs=6, patience=3):
    print(f"\n===== Training {arch} =====")
    model = build_model(arch)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(get_trainable_params(model, arch), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        start = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - start
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.6f} | Time: {elapsed:.1f}s")

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    return model, history


def evaluate_model(model, arch):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    report_text = classification_report(all_labels, all_preds, target_names=class_names)
    print(f"\nClassification Report ({arch}):\n{report_text}")

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {arch}")
    plt.tight_layout()
    plt.savefig(f"outputs/confusion_matrix_{arch}.png")
    plt.close()

    return report, cm


def plot_history(history, arch):
    epochs_range = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history["train_acc"], label="Train Acc")
    plt.plot(epochs_range, history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy - {arch}")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history["train_loss"], label="Train Loss")
    plt.plot(epochs_range, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss - {arch}")
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"outputs/training_curves_{arch}.png")
    plt.close()


def save_prediction_grid(model, arch, n=8):
    model.eval()
    imgs_shown = 0
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.flatten()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    loader = DataLoader(val_ds_raw, batch_size=1, shuffle=True)
    with torch.no_grad():
        for imgs, labels in loader:
            if imgs_shown >= n:
                break
            outputs = model(imgs.to(device))
            _, pred = torch.max(outputs, 1)

            img_np = imgs[0].permute(1, 2, 0).numpy()
            img_np = std * img_np + mean
            img_np = np.clip(img_np, 0, 1)

            ax = axes[imgs_shown]
            ax.imshow(img_np)
            true_label = class_names[labels.item()]
            pred_label = class_names[pred.item()]
            color = "green" if true_label == pred_label else "red"
            ax.set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=10)
            ax.axis("off")
            imgs_shown += 1

    plt.tight_layout()
    plt.savefig(f"outputs/sample_predictions_{arch}.png")
    plt.close()


if __name__ == "__main__":
    results_summary = {}

    for arch in ["mobilenet_v2", "resnet18"]:
        model, history = train_model(arch, epochs=6, patience=3)
        report, cm = evaluate_model(model, arch)
        plot_history(history, arch)
        save_prediction_grid(model, arch)
        torch.save(model.state_dict(), f"outputs/{arch}_catsdogs.pth")

        results_summary[arch] = {
            "val_accuracy": report["accuracy"],
            "precision_cats": report[class_names[0]]["precision"],
            "recall_cats": report[class_names[0]]["recall"],
            "f1_cats": report[class_names[0]]["f1-score"],
            "precision_dogs": report[class_names[1]]["precision"],
            "recall_dogs": report[class_names[1]]["recall"],
            "f1_dogs": report[class_names[1]]["f1-score"],
        }

    with open("outputs/results_summary.json", "w") as f:
        json.dump(results_summary, f, indent=2)

    print("\n===== Final Comparison =====")
    for arch, metrics in results_summary.items():
        print(f"{arch}: Val Accuracy = {metrics['val_accuracy']:.4f}")

    print("\nAll outputs saved in outputs/ directory.")
