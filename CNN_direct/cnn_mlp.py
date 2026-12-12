"""Direct CNN: six-axis IMU window (plus squared accel/gyro magnitudes) -> 1D CNN. Run: python CNN_direct/cnn_mlp.py"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")  # Save plots even without a graphical desktop.
import matplotlib.pyplot as plt

# ----------------------- Configuration -----------------------
SEED = 42
SAMPLE_RATE_HZ = 48.741
WINDOW_SIZE = 147
VALIDATION_MODE = "FIR"   # trained on all three filter modes, validated on FIR
EPOCHS = 200
BATCH_SIZE = 128
POOL_BINS = 8
DROPOUT = 0.20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
LR_FACTOR = 0.5
LR_PATIENCE = 5
MIN_LR = 1e-5
EARLY_STOP_PATIENCE = 25
STRIDED_CHANNELS = 12

# Physical augmentation (PCFiles/dataset/physical_augment.py): time warp with shifted centre and amplitude gain.
AUGMENT = dict(p=0.8, speed=0.2, shift=0.1, gain=0.25)
RESULTS = Path(__file__).resolve().parent / "results"


def fixed_source_split(metadata):
    """Keep the generator's training split and use its full original holdout for validation."""
    ids = metadata["recording_ids"]
    categories = metadata["categories"]
    split = metadata["splits"]
    train = np.flatnonzero(split == "train")
    validation = np.flatnonzero(split == "validation")
    if not np.all(categories[validation] == "O") or not np.all(split[categories != "O"] == "train"):
        raise ValueError("Generated recordings must never enter evaluation.")
    assert len(set(ids[train]) & set(ids[validation])) == 0
    return train, validation


def make_training_data(X, y, metadata, indices):
    """Attach source identity to normalized windows, in the same row order."""
    mixture = metadata["mixture"]
    data = TensorDataset(torch.from_numpy(np.ascontiguousarray(X.transpose(0,2,1))).float(),
                         torch.as_tensor(y, dtype=torch.long))
    data.source_mixture = mixture
    data.source_categories = metadata["categories"][indices]
    data.source_weights = metadata["sampling_weights"][indices]
    ids = metadata["recording_ids"][indices]
    counts = {c: len(np.unique(ids[data.source_categories == c])) for c in "OAS"}
    if counts != mixture["counts"]:
        raise ValueError(f"Training pool mismatch: {counts} != {mixture['counts']}")
    print("Training source recordings:", counts, "sampling fractions:", mixture["fractions"])
    return data


def training_loader(data, seed):
    mixture = data.source_mixture
    from PCFiles.dataset.source_sampler import SourceBatchSampler
    sampler = SourceBatchSampler(data.source_categories, mixture["fractions"], BATCH_SIZE,
                                 mixture["steps_per_epoch"], seed, weights=data.source_weights,
                                 labels=data.tensors[1].numpy() if mixture.get("sampling_weight_column") else None)
    return DataLoader(data, batch_sampler=sampler)


def report_source_draws(loader):
    counts = loader.batch_sampler.audit()
    print("Actual training source draws:", counts)
    return counts


def make_dataset(recordings, labels, indices):
    """Stack the selected prepared windows (147 x 6) and their labels."""
    windows = recordings[indices]
    if windows.shape[1] != WINDOW_SIZE or not np.isfinite(windows).all():
        raise ValueError(f"Expected finite windows of {WINDOW_SIZE} samples, got {windows.shape}.")
    return windows, labels[indices].astype(np.int32)


def append_squared_magnitude(inputs):
    """(B, 6, T) -> (B, 8, T): the six axes, then the squared accel and gyro magnitudes."""
    return torch.cat([inputs, inputs[:, :3].square().sum(dim=1, keepdim=True),
                      inputs[:, 3:].square().sum(dim=1, keepdim=True)], dim=1)


class IMUCNN(nn.Module):
    """Six-axis IMU CNN with squared accel/gyro magnitudes derived in forward."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(8, 32, kernel_size=15, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 16, kernel_size=7, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(POOL_BINS),
            nn.Flatten(start_dim=1),
            nn.Dropout(p=DROPOUT),
        )
        self.classifier = nn.Linear(16*POOL_BINS, 5)

    def forward(self, x):
        return self.classifier(self.features(append_squared_magnitude(x)))


class StridedIMUCNN(nn.Module):
    """Smaller temporal-style CNN that retains the direct model's magnitude inputs."""
    def __init__(self, channels=STRIDED_CHANNELS):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(8, channels, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.average_pool = nn.AdaptiveAvgPool1d(4)
        self.dropout = nn.Dropout(p=DROPOUT)
        self.classifier = nn.Linear(channels * 5, 5)

    def forward(self, x):
        features = self.features(append_squared_magnitude(x))
        pooled = torch.cat(
            [self.average_pool(features), features.amax(dim=-1, keepdim=True)],
            dim=-1,
        )
        return self.classifier(self.dropout(pooled.flatten(start_dim=1)))


def make_loader(X, y):
    # NumPy recordings are (batch, time, channels). PyTorch Conv1d
    # expects (batch, channels, time). Keep sensor ordering unchanged.
    inputs = torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1))).float()
    targets = torch.from_numpy(y.astype(np.int64))
    return DataLoader(TensorDataset(inputs, targets), batch_size=BATCH_SIZE,
                      generator=torch.Generator().manual_seed(SEED))


def run_epoch(model, loader, criterion, device, optimizer=None, augment=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad()
                inputs = augment(inputs)
            logits = model(inputs)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            n = targets.size(0)
            total_loss += loss.item() * n
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += n
    return total_loss / total, correct / total


def main():
    from Data_extraction import load_data, CLASSES, DATA_PATH
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--architecture", choices=("direct", "strided"), default="strided",
                        help="strided is the deployed architecture. Use direct for the earlier CNN.")
    parser.add_argument("--results", type=Path,
                        help="Output directory (default: architecture-specific results folder).")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    results = args.results or (
        RESULTS if args.architecture == "direct" else RESULTS / "strided_12_experiment"
    )

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch device: {device}")

    results.mkdir(parents=True, exist_ok=True)
    recordings, labels, metadata = load_data(args.dataset)
    labels = np.asarray(labels, dtype=np.int32)
    class_names = [name for name, _ in sorted(CLASSES.items(), key=lambda p: p[1])]
    num_classes = len(class_names)
    expected_labels = np.arange(num_classes)
    if len(recordings) != len(labels) or not np.array_equal(np.unique(labels), expected_labels):
        raise ValueError("Data must contain every consecutive class label.")
    train_idx, val_idx = fixed_source_split(metadata)
    val_idx = val_idx[metadata["preprocessing_modes"][val_idx] == VALIDATION_MODE]
    for split_name, indices in (("Train", train_idx), ("Validation", val_idx)):
        split_labels = labels[indices]
        if not np.array_equal(np.unique(split_labels), expected_labels):
            raise ValueError(f"{split_name} split must contain every class, including idle.")
        recording_count = len(np.unique(metadata["recording_ids"][indices]))
        print(f"{split_name} split: {recording_count} recordings, {len(indices)} windows")
    print(f"\nSampling rate: {SAMPLE_RATE_HZ:.2f} Hz")
    print(f"Window duration: {WINDOW_SIZE / SAMPLE_RATE_HZ:.3f} s")
    print(f"Training: all filter modes; validation: {VALIDATION_MODE}; classes: {class_names}")
    print("CNN inputs: standardized axes plus squared magnitude features (sum of squares)")
    print(f"Architecture: {args.architecture}")

    X_train, y_train = make_dataset(recordings, labels, train_idx)
    X_val, y_val = make_dataset(recordings, labels, val_idx)
    print("\nTensor shapes (recordings, time steps, channels):")
    for name, X, y in (("Train", X_train, y_train), ("Validation", X_val, y_val)):
        print(name, X.shape, "class counts:", np.bincount(y, minlength=num_classes))

    # Fit normalization using TRAINING data only, independently per channel.
    mean = X_train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = X_train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    original_ids = np.unique(metadata["recording_ids"][metadata["categories"] == "O"])
    validation_ids = np.unique(metadata["recording_ids"][val_idx])
    np.savez(results / "preprocessing.npz", mean=mean, std=std,
             class_names=class_names, channels=np.arange(6),
             magnitude_features="squared_sum_of_standardized_axes",
             sample_rate_hz=SAMPLE_RATE_HZ, window_size=WINDOW_SIZE,
             training_mode="mixed", validation_mode=VALIDATION_MODE,
             seed=SEED, validation_fraction=len(validation_ids)/len(original_ids),
             train_recording_ids=np.unique(metadata["recording_ids"][train_idx]),
             val_recording_ids=validation_ids)

    train_data = make_training_data(X_train, y_train, metadata, train_idx)
    train_loader = training_loader(train_data, SEED)
    from PCFiles.dataset.physical_augment import PhysicalAugment
    augment = PhysicalAugment(metadata["normalization"], mean, std, device, **AUGMENT)
    print(f"Physical augmentation: {AUGMENT}; dropout: {DROPOUT}; AdamW weight decay: {WEIGHT_DECAY}")
    val_loader = make_loader(X_val, y_val)
    model_class = IMUCNN if args.architecture == "direct" else StridedIMUCNN
    model = model_class().to(device)
    print(model)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    criterion = nn.CrossEntropyLoss()  # Includes log-softmax; no softmax in forward().
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR
    ))
    history = {key: [] for key in ("loss", "accuracy", "val_loss", "val_accuracy")}
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    lr_history = []
    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        lr_history.append(lr)
        loss, acc = run_epoch(model, train_loader, criterion, device, optimizer, augment)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        for key, value in zip(history, (loss, acc, val_loss, val_acc)):
            history[key].append(value)
        print(f"Epoch {epoch:02d}/{args.epochs}: loss={loss:.4f}, accuracy={acc:.2%}, "
              f"val_loss={val_loss:.4f}, val_accuracy={val_acc:.2%}, lr={lr:.2e}")
        scheduler.step(val_loss)
        if optimizer.param_groups[0]["lr"] < lr:
            print(f"Learning rate reduced to {optimizer.param_groups[0]['lr']:.2e}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= EARLY_STOP_PATIENCE:
                print(f"Early stopping: validation loss has not improved for {EARLY_STOP_PATIENCE} epochs.")
                break
    source_draws = report_source_draws(train_loader)
    if best_state is None:
        raise RuntimeError("No valid checkpoint; check data and training loss.")
    print(f"Restoring epoch {best_epoch} (validation loss {best_loss:.4f})")
    model.load_state_dict(best_state)
    val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
    model.eval()
    with torch.no_grad():
        val_logits = torch.cat([model(inputs.to(device)).cpu() for inputs, _ in val_loader])
    val_predictions = val_logits.argmax(dim=1).numpy()
    print(f"\nValidation accuracy: {val_accuracy*100:.2f}% (loss: {val_loss:.4f})")

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (y_val, val_predictions), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(confusion, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Recordings")
    ax.set_xticks(np.arange(num_classes))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticks(np.arange(num_classes))
    ax.set_yticklabels(class_names)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title=f"Validation confusion matrix ({VALIDATION_MODE})")
    threshold = confusion.max() / 2
    for row in range(num_classes):
        for column in range(num_classes):
            color = "white" if confusion[row, column] > threshold else "black"
            ax.text(column, row, str(confusion[row, column]),
                    ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(results / "validation_confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("accuracy", "loss")):
        ax.plot(history[metric], label="Training")
        ax.plot(history["val_" + metric], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=metric.capitalize())
        ax.legend()
    fig.tight_layout()
    fig.savefig(results / "training_curves.png", dpi=150)
    plt.close(fig)

    torch.save({"model_state_dict": best_state, "num_channels": X_train.shape[-1],
                "model_input_channels": 8,
                "magnitude_features": "squared_sum_of_standardized_axes",
                "architecture": args.architecture,
                "hidden_channels": STRIDED_CHANNELS if args.architecture == "strided" else 16,
                "num_classes": num_classes, "window_size": WINDOW_SIZE,
                "class_names": class_names,
                "pool_bins": POOL_BINS if args.architecture == "direct" else 4,
                "dropout": DROPOUT,
                "sample_rate_hz": SAMPLE_RATE_HZ, "training_mode": "mixed",
                "validation_mode": VALIDATION_MODE, "best_epoch": best_epoch}, results / "imu_cnn.pt")
    np.savez(results / "training_history.npz", **history, learning_rate=lr_history,
             best_epoch=best_epoch, dropout=DROPOUT, weight_decay=WEIGHT_DECAY,
             augmentation=str(AUGMENT), architecture=args.architecture,
             hidden_channels=STRIDED_CHANNELS if args.architecture == "strided" else 16,
             batch_size=BATCH_SIZE, seed=SEED,
             pool_bins=POOL_BINS if args.architecture == "direct" else 4)
    import json
    (results / "source_sampling.json").write_text(json.dumps({"mixture":metadata["mixture"],"draws":source_draws},indent=2)+"\n")
    print(f"Saved model, normalization and training history to {results}")


if __name__ == "__main__":
    main()
