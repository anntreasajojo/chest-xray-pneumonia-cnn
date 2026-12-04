"""CNN image-classification starter for the Kaggle chest X-ray dataset.
We get a prediction of 0 for NORMAL and 1 for PNEUMONIA; 224 by 224 grayscale image
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


NUM_CLASSES = 2
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 32
DEFAULT_VALIDATION_FRACTION = 0.20
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class XRayDataset(Dataset):
    """Dataset that loads selected image paths with a chosen transform."""

    def __init__(self, samples: Sequence[tuple[str, int]], transform: transforms.Compose | None = None,) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        image = Image.open(path).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def _make_transforms(use_augmentation: bool) -> tuple[transforms.Compose, transforms.Compose]:
    """Create training and validation/test transforms. Augmentation is applied only to training images. 
    Validation and test images are processed deterministically so comparisons remain fair."""

    normalization = transforms.Normalize(mean=[0.5], std=[0.5])

    if use_augmentation:
        train_transform = transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomAffine(degrees=7, translate=(0.05, 0.05)),
                transforms.ToTensor(),
                normalization,
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                normalization,
            ]
        )

    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            normalization,
        ]
    )
    return train_transform, evaluation_transform


def _stratified_split(samples: Sequence[tuple[str, int]], validation_fraction: float, seed: int,) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Split samples while preserving the NORMAL/PNEUMONIA proportions."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")

    rng = random.Random(seed)
    by_label: dict[int, list[tuple[str, int]]] = {}
    for sample in samples:
        by_label.setdefault(sample[1], []).append(sample)

    training: list[tuple[str, int]] = []
    validation: list[tuple[str, int]] = []

    for label, label_samples in by_label.items():
        rng.shuffle(label_samples)
        n_validation = max(1, round(len(label_samples) * validation_fraction))
        if n_validation >= len(label_samples):
            raise ValueError(f"not enough examples to split class {label}")
        validation.extend(label_samples[:n_validation])
        training.extend(label_samples[n_validation:])

    rng.shuffle(training)
    rng.shuffle(validation)
    return training, validation


def _find_split_folder(data_root: Path, split: str) -> Path:
    """Find a split folder and provide a useful error if the path is wrong."""
    split_folder = data_root / split
    if not split_folder.is_dir():
        raise FileNotFoundError(
            f"Could not find {split_folder}. Set data_root to the extracted "
            "chest_xray folder containing train/ and test/."
        )
    return split_folder


def _load_samples(split_folder: Path) -> list[tuple[str, int]]:
    """Read NORMAL and PNEUMONIA image paths from one split folder."""
    class_to_label = {"NORMAL": 0, "PNEUMONIA": 1}
    samples: list[tuple[str, int]] = []

    for class_name, label in class_to_label.items():
        class_folder = split_folder / class_name
        if not class_folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_folder}")
        for path in sorted(class_folder.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((str(path), label))

    if not samples:
        raise ValueError(f"No supported images found in {split_folder}")
    return samples


def make_xray_loaders(
    data_root: str | Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    seed: int = 0,
    use_augmentation: bool = False,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and untouched-test data loaders.

    The official ``val`` directory is intentionally not used because it only
    contains a very small number of images in this dataset. A stratified 20%
    validation split is created from ``train`` instead. The official ``test``
    directory is loaded only for final evaluation.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    data_root = Path(data_root)
    train_samples = _load_samples(_find_split_folder(data_root, "train"))
    test_samples = _load_samples(_find_split_folder(data_root, "test"))
    train_samples, validation_samples = _stratified_split(
        train_samples, validation_fraction, seed
    )

    train_transform, evaluation_transform = _make_transforms(use_augmentation)
    train_dataset = XRayDataset(train_samples, train_transform)
    validation_dataset = XRayDataset(validation_samples, evaluation_transform)
    test_dataset = XRayDataset(test_samples, evaluation_transform)

    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory and torch.cuda.is_available(),
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **loader_kwargs
    )
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return train_loader, validation_loader, test_loader


class ImageCNN(nn.Module):
    """Small CNN suitable for the baseline experiment."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.30,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        super().__init__()
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than one")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self.loss_function = nn.CrossEntropyLoss()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("images must have shape (batch, 1, height, width)")
        return self.classifier(self.features(images))

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.loss_function(logits, labels)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, int, int]:
        images, labels = batch
        logits = self(images)
        loss = self.loss(logits, labels)
        predictions = logits.argmax(dim=1)
        correct = int((predictions == labels).sum().item())
        return loss, correct, labels.numel()

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, int, int]:
        with torch.no_grad():
            return self.training_step(batch)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

    def configure_scheduler(
        self, optimizer: torch.optim.Optimizer
    ) -> LRScheduler | None:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )


# This alias makes the class name easy for the notebook later (hopefully)
CNNClassifier = ImageCNN


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _move_batch(
    batch: tuple[torch.Tensor, torch.Tensor], device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    images, labels = batch
    return images.to(device), labels.to(device)


def evaluate(
    model: ImageCNN,
    data_loader: DataLoader,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Evaluate loss and accuracy without changing the model's prior mode."""
    was_training = model.training
    model.eval()
    loss_total = 0.0
    correct_total = 0
    example_total = 0

    with torch.no_grad():
        for batch in data_loader:
            loss, correct, total = model.validation_step(_move_batch(batch, device))
            loss_total += loss.item() * total
            correct_total += correct
            example_total += total

    if was_training:
        model.train()
    if example_total == 0:
        raise ValueError("cannot evaluate an empty data loader")
    return {
        "loss": loss_total / example_total,
        "accuracy": correct_total / example_total,
    }


def train_model(
    model: ImageCNN,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    n_epochs: int,
    device: torch.device | str = "cpu",
) -> dict[str, list[float]]:
    """Train the model and records sample-weighted epoch metrics."""
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive")

    model.to(device)
    optimizer = model.configure_optimizers()
    scheduler = model.configure_scheduler(optimizer)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
        "epoch_seconds": [],
    }

    for epoch in range(n_epochs):
        started = time.perf_counter()
        model.train()
        loss_total = 0.0
        correct_total = 0
        example_total = 0

        for batch in train_loader:
            optimizer.zero_grad()
            loss, correct, total = model.training_step(_move_batch(batch, device))
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * total
            correct_total += correct
            example_total += total

        if example_total == 0:
            raise ValueError("cannot train on an empty data loader")

        validation_metrics = evaluate(model, validation_loader, device)
        history["train_loss"].append(loss_total / example_total)
        history["train_accuracy"].append(correct_total / example_total)
        history["validation_loss"].append(validation_metrics["loss"])
        history["validation_accuracy"].append(validation_metrics["accuracy"])
        history["epoch_seconds"].append(time.perf_counter() - started)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(validation_metrics["loss"])
            else:
                scheduler.step()

        print(
            f"Epoch {epoch + 1}/{n_epochs} | "
            f"train loss={history['train_loss'][-1]:.4f} | "
            f"val loss={history['validation_loss'][-1]:.4f} | "
            f"val accuracy={history['validation_accuracy'][-1]:.4f}"
        )

    return history


def collect_predictions(
    model: ImageCNN,
    data_loader: DataLoader,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return pneumonia probabilities and true labels for threshold analysis."""
    model.eval()
    probabilities: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    with torch.no_grad():
        for images, batch_labels in data_loader:
            logits = model(images.to(device))
            probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu())
            labels.append(batch_labels.cpu())
    return torch.cat(probabilities), torch.cat(labels)


def classification_metrics(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Calculate binary pneumonia metrics at a selected probability threshold."""
    predictions = probabilities >= threshold
    actual_positive = labels == 1
    actual_negative = labels == 0
    true_positive = int((predictions & actual_positive).sum())
    false_positive = int((predictions & actual_negative).sum())
    false_negative = int((~predictions & actual_positive).sum())
    true_negative = int((~predictions & actual_negative).sum())

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    accuracy = (true_positive + true_negative) / max(labels.numel(), 1)
    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
    }


def find_threshold_for_precision(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    minimum_precision: float = 0.90,
) -> dict[str, float | int] | None:
    """Find the threshold with the best recall while meeting target precision.
    This has to be run on the validation set. Then use the selected threshold once on
    the untouched test set for the final reported result.
    """
    if not 0 < minimum_precision <= 1:
        raise ValueError("minimum_precision must be in (0, 1]")

    best: dict[str, float | int] | None = None
    for threshold in torch.linspace(0.05, 0.95, 91).tolist():
        metrics = classification_metrics(probabilities, labels, threshold)
        if metrics["precision"] >= minimum_precision:
            if best is None or metrics["recall"] > best["recall"]:
                best = metrics
    return best


if __name__ == "__main__":
    DATA_ROOT = Path("data/chest_xray/chest_xray")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    set_seed(0)
    train_loader, validation_loader, test_loader = make_xray_loaders(
        DATA_ROOT,
        batch_size=32,
        validation_fraction=0.20,
        use_augmentation=False,
    )

    model = ImageCNN().to(DEVICE)
    print(f"Device: {DEVICE}")
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")
