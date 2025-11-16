"""
Deep Learning Models for Wildfire Risk Prediction
CNN models for satellite imagery analysis and LSTM for temporal patterns
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from typing import Tuple, Optional, Dict
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class WildfireCNN(nn.Module):
    """CNN model for wildfire risk prediction from satellite imagery"""

    def __init__(
        self,
        num_classes: int = 4,
        input_channels: int = 3,
        pretrained: bool = True
    ):
        """
        Initialize CNN model

        Args:
            num_classes: Number of output classes
            input_channels: Number of input channels (e.g., RGB=3, multispectral=more)
            pretrained: Whether to use pretrained weights
        """
        super(WildfireCNN, self).__init__()

        # Use ResNet50 as backbone
        self.backbone = models.resnet50(pretrained=pretrained)

        # Modify first conv layer if input channels != 3
        if input_channels != 3:
            self.backbone.conv1 = nn.Conv2d(
                input_channels, 64,
                kernel_size=7, stride=2, padding=3, bias=False
            )

        # Modify final layer for classification
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class MultimodalWildfireModel(nn.Module):
    """Multimodal model combining imagery and tabular features"""

    def __init__(
        self,
        num_classes: int = 4,
        image_channels: int = 3,
        tabular_features: int = 20,
        pretrained: bool = True
    ):
        """
        Initialize multimodal model

        Args:
            num_classes: Number of output classes
            image_channels: Number of image channels
            tabular_features: Number of tabular features
            pretrained: Whether to use pretrained weights
        """
        super(MultimodalWildfireModel, self).__init__()

        # Image branch (CNN)
        self.image_branch = models.resnet50(pretrained=pretrained)

        if image_channels != 3:
            self.image_branch.conv1 = nn.Conv2d(
                image_channels, 64,
                kernel_size=7, stride=2, padding=3, bias=False
            )

        # Remove final FC layer
        num_image_features = self.image_branch.fc.in_features
        self.image_branch.fc = nn.Identity()

        # Tabular branch (MLP)
        self.tabular_branch = nn.Sequential(
            nn.Linear(tabular_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(num_image_features + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, tabular):
        # Process image
        image_features = self.image_branch(image)

        # Process tabular data
        tabular_features = self.tabular_branch(tabular)

        # Concatenate features
        combined = torch.cat([image_features, tabular_features], dim=1)

        # Final classification
        output = self.fusion(combined)

        return output


class WildfireLSTM(nn.Module):
    """LSTM model for temporal wildfire risk prediction"""

    def __init__(
        self,
        input_size: int = 20,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.3
    ):
        """
        Initialize LSTM model

        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super(WildfireLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)

        # LSTM forward
        lstm_out, _ = self.lstm(x)
        # lstm_out shape: (batch, seq_len, hidden_size)

        # Attention mechanism
        attention_weights = F.softmax(self.attention(lstm_out), dim=1)
        # attention_weights shape: (batch, seq_len, 1)

        # Apply attention
        context = torch.sum(attention_weights * lstm_out, dim=1)
        # context shape: (batch, hidden_size)

        # Classification
        output = self.fc(context)

        return output


class WildfireDataset(Dataset):
    """PyTorch Dataset for wildfire data"""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        tabular: Optional[np.ndarray] = None,
        transform=None
    ):
        """
        Initialize dataset

        Args:
            images: Image data (N, C, H, W)
            labels: Labels (N,)
            tabular: Tabular features (N, F)
            transform: Image transformations
        """
        self.images = images
        self.labels = labels
        self.tabular = tabular
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        if self.tabular is not None:
            tabular = torch.FloatTensor(self.tabular[idx])
            return image, tabular, label
        else:
            return image, label


class WildfireModelTrainer:
    """Trainer for wildfire prediction models"""

    def __init__(
        self,
        model: nn.Module,
        device: str = 'cpu',
        learning_rate: float = 0.001
    ):
        """
        Initialize trainer

        Args:
            model: PyTorch model
            device: Device to train on ('cpu' or 'cuda')
            learning_rate: Learning rate
        """
        self.model = model
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()

        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch

        Args:
            train_loader: Training data loader

        Returns:
            Average loss and accuracy
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch in train_loader:
            if len(batch) == 3:
                images, tabular, labels = batch
                images = images.to(self.device)
                tabular = tabular.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images, tabular)
            else:
                inputs, labels = batch
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(inputs)

            loss = self.criterion(outputs, labels)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        Validate model

        Args:
            val_loader: Validation data loader

        Returns:
            Average loss and accuracy
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    images, tabular, labels = batch
                    images = images.to(self.device)
                    tabular = tabular.to(self.device)
                    labels = labels.to(self.device)

                    outputs = self.model(images, tabular)
                else:
                    inputs, labels = batch
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)

                    outputs = self.model(inputs)

                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        early_stopping_patience: int = 10
    ) -> Dict:
        """
        Train model

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs
            early_stopping_patience: Patience for early stopping

        Returns:
            Training history
        """
        best_val_loss = float('inf')
        patience_counter = 0

        print(f"Training on {self.device}")

        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)

            print(f"Epoch {epoch+1}/{epochs}")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.save_checkpoint('best_model.pt')
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies
        }

        return history

    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


def create_data_transforms(input_size: int = 224):
    """Create data augmentation transforms"""

    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(input_size),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


def main():
    """Example usage"""

    # Create synthetic data
    n_samples = 100
    images = np.random.rand(n_samples, 3, 224, 224).astype(np.float32)
    labels = np.random.randint(0, 4, n_samples)
    tabular = np.random.rand(n_samples, 20).astype(np.float32)

    # Create datasets
    train_dataset = WildfireDataset(images[:80], labels[:80], tabular[:80])
    val_dataset = WildfireDataset(images[80:], labels[80:], tabular[80:])

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)

    # Create model
    model = MultimodalWildfireModel(num_classes=4)

    # Train model
    trainer = WildfireModelTrainer(model, learning_rate=0.001)
    history = trainer.train(train_loader, val_loader, epochs=5)

    print("\nTraining completed!")


if __name__ == "__main__":
    main()
