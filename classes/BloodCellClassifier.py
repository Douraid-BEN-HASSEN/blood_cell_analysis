"""
CNN Model for Blood Cell Classification.
Architecture optimized for 128x128 microscopic images.
Adapted for 4-class classification (EOSINOPHIL, LYMPHOCYTE, MONOCYTE, NEUTROPHIL).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet50_Weights, EfficientNet_B0_Weights, EfficientNet_B3_Weights, DenseNet121_Weights


class BloodCellClassifier(nn.Module):
    """
    CNN to classify microscopic images of blood cells into 4 types.
    
    Uses transfer learning with architectures pre-trained on ImageNet,
    adapted for 128x128 images and 4 classes.
    """
    
    def __init__(self, num_classes=4, pretrained=True, architecture='efficientnet_b0', dropout=0.5):
        """
        Args:
            num_classes (int): Number of blood cell types (default: 4)
            pretrained (bool): Use ImageNet pre-trained weights
            architecture (str): Base architecture ('resnet34', 'resnet50', 
                               'efficientnet_b0', 'efficientnet_b3', 'densenet121')
            dropout (float): Dropout rate for regularization (0.3-0.7)
        """
        super(BloodCellClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.architecture = architecture
        self.dropout = dropout
        
        # Select architecture with pre-trained weights
        if architecture == 'resnet34':
            if pretrained:
                self.backbone = models.resnet34(weights='IMAGENET1K_V1')
            else:
                self.backbone = models.resnet34(weights=None)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()  # Remove final layer
            
        elif architecture == 'resnet50':
            if pretrained:
                self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            else:
                self.backbone = models.resnet50(weights=None)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            
        elif architecture == 'efficientnet_b0':
            if pretrained:
                self.backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.efficientnet_b0(weights=None)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            
        elif architecture == 'efficientnet_b3':
            if pretrained:
                self.backbone = models.efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.efficientnet_b3(weights=None)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            
        elif architecture == 'densenet121':
            if pretrained:
                self.backbone = models.densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.densenet121(weights=None)
            num_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Architecture {architecture} not supported. "
                           f"Choose from: resnet34, resnet50, "
                           f"efficientnet_b0, efficientnet_b3, densenet121")
        
        # Optimized classifier for 128x128 images and 4 classes
        # Simpler than bacterial classifier due to fewer classes
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        """
        Forward pass of the model.
        
        Args:
            x (torch.Tensor): Batch of images [B, C, H, W]
            
        Returns:
            torch.Tensor: Classification logits [B, num_classes]
        """
        # Feature extraction with pre-trained backbone
        features = self.backbone(x)
        
        # Classification to 4 cell types
        out = self.classifier(features)
        
        return out
    
    def predict_proba(self, x):
        """
        Returns class probabilities (with softmax).
        
        Args:
            x (torch.Tensor): Batch of images [B, C, H, W]
            
        Returns:
            torch.Tensor: Probabilities [B, num_classes]
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict_top_k(self, x, k=2):
        """
        Returns the k most probable classes.
        
        Args:
            x (torch.Tensor): Batch of images [B, C, H, W]
            k (int): Number of classes to return
            
        Returns:
            tuple: (top_k_probs, top_k_indices) - tensors [B, k]
        """
        probas = self.predict_proba(x)
        top_k_probs, top_k_indices = torch.topk(probas, k, dim=1)
        return top_k_probs, top_k_indices
    
    def get_features(self, x):
        """
        Extracts intermediate features (for visualization/analysis).
        
        Args:
            x (torch.Tensor): Batch of images [B, C, H, W]
            
        Returns:
            torch.Tensor: Extracted features [B, num_features]
        """
        with torch.no_grad():
            features = self.backbone(x)
        return features
    
    def freeze_backbone(self):
        """Freezes the backbone (for 2-stage fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("✅ Backbone frozen")
    
    def unfreeze_backbone(self):
        """Unfreezes the backbone (for full fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("✅ Backbone unfrozen")
    
    def unfreeze_last_n_layers(self, n=10):
        """
        Unfreezes the last n layers of the backbone (progressive fine-tuning).
        
        Args:
            n (int): Number of layers to unfreeze
        """
        # Freeze everything first
        self.freeze_backbone()
        
        # Then unfreeze the last n layers
        layers = list(self.backbone.parameters())
        for param in layers[-n:]:
            param.requires_grad = True
        
        print(f"✅ Last {n} layers of backbone unfrozen")
    
    def count_parameters(self):
        """
        Counts the total number of model parameters.
        
        Returns:
            int: Total number of parameters
        """
        return sum(p.numel() for p in self.parameters())
    
    def count_trainable_parameters(self):
        """
        Counts the number of trainable parameters.
        
        Returns:
            int: Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LightweightBloodCellClassifier(nn.Module):
    """
    Lightweight CNN for fast classification of 128x128 blood cell images.
    Optimized architecture for small images and 4 classes.
    """
    
    def __init__(self, num_classes=4, input_channels=3):
        """
        Args:
            num_classes (int): Number of blood cell types (default: 4)
            input_channels (int): Input channels (3 for RGB, 1 for grayscale)
        """
        super(LightweightBloodCellClassifier, self).__init__()
        
        self.num_classes = num_classes
        
        # Optimized for 128x128 images - fewer layers than bacterial CNN
        self.features = nn.Sequential(
            # Block 1: 128x128 -> 64x64
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            
            # Block 2: 64x64 -> 32x32
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            
            # Block 3: 32x32 -> 16x16
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            
            # Block 4: 16x16 -> 8x8
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.3),
        )
        
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class ModelManager:
    """
    Manager for training, saving, and loading blood cell CNN models.
    Adapted from bacterial CNN manager.
    """
    
    @staticmethod
    def train_model(
        model: nn.Module,
        train_loader,
        val_loader,
        test_loader,
        n_epochs: int = 50,
        device: str = 'cuda',
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 15,
        save_dir: str = "./models/blood_cell_classifier",
        model_name: str = "blood_cell_classifier",
        unfreeze_epoch: int = 10
    ) -> dict:
        """
        Train the CNN model for blood cell classification.
        
        Args:
            model: BloodCellClassifier model
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            test_loader: Test DataLoader
            n_epochs: Maximum number of epochs
            device: 'cpu' or 'cuda'
            learning_rate: Initial learning rate
            weight_decay: Weight decay for regularization
            patience: Patience for early stopping
            save_dir: Save directory
            model_name: Model name
            unfreeze_epoch: Epoch from which to unfreeze backbone (0 = never, -1 = always unfrozen)
            
        Returns:
            Training history
        """
        from tqdm import tqdm
        import os
        from pathlib import Path
        
        print("\n" + "="*80)
        print("🚀 STARTING BLOOD CELL CNN TRAINING")
        print("="*80)
        
        # Convert device to string if it's a torch.device object
        if isinstance(device, torch.device):
            device_str = str(device)
        else:
            device_str = device
        
        model = model.to(device)
        
        # Verify model is on GPU
        print(f"✅ Model transferred to: {device_str}")
        if device_str == 'cuda' or (hasattr(device, 'type') and device.type == 'cuda'):
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Memory allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
        
        # Loss with Label Smoothing
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Scheduler
        scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=n_epochs,
            eta_min=learning_rate * 0.01
        )
        scheduler_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=8
        )
        
        # History
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'test_loss': [],
            'test_acc': [],
            'learning_rates': []
        }
        
        best_val_acc = 0.0
        best_epoch = 0
        patience_counter = 0
        
        for epoch in range(n_epochs):
            print(f"\n{'='*80}")
            print(f"Epoch {epoch + 1}/{n_epochs}")
            print(f"{'='*80}")
            
            # Unfreeze backbone if scheduled
            if unfreeze_epoch > 0 and epoch == unfreeze_epoch:
                print(f"\n🔥 Unfreezing backbone at epoch {epoch + 1}")
                model.unfreeze_backbone()
                # Reduce learning rate when unfreezing
                for param_group in optimizer.param_groups:
                    param_group['lr'] = learning_rate * 0.1
                print(f"   Reduced learning rate to: {optimizer.param_groups[0]['lr']:.6f}")
            
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            train_bar = tqdm(train_loader, desc="Training", leave=False)
            for images, labels in train_bar:
                images = images.to(device)
                labels = labels.to(device)
                
                # Forward pass
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                # Statistics
                train_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                # Update progress bar
                train_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100 * train_correct / train_total:.2f}%'
                })
            
            train_loss /= train_total
            train_acc = 100 * train_correct / train_total
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                val_bar = tqdm(val_loader, desc="Validation", leave=False)
                for images, labels in val_bar:
                    images = images.to(device)
                    labels = labels.to(device)
                    
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item() * images.size(0)
                    _, predicted = torch.max(outputs, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
                    
                    val_bar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'acc': f'{100 * val_correct / val_total:.2f}%'
                    })
            
            val_loss /= val_total
            val_acc = 100 * val_correct / val_total
            
            # Test phase
            test_loss = 0.0
            test_correct = 0
            test_total = 0
            
            with torch.no_grad():
                test_bar = tqdm(test_loader, desc="Test", leave=False)
                for images, labels in test_bar:
                    images = images.to(device)
                    labels = labels.to(device)
                    
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    test_loss += loss.item() * images.size(0)
                    _, predicted = torch.max(outputs, 1)
                    test_total += labels.size(0)
                    test_correct += (predicted == labels).sum().item()
            
            test_loss /= test_total
            test_acc = 100 * test_correct / test_total
            
            # Record history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['test_loss'].append(test_loss)
            history['test_acc'].append(test_acc)
            history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            
            # Print epoch summary
            print(f"\n📊 Epoch {epoch + 1} Summary:")
            print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"   Val Loss  : {val_loss:.4f} | Val Acc  : {val_acc:.2f}%")
            print(f"   Test Loss : {test_loss:.4f} | Test Acc : {test_acc:.2f}%")
            print(f"   LR        : {optimizer.param_groups[0]['lr']:.6f}")
            
            # Check for improvement
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                patience_counter = 0
                
                # Metadata
                model_metadata = {
                    'model_type': model.__class__.__name__,
                    'architecture': model.architecture,
                    'num_classes': model.num_classes,
                    'dropout': model.dropout,
                    'total_parameters': model.count_parameters()
                }

                # Save best model
                save_path = Path(save_dir)
                save_path.mkdir(parents=True, exist_ok=True)
                model_path = save_path / f'{model_name}_best.pth'
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'test_acc': test_acc,
                    'metadata': model_metadata
                }, model_path)
                
                print(f"   ✅ New best model saved! Val Acc: {val_acc:.2f}%")
            else:
                patience_counter += 1
                print(f"   ⏳ No improvement. Patience: {patience_counter}/{patience}")
            
            # Early stopping
            if patience_counter >= patience:
                print(f"\n⚠️  Early stopping triggered at epoch {epoch + 1}")
                break
            
            # Update schedulers
            scheduler_cosine.step()
            scheduler_plateau.step(val_acc)
        
        print("\n" + "="*80)
        print("🎉 TRAINING COMPLETE")
        print("="*80)
        print(f"Best Val Acc: {best_val_acc:.2f}% (epoch {best_epoch + 1})")
        print("="*80)
        
        return history
    
    @staticmethod
    def save_model(
        model: nn.Module,
        save_dir: str,
        model_name: str,
        metadata: dict = None
    ) -> dict:
        """
        Save model with metadata.
        
        Args:
            model: BloodCellClassifier model
            save_dir: Save directory
            model_name: Model name
            metadata: Additional metadata
            
        Returns:
            Paths to saved files
        """
        from pathlib import Path
        import json
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Metadata
        model_metadata = {
            'model_type': 'BloodCellClassifier',
            'architecture': model.architecture,
            'num_classes': model.num_classes,
            'dropout': model.dropout,
            'total_parameters': model.count_parameters()
        }
        
        if metadata:
            model_metadata.update(metadata)
        
        # Save model
        model_path = save_path / f'{model_name}.pth'
        torch.save({
            'model_state_dict': model.state_dict(),
            'metadata': model_metadata
        }, model_path)
        
        # Save JSON metadata
        metadata_path = save_path / f'{model_name}_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(model_metadata, f, indent=2)
        
        print(f"\n💾 Model saved:")
        print(f"   Model    : {model_path}")
        print(f"   Metadata : {metadata_path}")
        
        return {
            'model': str(model_path),
            'metadata': str(metadata_path)
        }
    
    @staticmethod
    def load_model(
        model_path: str,
        device: str = 'cpu'
    ) -> nn.Module:
        """
        Load a saved model.
        
        Args:
            model_path: Path to .pth file
            device: Device ('cpu' or 'cuda')
            
        Returns:
            Loaded model
        """
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        metadata = checkpoint['metadata']
        
        print(f"\n📂 Loading model: {model_path}")
        print(f"   Architecture : {metadata['architecture']}")
        print(f"   Classes      : {metadata['num_classes']}")
        print(f"   Parameters   : {metadata['total_parameters']:,}")
        
        # Create model
        model = BloodCellClassifier(
            num_classes=metadata['num_classes'],
            pretrained=False,
            architecture=metadata['architecture'],
            dropout=metadata['dropout']
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        return model
    
    @staticmethod
    def plot_history(history: dict, save_path: str):
        """
        Plot training history.
        
        Args:
            history: Training history dict
            save_path: Path to save plot
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Loss plot
        axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss Evolution')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[0, 1].plot(history['train_acc'], label='Train Acc', linewidth=2)
        axes[0, 1].plot(history['val_acc'], label='Val Acc', linewidth=2)
        axes[0, 1].plot(history['test_acc'], label='Test Acc', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].set_title('Accuracy Evolution')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Learning rate plot
        axes[1, 0].plot(history['learning_rates'], linewidth=2, color='orange')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Val vs Train accuracy gap
        gap = [val - train for train, val in zip(history['train_acc'], history['val_acc'])]
        axes[1, 1].plot(gap, linewidth=2, color='red')
        axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.3)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Gap (%)')
        axes[1, 1].set_title('Validation - Training Accuracy Gap')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n📊 Training plots saved: {save_path}")
        plt.close()
