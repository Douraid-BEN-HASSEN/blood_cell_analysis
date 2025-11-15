"""
🎯 CNN TRAINING SCRIPT FOR BLOOD CELL CLASSIFICATION
====================================================

This script trains a CNN model to classify 4 blood cell types
from 128x128 microscopic images.

USAGE COMMAND:
--------------
python scripts/train_blood_cell_classifier.py \
    --data_dir ./datasets/blood_cell_classification_dataset \
    --model_name blood_cell_classifier \
    --architecture efficientnet_b0 \
    --batch_size 32 \
    --epochs 50 \
    --lr 0.001

SUPPORTED ARCHITECTURES:
------------------------
- resnet34, resnet50 : ImageNet transfer learning
- efficientnet_b0, efficientnet_b3 : Efficient for small images
- densenet121 : Dense connections

RECOMMENDATIONS FOR 128x128 IMAGES:
-----------------------------------
✅ efficientnet_b0 (BEST for small images)
✅ Batch size 32-64 (depending on GPU)
✅ Learning rate 1e-3 with transfer learning
✅ Dropout 0.5 (good regularization)
✅ 50+ epochs with early stopping
"""

import os
import sys
import argparse
import json
from datetime import datetime
import torch
import numpy as np

from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from classes.BloodCellClassifier import BloodCellClassifier, ModelManager
from classes.ImagePreprocessor import ImagePreprocessor
from classes.BloodCellDataset import BloodCellDataset
from torch.utils.data import DataLoader

def split_dataset(source_dir: str, output_dir: str, train_ratio: float = 0.7, val_ratio: float = 0.15, seed: int = 42):
    """
    Split dataset into train/val/test sets.
    
    Args:
        source_dir: Source directory with class folders
        output_dir: Output directory for split dataset
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        seed: Random seed
    """
    import shutil
    from sklearn.model_selection import train_test_split
    
    print(f"\n📁 Splitting dataset...")
    print(f"   Source: {source_dir}")
    print(f"   Output: {output_dir}")
    print(f"   Splits: Train={train_ratio:.1%}, Val={val_ratio:.1%}, Test={1-train_ratio-val_ratio:.1%}")
    
    np.random.seed(seed)
    
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Get all class directories
    class_dirs = [d for d in source_path.iterdir() if d.is_dir()]
    
    if len(class_dirs) == 0:
        raise ValueError(f"No class directories found in {source_dir}")
    
    print(f"\n   Found {len(class_dirs)} classes:")
    for class_dir in class_dirs:
        print(f"      - {class_dir.name}")
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        for class_dir in class_dirs:
            (output_path / split / class_dir.name).mkdir(parents=True, exist_ok=True)
    
    # Split each class
    total_train = 0
    total_val = 0
    total_test = 0
    
    for class_dir in class_dirs:
        # Get all images
        image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg')) + list(class_dir.glob('*.png'))
        
        if len(image_files) == 0:
            print(f"   ⚠️  No images found in {class_dir.name}")
            continue
        
        # Split
        train_files, temp_files = train_test_split(
            image_files, 
            train_size=train_ratio, 
            random_state=seed
        )
        
        val_ratio_adjusted = val_ratio / (1 - train_ratio)
        val_files, test_files = train_test_split(
            temp_files, 
            train_size=val_ratio_adjusted, 
            random_state=seed
        )
        
        # Copy files
        for file in train_files:
            shutil.copy2(file, output_path / 'train' / class_dir.name / file.name)
        
        for file in val_files:
            shutil.copy2(file, output_path / 'val' / class_dir.name / file.name)
        
        for file in test_files:
            shutil.copy2(file, output_path / 'test' / class_dir.name / file.name)
        
        total_train += len(train_files)
        total_val += len(val_files)
        total_test += len(test_files)
        
        print(f"   {class_dir.name}: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
    
    print(f"\n✅ Dataset split complete!")
    print(f"   Total: {total_train} train, {total_val} val, {total_test} test")
    
    return str(output_path)

def main():
    parser = argparse.ArgumentParser(
        description="CNN training for blood cell classification (4 classes)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Usage examples:
---------------
# EfficientNet-B0 training (recommended for 128x128)
python scripts/train_blood_cell_classifier.py \
    --architecture efficientnet_b0 \
    --batch_size 64 \
    --lr 0.001 \
    --epochs 50 \
    --model_name efficientnet_b0_blood_cell

# ResNet50 training
python scripts/train_blood_cell_classifier.py \
    --architecture resnet50 \
    --batch_size 32 \
    --lr 0.001 \
    --epochs 50 \
    --model_name resnet50_blood_cell

# Auto-split dataset if not already split
python scripts/train_blood_cell_classifier.py \
    --data_dir ./datasets/blood_cell_classification_dataset \
    --split_dataset \
    --architecture efficientnet_b0
"""
    )
    
    # Data
    parser.add_argument('--data_dir', type=str, default='datasets/blood_cell_classification_dataset',
                        help="Dataset directory (must contain train/val/test OR will auto-split)")
    parser.add_argument('--split_dataset', action='store_true',
                        help="Auto-split dataset into train/val/test")
    parser.add_argument('--model_name', type=str, default='blood_cell_classifier',
                        help="Model name to save")
    
    # Architecture
    parser.add_argument('--architecture', type=str, default='efficientnet_b0',
                        choices=['resnet34', 'resnet50', 'efficientnet_b0', 'efficientnet_b3', 'densenet121'],
                        help="CNN architecture (default: efficientnet_b0)")
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help="Use pre-trained ImageNet weights (RECOMMENDED)")
    parser.add_argument('--freeze_backbone', type=lambda x: x.lower() == 'true', default=True,
                        help="Freeze backbone during initial training (default: True)")
    parser.add_argument('--unfreeze_epoch', type=int, default=10,
                        help="Epoch to unfreeze backbone for fine-tuning (0=never, -1=from start, default: 10)")
    parser.add_argument('--dropout', type=float, default=0.5,
                        help="Dropout rate (default: 0.5)")
    
    # Hyperparameters
    parser.add_argument('--epochs', type=int, default=150,
                        help="Number of epochs (default: 150)")
    parser.add_argument('--batch_size', type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument('--lr', type=float, default=0.001,
                        help="Learning rate (default: 0.001 for transfer learning)")
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help="Weight decay for regularization (default: 1e-4)")
    parser.add_argument('--image_size', type=int, default=128,
                        help="Image size (default: 128x128)")
    
    # Early stopping
    parser.add_argument('--patience', type=int, default=15,
                        help="Patience for early stopping (default: 15)")
    
    # Other
    parser.add_argument('--num_workers', type=int, default=0,
                        help="Number of workers for DataLoader (default: 0 for Windows)")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("🎯 CNN TRAINING - BLOOD CELL CLASSIFICATION")
    print("="*80)
    print(f"\n⚙️  CONFIGURATION:")
    for arg, value in vars(args).items():
        print(f"   {arg:20s} : {value}")
    print("="*80)
    
    # Seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n💻 Device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # Check if dataset needs splitting
    data_dir = args.data_dir
    train_dir = os.path.join(data_dir, 'train')
    
    if args.split_dataset or not os.path.exists(train_dir):
        print("\n📊 Dataset needs to be split...")
        
        # Check if source directory exists
        if not os.path.exists(data_dir):
            raise ValueError(f"Dataset directory not found: {data_dir}")
        
        # Split dataset
        split_output = os.path.join(os.path.dirname(data_dir), 'blood_cell_classification_split')
        data_dir = split_dataset(
            source_dir=data_dir,
            output_dir=split_output,
            train_ratio=0.7,
            val_ratio=0.2,
            seed=args.seed
        )
    
    # Create preprocessor
    print("\n📊 Creating preprocessors...")
    train_preprocessor = ImagePreprocessor(image_size=args.image_size, 
                                          normalize=True, augment=True)
    val_preprocessor = ImagePreprocessor(image_size=args.image_size,
                                        normalize=True, augment=False)
    
    # Load datasets
    print("\n📁 Loading datasets...")
    train_dataset = BloodCellDataset(data_dir, train_preprocessor, 'train')
    val_dataset = BloodCellDataset(data_dir, val_preprocessor, 'val')
    test_dataset = BloodCellDataset(data_dir, val_preprocessor, 'test')
    
    num_classes = len(train_dataset.dataset.classes)
    class_names = train_dataset.dataset.classes
    
    print(f"\n   Number of classes detected: {num_classes}")
    print(f"   Class names: {class_names}")
    
    if num_classes != 4:
        print(f"   ⚠️  Warning: {num_classes} classes detected (4 expected for blood cells)")
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                             shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=args.num_workers)
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)
    
    # Create model
    print(f"\n🧠 Creating model {args.architecture}...")
    model = BloodCellClassifier(
        architecture=args.architecture,
        num_classes=num_classes,
        pretrained=args.pretrained,
        dropout=args.dropout
    )
    
    # Freeze backbone if requested (recommended for initial phase)
    if args.freeze_backbone and args.unfreeze_epoch != -1:
        model.freeze_backbone()
        print("   ❄️  Backbone frozen - training classifier only")
        if args.unfreeze_epoch > 0:
            print(f"   📅 Unfreeze scheduled at epoch {args.unfreeze_epoch}")
    else:
        print("   🔥 Backbone unfrozen - complete fine-tuning from the start")
    
    print(f"   Total parameters: {model.count_parameters():,}")
    print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Create save directory
    model_dir = os.path.join('models', args.model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    # Train with ModelManager
    print(f"\n🚀 Starting training with ModelManager...")
    
    # Determine unfreeze_epoch
    unfreeze = args.unfreeze_epoch if args.freeze_backbone else -1
    
    history = ModelManager.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        n_epochs=args.epochs,
        device=device,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        save_dir=model_dir,
        model_name=args.model_name,
        unfreeze_epoch=unfreeze
    )
    
    # Save history to JSON
    history_path = os.path.join(model_dir, f'{args.model_name}_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\n📄 History saved: {history_path}")
    
    # Save metadata
    metadata = {
        'architecture': args.architecture,
        'pretrained': args.pretrained,
        'freeze_backbone': args.freeze_backbone,
        'unfreeze_epoch': args.unfreeze_epoch,
        'dropout': args.dropout,
        'image_size': args.image_size,
        'num_classes': num_classes,
        'class_names': class_names,
        'best_val_acc': max(history['val_acc']),
        'epochs_trained': len(history['train_loss']),
        'total_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'patience': args.patience,
        'seed': args.seed,
        'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'dataset': 'blood_cell_classification',
        'notes': 'Optimized for 128x128 blood cell images'
    }
    metadata_path = os.path.join(model_dir, f'{args.model_name}_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"📄 Metadata saved: {metadata_path}")
    
    # Create plots with ModelManager
    plot_path = os.path.join(model_dir, f'{args.model_name}_training.png')
    ModelManager.plot_history(history, plot_path)
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\n📊 Final Results:")
    print(f"   Best Val Acc  : {max(history['val_acc']):.2f}%")
    print(f"   Final Test Acc: {history['test_acc'][-1]:.2f}%")
    print(f"   Epochs trained: {len(history['train_loss'])}")
    print(f"\n💾 Saved files:")
    print(f"   Model     : {os.path.join(model_dir, args.model_name + '_best.pth')}")
    print(f"   Metadata  : {metadata_path}")
    print(f"   History   : {history_path}")
    print(f"   Plots     : {plot_path}")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
