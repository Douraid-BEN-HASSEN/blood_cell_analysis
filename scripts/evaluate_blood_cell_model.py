"""
🎯 COMPLETE MODEL EVALUATION ON TEST SET FOR BLOOD CELL CLASSIFICATION
=======================================================================

This script evaluates a trained blood cell classification model on the test set and generates:
- Global accuracy
- Detailed classification report (precision, recall, F1)
- Confusion matrix
- Per-class accuracy analysis
- Error analysis
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from classes.BloodCellClassifier import ModelManager
from classes.ImagePreprocessor import ImagePreprocessor
from classes.BloodCellDataset import BloodCellDataset


def evaluate_model(model, test_loader, device, class_names):
    """
    Evaluates the model on the test set.
    
    Returns:
        dict: Evaluation metrics
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("\n🔍 Evaluation in progress...")
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Test", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Convert to numpy
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    
    # Top-2 accuracy (useful for 4 classes)
    top2_preds = np.argsort(all_probs, axis=1)[:, -2:]
    top2_correct = [label in preds for label, preds in zip(all_labels, top2_preds)]
    top2_acc = np.mean(top2_correct)
    
    return {
        'accuracy': accuracy,
        'top2_accuracy': top2_acc,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'class_names': class_names
    }


def print_classification_report(results):
    """Displays detailed classification report."""
    print("\n" + "="*100)
    print("📊 DETAILED CLASSIFICATION REPORT")
    print("="*100)
    
    report = classification_report(
        results['labels'],
        results['predictions'],
        target_names=results['class_names'],
        digits=4
    )
    print(report)
    
    # Save as dict for JSON
    report_dict = classification_report(
        results['labels'],
        results['predictions'],
        target_names=results['class_names'],
        output_dict=True
    )
    
    return report_dict


def plot_confusion_matrix(results, save_path):
    """Generates and saves the confusion matrix."""
    cm = confusion_matrix(results['labels'], results['predictions'])
    
    # Figure for 4 classes
    plt.figure(figsize=(10, 8))
    
    # Normalize matrix (as percentage)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create heatmap
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=results['class_names'],
                yticklabels=results['class_names'],
                cbar_kws={'label': 'Prediction Rate'})
    
    plt.title('Normalized Confusion Matrix - Test Set', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('True Class', fontsize=12)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Confusion matrix saved: {save_path}")
    plt.close()
    
    # Raw matrix (with numbers)
    plt.figure(figsize=(10, 8))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=results['class_names'],
                yticklabels=results['class_names'],
                cbar_kws={'label': 'Number of images'})
    
    plt.title('Confusion Matrix (Absolute Values) - Test Set', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('True Class', fontsize=12)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    raw_path = save_path.replace('.png', '_raw.png')
    plt.savefig(raw_path, dpi=150, bbox_inches='tight')
    print(f"📊 Raw confusion matrix saved: {raw_path}")
    plt.close()
    
    return cm


def analyze_errors(results, cm):
    """Analyzes classification errors."""
    print("\n" + "="*100)
    print("🔍 ERROR ANALYSIS")
    print("="*100)
    
    # Classes with most errors
    errors_per_class = []
    for i in range(len(results['class_names'])):
        total = cm[i].sum()
        correct = cm[i, i]
        errors = total - correct
        error_rate = errors / total if total > 0 else 0
        errors_per_class.append({
            'class': results['class_names'][i],
            'errors': errors,
            'total': total,
            'error_rate': error_rate,
            'accuracy': correct / total if total > 0 else 0
        })
    
    # Sort by error rate
    errors_per_class.sort(key=lambda x: x['error_rate'], reverse=True)
    
    print("\n🔴 Classes ranked by error rate:")
    print(f"{'Class':<20s} {'Errors':<10s} {'Total':<10s} {'Error rate':<15s} {'Accuracy':<10s}")
    print("-"*100)
    for i, err in enumerate(errors_per_class, 1):
        print(f"{i:2d}. {err['class']:<17s} {err['errors']:>5d}      {err['total']:>5d}      "
              f"{err['error_rate']:>6.1%}          {err['accuracy']:>6.2%}")
    
    # Most confused class pairs
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    
    print("\n🔀 Most confused class pairs:")
    print(f"{'True Class':<20s} {'→ Predicted As':<20s} {'Occurrences':<15s}")
    print("-"*100)
    
    confusion_pairs = []
    for i in range(len(results['class_names'])):
        for j in range(len(results['class_names'])):
            if i != j and cm_no_diag[i, j] > 0:
                confusion_pairs.append((i, j, cm_no_diag[i, j]))
    
    confusion_pairs.sort(key=lambda x: x[2], reverse=True)
    
    if len(confusion_pairs) > 0:
        for i, (true_idx, pred_idx, count) in enumerate(confusion_pairs[:6], 1):
            true_class = results['class_names'][true_idx]
            pred_class = results['class_names'][pred_idx]
            print(f"{i:2d}. {true_class:<17s} → {pred_class:<17s} {count:>5d} times")
    else:
        print("   No confusions found! Perfect classification!")
    
    return errors_per_class, confusion_pairs


def plot_per_class_accuracy(errors_per_class, save_path):
    """Plot accuracy per class."""
    classes = [e['class'] for e in errors_per_class]
    accuracies = [e['accuracy'] for e in errors_per_class]
    
    # Colors: red for <85%, yellow 85-95%, green >95%
    colors = ['red' if acc < 0.85 else 'orange' if acc < 0.95 else 'green' 
              for acc in accuracies]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(classes, accuracies, color=colors, alpha=0.7)
    plt.ylabel('Accuracy', fontsize=12)
    plt.xlabel('Cell Type', fontsize=12)
    plt.title('Accuracy per Blood Cell Type (Test Set)', fontsize=14, fontweight='bold')
    plt.ylim([0, 1.0])
    plt.axhline(y=0.95, color='green', linestyle='--', alpha=0.3, label='95%')
    plt.axhline(y=0.85, color='orange', linestyle='--', alpha=0.3, label='85%')
    plt.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1%}',
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Per-class accuracies saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Complete model evaluation on test set for blood cell classification")
    
    parser.add_argument('--model', type=str, default='models/blood_cell_classifier/blood_cell_classifier_best.pth',
                        help="Path to model (.pth)")
    parser.add_argument('--data_dir', type=str, default='datasets/blood_cell_classification_split',
                        help="Dataset directory")
    parser.add_argument('--batch_size', type=int, default=32,
                        help="Batch size")
    parser.add_argument('--output_dir', type=str, default=None,
                        help="Output directory (default: same as model)")
    
    args = parser.parse_args()
    
    print("\n" + "="*100)
    print("🎯 COMPLETE MODEL EVALUATION - BLOOD CELL CLASSIFICATION TEST SET")
    print("="*100)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n💻 Device: {device}")
    
    # Load metadata
    model_dir = os.path.dirname(args.model)
    model_name = os.path.splitext(os.path.basename(args.model))[0]
    
    # Handle "_best" suffix
    if model_name.endswith('_best'):
        model_name = model_name[:-5]
    
    metadata_path = os.path.join(model_dir, f'{model_name}_metadata.json')
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print(f"\n📄 Model: {model_name}")
    print(f"   Architecture: {metadata['architecture']}")
    print(f"   Best Val Acc: {metadata['best_val_acc']:.2f}%")
    
    # Load model
    model = ModelManager.load_model(args.model, device)
    
    # Create preprocessor
    image_size = metadata.get('image_size', 128)
    test_preprocessor = ImagePreprocessor(image_size=image_size, normalize=True, augment=False)
    
    # Load test set
    print(f"\n📁 Loading test set...")
    test_dataset = BloodCellDataset(args.data_dir, test_preprocessor, 'test')
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    class_names = test_dataset.dataset.classes
    
    # Evaluate
    results = evaluate_model(model, test_loader, device, class_names)
    
    # Display main metrics
    print("\n" + "="*100)
    print("📊 GLOBAL RESULTS")
    print("="*100)
    print(f"\n{'Metric':<30s} {'Value':<15s}")
    print("-"*100)
    print(f"{'Test Accuracy':<30s} {results['accuracy']*100:>6.2f}%")
    print(f"{'Top-2 Accuracy':<30s} {results['top2_accuracy']*100:>6.2f}%")
    print(f"{'Number of images tested':<30s} {len(results['labels']):>6d}")
    print(f"{'Number of classes':<30s} {len(class_names):>6d}")
    
    # Classification report
    report_dict = print_classification_report(results)
    
    # Determine output directory
    if args.output_dir is None:
        output_dir = model_dir
    else:
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    # Confusion matrix
    cm_path = os.path.join(output_dir, f'{model_name}_confusion_matrix.png')
    cm = plot_confusion_matrix(results, cm_path)
    
    # Analyze errors
    errors_per_class, confusion_pairs = analyze_errors(results, cm)
    
    # Per-class accuracy plot
    acc_path = os.path.join(output_dir, f'{model_name}_per_class_accuracy.png')
    plot_per_class_accuracy(errors_per_class, acc_path)
    
    # Save results to JSON
    # Convert errors_per_class for JSON (handle numpy types)
    errors_per_class_json = [
        {
            'class': e['class'],
            'errors': int(e['errors']),
            'total': int(e['total']),
            'error_rate': float(e['error_rate']),
            'accuracy': float(e['accuracy'])
        }
        for e in errors_per_class
    ]
    
    results_json = {
        'model_name': model_name,
        'test_accuracy': float(results['accuracy']),
        'top2_accuracy': float(results['top2_accuracy']),
        'num_samples': int(len(results['labels'])),
        'num_classes': len(class_names),
        'class_names': class_names,
        'classification_report': report_dict,
        'errors_per_class': errors_per_class_json,
        'top_confusion_pairs': [
            {
                'true_class': class_names[pair[0]],
                'predicted_class': class_names[pair[1]],
                'count': int(pair[2])
            }
            for pair in confusion_pairs[:6]
        ] if len(confusion_pairs) > 0 else []
    }
    
    json_path = os.path.join(output_dir, f'{model_name}_test_results.json')
    
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"\n💾 Complete results saved: {json_path}")
    
    print("\n" + "="*100)
    print("✅ EVALUATION COMPLETED")
    print("="*100)
    
    # Val vs Test comparison
    val_acc = metadata['best_val_acc']
    test_acc = results['accuracy'] * 100
    gap = abs(val_acc - test_acc)
    
    print(f"\n📈 Val vs Test comparison:")
    print(f"   Val Acc  : {val_acc:.2f}%")
    print(f"   Test Acc : {test_acc:.2f}%")
    print(f"   Gap      : {gap:.2f}%")
    
    if gap < 2:
        print(f"   ✅ Excellent! Gap < 2% → Very robust model")
    elif gap < 5:
        print(f"   ✅ Good! Gap < 5% → Robust model")
    elif gap < 10:
        print(f"   ⚠️  Moderate gap (5-10%) → Acceptable model but could be improved")
    else:
        print(f"   ❌ High gap (>10%) → Overfitting on val set")
    
    # Performance assessment
    print(f"\n🎯 Performance assessment:")
    if results['accuracy'] >= 0.95:
        print(f"   🌟 EXCELLENT performance (≥95%)")
    elif results['accuracy'] >= 0.90:
        print(f"   ✅ GOOD performance (≥90%)")
    elif results['accuracy'] >= 0.85:
        print(f"   ⚠️  ACCEPTABLE performance (≥85%)")
    else:
        print(f"   ❌ NEEDS IMPROVEMENT (<85%)")
    
    print("\n" + "="*100)


if __name__ == "__main__":
    main()
