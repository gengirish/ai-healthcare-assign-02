"""
Comprehensive Segmentation Model Comparison with Cross-Validation
Integrates all architectures and provides robust evaluation
"""

import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import KFold
from tqdm import tqdm
import json
import time
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from improved_segmentation import (
    AdvancedPH2Dataset, ImprovedUNet, UNetWithPretrainedEncoder,
    SegmentationMetrics, CombinedLoss, train_model, evaluate_model
)
from additional_architectures import get_model

class CrossValidationTrainer:
    """Cross-validation trainer for robust model evaluation"""
    
    def __init__(self, dataset, k_folds=5, batch_size=8, num_epochs=30, device='cuda'):
        self.dataset = dataset
        self.k_folds = k_folds
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.device = device
        self.kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        
    def train_fold(self, model, train_indices, val_indices):
        """Train model on a single fold"""
        
        # Create data loaders for this fold
        train_subset = Subset(self.dataset, train_indices)
        val_subset = Subset(self.dataset, val_indices)
        
        train_loader = DataLoader(train_subset, batch_size=self.batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_subset, batch_size=self.batch_size, shuffle=False, num_workers=2)
        
        # Train the model
        history = train_model(model, train_loader, val_loader, self.num_epochs, self.device)
        
        # Load best model and evaluate
        model.load_state_dict(torch.load('best_model.pth'))
        val_metrics = evaluate_model(model, val_loader, self.device)
        
        return history, val_metrics
    
    def cross_validate_model(self, model_class, model_name, **model_kwargs):
        """Perform k-fold cross-validation for a model"""
        
        print(f"\nPerforming {self.k_folds}-fold cross-validation for {model_name}")
        print("=" * 60)
        
        fold_results = []
        fold_histories = []
        
        for fold, (train_indices, val_indices) in enumerate(self.kfold.split(self.dataset)):
            print(f"\nFold {fold + 1}/{self.k_folds}")
            print("-" * 30)
            
            # Initialize fresh model for this fold
            if callable(model_class):
                model = model_class(**model_kwargs)
            else:
                model = model_class
            
            # Train and evaluate
            start_time = time.time()
            history, metrics = self.train_fold(model, train_indices, val_indices)
            fold_time = time.time() - start_time
            
            # Store results
            metrics['fold'] = fold + 1
            metrics['training_time'] = fold_time
            fold_results.append(metrics)
            fold_histories.append(history)
            
            print(f"Fold {fold + 1} Results:")
            print(f"  Dice: {metrics['dice']:.4f}")
            print(f"  IoU: {metrics['iou']:.4f}")
            print(f"  Training time: {fold_time:.1f}s")
        
        # Calculate cross-validation statistics
        cv_stats = self.calculate_cv_statistics(fold_results)
        
        return {
            'model_name': model_name,
            'fold_results': fold_results,
            'fold_histories': fold_histories,
            'cv_statistics': cv_stats
        }
    
    def calculate_cv_statistics(self, fold_results):
        """Calculate cross-validation statistics"""
        
        metrics = ['dice', 'iou', 'pixel_accuracy', 'sensitivity', 'specificity']
        stats = {}
        
        for metric in metrics:
            values = [result[metric] for result in fold_results]
            stats[metric] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'values': values
            }
        
        # Training time statistics
        times = [result['training_time'] for result in fold_results]
        stats['training_time'] = {
            'mean': np.mean(times),
            'std': np.std(times),
            'total': np.sum(times)
        }
        
        return stats

class ModelComparator:
    """Compare multiple segmentation models"""
    
    def __init__(self, image_dir, mask_dir, img_size=256):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        
        # Create dataset (without augmentation for fair comparison)
        self.dataset = AdvancedPH2Dataset(image_dir, mask_dir, augment=False, img_size=img_size)
        
        # Define models to compare
        self.models_config = {
            'Improved_UNet': {
                'class': ImprovedUNet,
                'kwargs': {}
            },
            'UNet_ResNet34': {
                'class': UNetWithPretrainedEncoder,
                'kwargs': {'encoder_name': 'resnet34'}
            },
            'FCN_ResNet34': {
                'class': lambda **kwargs: get_model('fcn_resnet34', **kwargs),
                'kwargs': {}
            },
            'DeepLabV3Plus_ResNet34': {
                'class': lambda **kwargs: get_model('deeplabv3plus_resnet34', **kwargs),
                'kwargs': {}
            },
            'Attention_UNet': {
                'class': lambda **kwargs: get_model('attention_unet', **kwargs),
                'kwargs': {}
            },
            'Nested_UNet': {
                'class': lambda **kwargs: get_model('nested_unet', **kwargs),
                'kwargs': {}
            }
        }
    
    def run_comparison(self, k_folds=5, num_epochs=30, device='cuda'):
        """Run comprehensive model comparison"""
        
        print(f"Starting comprehensive model comparison")
        print(f"Dataset size: {len(self.dataset)} samples")
        print(f"Cross-validation: {k_folds} folds")
        print(f"Training epochs per fold: {num_epochs}")
        print(f"Device: {device}")
        print("=" * 80)
        
        # Initialize cross-validation trainer
        cv_trainer = CrossValidationTrainer(
            self.dataset, k_folds=k_folds, num_epochs=num_epochs, device=device
        )
        
        # Store all results
        all_results = {}
        
        # Compare each model
        for model_name, config in self.models_config.items():
            try:
                results = cv_trainer.cross_validate_model(
                    config['class'], model_name, **config['kwargs']
                )
                all_results[model_name] = results
                
                # Save intermediate results
                self.save_results(all_results, f'intermediate_results_{model_name}.json')
                
            except Exception as e:
                print(f"Error training {model_name}: {str(e)}")
                continue
        
        # Generate comprehensive report
        self.generate_report(all_results)
        
        return all_results
    
    def save_results(self, results, filename):
        """Save results to JSON file"""
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for model_name, model_results in results.items():
            serializable_results[model_name] = {
                'model_name': model_results['model_name'],
                'cv_statistics': {}
            }
            
            for metric, stats in model_results['cv_statistics'].items():
                if isinstance(stats, dict):
                    serializable_results[model_name]['cv_statistics'][metric] = {
                        k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in stats.items()
                    }
                else:
                    serializable_results[model_name]['cv_statistics'][metric] = stats
        
        with open(filename, 'w') as f:
            json.dump(serializable_results, f, indent=2)
    
    def generate_report(self, results):
        """Generate comprehensive comparison report"""
        
        print("\n" + "=" * 80)
        print("COMPREHENSIVE MODEL COMPARISON REPORT")
        print("=" * 80)
        
        # Create summary table
        summary_data = []
        for model_name, model_results in results.items():
            stats = model_results['cv_statistics']
            summary_data.append({
                'Model': model_name,
                'Dice (mean±std)': f"{stats['dice']['mean']:.4f}±{stats['dice']['std']:.4f}",
                'IoU (mean±std)': f"{stats['iou']['mean']:.4f}±{stats['iou']['std']:.4f}",
                'Pixel Acc': f"{stats['pixel_accuracy']['mean']:.4f}",
                'Sensitivity': f"{stats['sensitivity']['mean']:.4f}",
                'Specificity': f"{stats['specificity']['mean']:.4f}",
                'Avg Training Time (s)': f"{stats['training_time']['mean']:.1f}"
            })
        
        # Display summary table
        df_summary = pd.DataFrame(summary_data)
        print("\nSUMMARY TABLE:")
        print(df_summary.to_string(index=False))
        
        # Find best models
        best_dice_model = max(results.keys(), key=lambda x: results[x]['cv_statistics']['dice']['mean'])
        best_iou_model = max(results.keys(), key=lambda x: results[x]['cv_statistics']['iou']['mean'])
        fastest_model = min(results.keys(), key=lambda x: results[x]['cv_statistics']['training_time']['mean'])
        
        print(f"\nBEST PERFORMING MODELS:")
        print(f"Best Dice Score: {best_dice_model} ({results[best_dice_model]['cv_statistics']['dice']['mean']:.4f})")
        print(f"Best IoU Score: {best_iou_model} ({results[best_iou_model]['cv_statistics']['iou']['mean']:.4f})")
        print(f"Fastest Training: {fastest_model} ({results[fastest_model]['cv_statistics']['training_time']['mean']:.1f}s)")
        
        # Generate visualizations
        self.create_visualizations(results)
        
        # Save detailed results
        self.save_results(results, 'final_comparison_results.json')
        df_summary.to_csv('model_comparison_summary.csv', index=False)
        
        print(f"\nResults saved to:")
        print(f"  - final_comparison_results.json")
        print(f"  - model_comparison_summary.csv")
        print(f"  - Various visualization plots")
    
    def create_visualizations(self, results):
        """Create comprehensive visualizations"""
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Box plots for main metrics
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison (Cross-Validation Results)', fontsize=16)
        
        metrics = ['dice', 'iou', 'sensitivity', 'specificity']
        metric_names = ['Dice Score', 'IoU Score', 'Sensitivity', 'Specificity']
        
        for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
            ax = axes[idx // 2, idx % 2]
            
            data = []
            labels = []
            for model_name, model_results in results.items():
                values = model_results['cv_statistics'][metric]['values']
                data.extend(values)
                labels.extend([model_name] * len(values))
            
            df_plot = pd.DataFrame({'Model': labels, 'Score': data})
            sns.boxplot(data=df_plot, x='Model', y='Score', ax=ax)
            ax.set_title(name)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_performance_boxplots.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Training time comparison
        plt.figure(figsize=(12, 6))
        model_names = list(results.keys())
        training_times = [results[name]['cv_statistics']['training_time']['mean'] for name in model_names]
        time_stds = [results[name]['cv_statistics']['training_time']['std'] for name in model_names]
        
        bars = plt.bar(model_names, training_times, yerr=time_stds, capsize=5, alpha=0.7)
        plt.title('Average Training Time per Fold (with std dev)')
        plt.ylabel('Time (seconds)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, time_val in zip(bars, training_times):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    f'{time_val:.1f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('training_time_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Dice vs IoU scatter plot
        plt.figure(figsize=(10, 8))
        for model_name, model_results in results.items():
            dice_values = model_results['cv_statistics']['dice']['values']
            iou_values = model_results['cv_statistics']['iou']['values']
            plt.scatter(dice_values, iou_values, label=model_name, alpha=0.7, s=100)
        
        plt.xlabel('Dice Score')
        plt.ylabel('IoU Score')
        plt.title('Dice vs IoU Score Distribution (All Folds)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('dice_vs_iou_scatter.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 4. Radar chart for comprehensive comparison
        self.create_radar_chart(results)
    
    def create_radar_chart(self, results):
        """Create radar chart for multi-metric comparison"""
        
        from math import pi
        
        # Metrics for radar chart
        metrics = ['dice', 'iou', 'pixel_accuracy', 'sensitivity', 'specificity']
        metric_labels = ['Dice', 'IoU', 'Pixel Acc', 'Sensitivity', 'Specificity']
        
        # Number of variables
        N = len(metrics)
        
        # Compute angle for each axis
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        # Create the plot
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
        
        # Plot each model
        colors = plt.cm.Set3(np.linspace(0, 1, len(results)))
        
        for idx, (model_name, model_results) in enumerate(results.items()):
            values = []
            for metric in metrics:
                values.append(model_results['cv_statistics'][metric]['mean'])
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[idx])
            ax.fill(angles, values, alpha=0.25, color=colors[idx])
        
        # Add labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0, 1)
        ax.set_title('Multi-Metric Model Comparison\n(Higher is Better)', size=16, y=1.1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig('radar_chart_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Main function to run comprehensive comparison"""
    
    # Configuration
    IMAGE_DIR = 'trainx'
    MASK_DIR = 'trainy'
    IMG_SIZE = 256
    K_FOLDS = 5
    NUM_EPOCHS = 25  # Reduced for faster comparison
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Check if dataset exists
    if not os.path.exists(IMAGE_DIR) or not os.path.exists(MASK_DIR):
        print(f"Error: Dataset directories not found!")
        print(f"Expected: {IMAGE_DIR} and {MASK_DIR}")
        return
    
    # Initialize comparator
    comparator = ModelComparator(IMAGE_DIR, MASK_DIR, IMG_SIZE)
    
    # Run comprehensive comparison
    results = comparator.run_comparison(
        k_folds=K_FOLDS,
        num_epochs=NUM_EPOCHS,
        device=device
    )
    
    print("\nComparison completed successfully!")
    print("Check the generated files and plots for detailed results.")

if __name__ == "__main__":
    main()
