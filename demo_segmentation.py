"""
Demo script for skin lesion segmentation
Quick test of the improved pipeline with sample visualizations
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
import cv2
from improved_segmentation import (
    AdvancedPH2Dataset, ImprovedUNet, SegmentationMetrics, 
    CombinedLoss, visualize_predictions
)
from additional_architectures import get_model

def quick_demo():
    """Quick demonstration of the segmentation pipeline"""
    
    print("=" * 60)
    print("SKIN LESION SEGMENTATION - QUICK DEMO")
    print("=" * 60)
    
    # Configuration
    IMAGE_DIR = 'trainx'
    MASK_DIR = 'trainy'
    IMG_SIZE = 256
    BATCH_SIZE = 4
    NUM_EPOCHS = 5  # Very short for demo
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Check if dataset exists
    if not os.path.exists(IMAGE_DIR) or not os.path.exists(MASK_DIR):
        print(f"Error: Dataset directories not found!")
        print(f"Expected: {IMAGE_DIR} and {MASK_DIR}")
        return
    
    # Create dataset
    print(f"\nLoading dataset from {IMAGE_DIR} and {MASK_DIR}...")
    dataset = AdvancedPH2Dataset(IMAGE_DIR, MASK_DIR, augment=False, img_size=IMG_SIZE)
    print(f"Dataset size: {len(dataset)} samples")
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    
    # Show sample images
    show_sample_data(dataset)
    
    # Test different models
    models_to_test = {
        'Improved U-Net': ImprovedUNet(),
        'Attention U-Net': get_model('attention_unet'),
    }
    
    for model_name, model in models_to_test.items():
        print(f"\n{'='*50}")
        print(f"Testing {model_name}")
        print(f"{'='*50}")
        
        # Quick training (just a few epochs for demo)
        model = quick_train(model, train_loader, NUM_EPOCHS, device)
        
        # Evaluate
        metrics = quick_evaluate(model, test_loader, device)
        
        print(f"\n{model_name} Results:")
        print(f"  Dice Score: {metrics['dice']:.4f}")
        print(f"  IoU Score: {metrics['iou']:.4f}")
        print(f"  Pixel Accuracy: {metrics['pixel_accuracy']:.4f}")
        print(f"  Sensitivity: {metrics['sensitivity']:.4f}")
        print(f"  Specificity: {metrics['specificity']:.4f}")
        
        # Show predictions
        show_predictions(model, test_dataset, device, model_name)

def show_sample_data(dataset, num_samples=6):
    """Show sample images and masks from the dataset"""
    
    print(f"\nShowing {num_samples} sample images and masks...")
    
    fig, axes = plt.subplots(2, num_samples, figsize=(18, 6))
    
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    for i, idx in enumerate(indices):
        image, mask = dataset[idx]
        
        # Denormalize image for visualization
        image_vis = image.clone()
        image_vis = image_vis * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) + \
                   torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        image_vis = torch.clamp(image_vis, 0, 1)
        
        # Show image
        axes[0, i].imshow(image_vis.permute(1, 2, 0))
        axes[0, i].set_title(f'Image {idx}')
        axes[0, i].axis('off')
        
        # Show mask
        axes[1, i].imshow(mask.squeeze(), cmap='gray')
        axes[1, i].set_title(f'Mask {idx}')
        axes[1, i].axis('off')
    
    plt.suptitle('Sample Images and Ground Truth Masks', fontsize=16)
    plt.tight_layout()
    plt.savefig('sample_data.png', dpi=300, bbox_inches='tight')
    plt.show()

def quick_train(model, train_loader, num_epochs, device):
    """Quick training for demo purposes"""
    
    model.to(device)
    criterion = CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        total_dice = 0
        
        for batch_idx, (images, masks) in enumerate(train_loader):
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_dice += SegmentationMetrics.dice_coefficient(outputs, masks).item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, '
                      f'Loss: {loss.item():.4f}, Dice: {SegmentationMetrics.dice_coefficient(outputs, masks).item():.4f}')
        
        avg_loss = total_loss / len(train_loader)
        avg_dice = total_dice / len(train_loader)
        print(f'Epoch {epoch+1} - Avg Loss: {avg_loss:.4f}, Avg Dice: {avg_dice:.4f}')
    
    return model

def quick_evaluate(model, test_loader, device):
    """Quick evaluation for demo purposes"""
    
    model.eval()
    model.to(device)
    
    all_dice = []
    all_iou = []
    all_pixel_acc = []
    all_sensitivity = []
    all_specificity = []
    
    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            
            # Calculate metrics for each sample in batch
            for i in range(outputs.shape[0]):
                pred = outputs[i]
                target = masks[i]
                
                all_dice.append(SegmentationMetrics.dice_coefficient(pred, target).item())
                all_iou.append(SegmentationMetrics.iou_score(pred, target).item())
                all_pixel_acc.append(SegmentationMetrics.pixel_accuracy(pred, target).item())
                all_sensitivity.append(SegmentationMetrics.sensitivity_recall(pred, target).item())
                all_specificity.append(SegmentationMetrics.specificity(pred, target).item())
    
    return {
        'dice': np.mean(all_dice),
        'iou': np.mean(all_iou),
        'pixel_accuracy': np.mean(all_pixel_acc),
        'sensitivity': np.mean(all_sensitivity),
        'specificity': np.mean(all_specificity)
    }

def show_predictions(model, dataset, device, model_name, num_samples=4):
    """Show model predictions"""
    
    model.eval()
    model.to(device)
    
    fig, axes = plt.subplots(3, num_samples, figsize=(16, 12))
    
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, mask = dataset[idx]
            
            # Denormalize image for visualization
            image_vis = image.clone()
            image_vis = image_vis * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) + \
                       torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            image_vis = torch.clamp(image_vis, 0, 1)
            
            # Get prediction
            input_tensor = image.unsqueeze(0).to(device)
            pred_mask = model(input_tensor).squeeze().cpu()
            pred_mask_binary = (pred_mask > 0.5).float()
            
            # Calculate metrics
            dice_score = SegmentationMetrics.dice_coefficient(pred_mask_binary, mask.squeeze())
            iou_score = SegmentationMetrics.iou_score(pred_mask_binary, mask.squeeze())
            
            # Plot original image
            axes[0, i].imshow(image_vis.permute(1, 2, 0))
            axes[0, i].set_title(f'Original Image')
            axes[0, i].axis('off')
            
            # Plot ground truth mask
            axes[1, i].imshow(mask.squeeze(), cmap='gray')
            axes[1, i].set_title('Ground Truth')
            axes[1, i].axis('off')
            
            # Plot prediction
            axes[2, i].imshow(pred_mask_binary, cmap='gray')
            axes[2, i].set_title(f'Prediction\nDice: {dice_score:.3f}, IoU: {iou_score:.3f}')
            axes[2, i].axis('off')
    
    plt.suptitle(f'{model_name} - Predictions vs Ground Truth', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{model_name.replace(" ", "_")}_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_dataset_statistics():
    """Analyze dataset statistics"""
    
    print("\nAnalyzing dataset statistics...")
    
    IMAGE_DIR = 'trainx'
    MASK_DIR = 'trainy'
    
    if not os.path.exists(IMAGE_DIR) or not os.path.exists(MASK_DIR):
        print("Dataset directories not found!")
        return
    
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith('.bmp')]
    
    lesion_areas = []
    image_sizes = []
    
    for img_file in image_files[:50]:  # Sample first 50 images
        mask_file = img_file.replace('.bmp', '_lesion.bmp')
        
        img_path = os.path.join(IMAGE_DIR, img_file)
        mask_path = os.path.join(MASK_DIR, mask_file)
        
        if os.path.exists(mask_path):
            # Load image and mask
            image = cv2.imread(img_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if image is not None and mask is not None:
                image_sizes.append(image.shape[:2])
                
                # Calculate lesion area percentage
                total_pixels = mask.shape[0] * mask.shape[1]
                lesion_pixels = np.sum(mask > 128)  # Assuming binary mask
                lesion_percentage = (lesion_pixels / total_pixels) * 100
                lesion_areas.append(lesion_percentage)
    
    if lesion_areas:
        print(f"Dataset Statistics (sample of {len(lesion_areas)} images):")
        print(f"  Average lesion area: {np.mean(lesion_areas):.2f}% ± {np.std(lesion_areas):.2f}%")
        print(f"  Min lesion area: {np.min(lesion_areas):.2f}%")
        print(f"  Max lesion area: {np.max(lesion_areas):.2f}%")
        print(f"  Median lesion area: {np.median(lesion_areas):.2f}%")
        
        # Plot histogram
        plt.figure(figsize=(10, 6))
        plt.hist(lesion_areas, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Lesion Area (%)')
        plt.ylabel('Frequency')
        plt.title('Distribution of Lesion Areas in Dataset')
        plt.grid(True, alpha=0.3)
        plt.savefig('lesion_area_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Show unique image sizes
        unique_sizes = list(set(image_sizes))
        print(f"  Unique image sizes found: {unique_sizes[:10]}")  # Show first 10

if __name__ == "__main__":
    # Run dataset analysis
    analyze_dataset_statistics()
    
    # Run quick demo
    quick_demo()
    
    print("\n" + "="*60)
    print("DEMO COMPLETED!")
    print("="*60)
    print("Generated files:")
    print("  - sample_data.png")
    print("  - lesion_area_distribution.png")
    print("  - Model prediction visualizations")
    print("\nFor comprehensive comparison, run: python comprehensive_comparison.py")
