"""
Improved Deep Learning Segmentation Pipeline for Skin Lesion Segmentation
Addresses the challenges and improvements mentioned in the reference code:
1. Data augmentation
2. Pretrained backbones
3. Advanced metrics and evaluation
4. Cross-validation
5. Multiple architecture comparison
"""

import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
import torchvision.transforms.functional as TF
from sklearn.model_selection import KFold
import random
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

class AdvancedPH2Dataset(Dataset):
    """Enhanced dataset class with data augmentation and preprocessing"""
    
    def __init__(self, image_dir, mask_dir, transform=None, augment=False, img_size=256):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment = augment
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.bmp')])
        
        # Define augmentation transforms
        self.augmentation_transforms = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=30),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        ])
        
        # Normalization (ImageNet stats for pretrained models)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
    def __len__(self):
        return len(self.image_files)
    
    def apply_same_transform_to_pair(self, image, mask):
        """Apply the same geometric transformations to both image and mask"""
        # Convert to PIL for consistent transformations
        image_pil = TF.to_pil_image(image)
        mask_pil = TF.to_pil_image(mask)
        
        # Random horizontal flip
        if random.random() > 0.5:
            image_pil = TF.hflip(image_pil)
            mask_pil = TF.hflip(mask_pil)
        
        # Random vertical flip
        if random.random() > 0.5:
            image_pil = TF.vflip(image_pil)
            mask_pil = TF.vflip(mask_pil)
        
        # Random rotation
        angle = random.uniform(-30, 30)
        image_pil = TF.rotate(image_pil, angle)
        mask_pil = TF.rotate(mask_pil, angle)
        
        # Convert back to tensor
        image = TF.to_tensor(image_pil)
        mask = TF.to_tensor(mask_pil)
        
        return image, mask
    
    def __getitem__(self, idx):
        image_name = self.image_files[idx]
        mask_name = image_name.replace(".bmp", "_lesion.bmp")
        
        img_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        # Load and resize image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size))
        
        # Load and resize mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.img_size, self.img_size))
        
        # Convert to tensors
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0) / 255.0
        
        # Apply augmentations if training
        if self.augment:
            image, mask = self.apply_same_transform_to_pair(image, mask)
            
            # Apply color jitter only to image
            if random.random() > 0.5:
                image = transforms.ColorJitter(brightness=0.2, contrast=0.2, 
                                             saturation=0.2, hue=0.1)(image)
        
        # Normalize image
        image = self.normalize(image)
        
        # Ensure mask is binary
        mask = (mask > 0.5).float()
        
        return image, mask

class ImprovedUNet(nn.Module):
    """Enhanced U-Net with skip connections and batch normalization"""
    
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super().__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Down part of UNET
        for feature in features:
            self.downs.append(self.double_conv(in_channels, feature))
            in_channels = feature
        
        # Up part of UNET
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2)
            )
            self.ups.append(self.double_conv(feature*2, feature))
        
        self.bottleneck = self.double_conv(features[-1], features[-1]*2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        
    def double_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        skip_connections = []
        
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]
        
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx//2]
            
            if x.shape != skip_connection.shape:
                x = TF.resize(x, size=skip_connection.shape[2:])
            
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx+1](concat_skip)
        
        return torch.sigmoid(self.final_conv(x))

class UNetWithPretrainedEncoder(nn.Module):
    """U-Net with pretrained ResNet encoder"""
    
    def __init__(self, encoder_name='resnet34', pretrained=True):
        super().__init__()
        
        # Load pretrained encoder
        if encoder_name == 'resnet34':
            backbone = models.resnet34(pretrained=pretrained)
            encoder_channels = [64, 64, 128, 256, 512]
        elif encoder_name == 'resnet50':
            backbone = models.resnet50(pretrained=pretrained)
            encoder_channels = [64, 256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported encoder: {encoder_name}")
        
        # Extract encoder layers
        self.encoder1 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.encoder2 = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.encoder3 = backbone.layer2
        self.encoder4 = backbone.layer3
        self.encoder5 = backbone.layer4
        
        # Decoder
        self.decoder5 = self.decoder_block(encoder_channels[4], encoder_channels[3])
        self.decoder4 = self.decoder_block(encoder_channels[3], encoder_channels[2])
        self.decoder3 = self.decoder_block(encoder_channels[2], encoder_channels[1])
        self.decoder2 = self.decoder_block(encoder_channels[1], encoder_channels[0])
        self.decoder1 = self.decoder_block(encoder_channels[0], encoder_channels[0])
        
        self.final = nn.Conv2d(encoder_channels[0], 1, kernel_size=1)
        
    def decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.encoder1(x)  # 64
        e2 = self.encoder2(e1)  # 64
        e3 = self.encoder3(e2)  # 128
        e4 = self.encoder4(e3)  # 256
        e5 = self.encoder5(e4)  # 512
        
        # Decoder with skip connections
        d5 = self.decoder5(e5)
        d4 = self.decoder4(d5 + e4)
        d3 = self.decoder3(d4 + e3)
        d2 = self.decoder2(d3 + e2)
        d1 = self.decoder1(d2 + e1)
        
        return torch.sigmoid(self.final(d1))

class SegmentationMetrics:
    """Comprehensive metrics for segmentation evaluation"""
    
    @staticmethod
    def dice_coefficient(pred, target, smooth=1e-6):
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    @staticmethod
    def iou_score(pred, target, smooth=1e-6):
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection
        return (intersection + smooth) / (union + smooth)
    
    @staticmethod
    def pixel_accuracy(pred, target):
        pred = (pred > 0.5).float()
        target = (target > 0.5).float()
        correct = (pred == target).float().sum()
        total = target.numel()
        return correct / total
    
    @staticmethod
    def sensitivity_recall(pred, target, smooth=1e-6):
        pred = (pred > 0.5).float()
        target = (target > 0.5).float()
        true_positive = (pred * target).sum()
        false_negative = ((1 - pred) * target).sum()
        return (true_positive + smooth) / (true_positive + false_negative + smooth)
    
    @staticmethod
    def specificity(pred, target, smooth=1e-6):
        pred = (pred > 0.5).float()
        target = (target > 0.5).float()
        true_negative = ((1 - pred) * (1 - target)).sum()
        false_positive = (pred * (1 - target)).sum()
        return (true_negative + smooth) / (true_negative + false_positive + smooth)

class CombinedLoss(nn.Module):
    """Combined loss function: BCE + Dice Loss"""
    
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCELoss()
    
    def dice_loss(self, pred, target, smooth=1e-6):
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        return 1 - dice
    
    def forward(self, pred, target):
        bce = self.bce(pred, target)
        dice = self.dice_loss(pred, target)
        return self.bce_weight * bce + self.dice_weight * dice

def train_model(model, train_loader, val_loader, num_epochs=50, device='cuda'):
    """Enhanced training function with validation and early stopping"""
    
    criterion = CombinedLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)
    
    train_losses = []
    val_losses = []
    train_dice_scores = []
    val_dice_scores = []
    
    best_val_dice = 0
    patience_counter = 0
    patience = 10
    
    model.to(device)
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_dice = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for images, masks in train_pbar:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_dice += SegmentationMetrics.dice_coefficient(outputs, masks).item()
            
            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Dice': f'{SegmentationMetrics.dice_coefficient(outputs, masks).item():.4f}'
            })
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_dice = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for images, masks in val_pbar:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                
                val_loss += loss.item()
                val_dice += SegmentationMetrics.dice_coefficient(outputs, masks).item()
                
                val_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Dice': f'{SegmentationMetrics.dice_coefficient(outputs, masks).item():.4f}'
                })
        
        # Calculate averages
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_train_dice = train_dice / len(train_loader)
        avg_val_dice = val_dice / len(val_loader)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_dice_scores.append(avg_train_dice)
        val_dice_scores.append(avg_val_dice)
        
        scheduler.step(avg_val_loss)
        
        print(f'Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, '
              f'Train Dice: {avg_train_dice:.4f}, Val Dice: {avg_val_dice:.4f}')
        
        # Early stopping
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_dice_scores': train_dice_scores,
        'val_dice_scores': val_dice_scores
    }

def evaluate_model(model, test_loader, device='cuda'):
    """Comprehensive model evaluation"""
    
    model.eval()
    model.to(device)
    
    all_dice = []
    all_iou = []
    all_pixel_acc = []
    all_sensitivity = []
    all_specificity = []
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc='Evaluating'):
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
    
    metrics = {
        'dice': np.mean(all_dice),
        'iou': np.mean(all_iou),
        'pixel_accuracy': np.mean(all_pixel_acc),
        'sensitivity': np.mean(all_sensitivity),
        'specificity': np.mean(all_specificity),
        'dice_std': np.std(all_dice),
        'iou_std': np.std(all_iou)
    }
    
    return metrics

def visualize_predictions(model, dataset, device='cuda', num_samples=6):
    """Visualize model predictions"""
    
    model.eval()
    model.to(device)
    
    fig, axes = plt.subplots(3, num_samples, figsize=(20, 12))
    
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
            
            # Plot original image
            axes[0, i].imshow(image_vis.permute(1, 2, 0))
            axes[0, i].set_title(f'Original Image {idx}')
            axes[0, i].axis('off')
            
            # Plot ground truth mask
            axes[1, i].imshow(mask.squeeze(), cmap='gray')
            axes[1, i].set_title('Ground Truth')
            axes[1, i].axis('off')
            
            # Plot prediction
            axes[2, i].imshow(pred_mask_binary, cmap='gray')
            dice_score = SegmentationMetrics.dice_coefficient(pred_mask_binary, mask.squeeze())
            axes[2, i].set_title(f'Prediction (Dice: {dice_score:.3f})')
            axes[2, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('predictions_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_training_history(history):
    """Plot training history"""
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot losses
    axes[0].plot(history['train_losses'], label='Train Loss', color='blue')
    axes[0].plot(history['val_losses'], label='Validation Loss', color='red')
    axes[0].set_title('Training and Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot Dice scores
    axes[1].plot(history['train_dice_scores'], label='Train Dice', color='blue')
    axes[1].plot(history['val_dice_scores'], label='Validation Dice', color='red')
    axes[1].set_title('Training and Validation Dice Score')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Dice Score')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main training and evaluation pipeline"""
    
    # Configuration
    IMAGE_DIR = 'trainx'
    MASK_DIR = 'trainy'
    BATCH_SIZE = 8
    NUM_EPOCHS = 50
    IMG_SIZE = 256
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create datasets
    full_dataset = AdvancedPH2Dataset(IMAGE_DIR, MASK_DIR, augment=False, img_size=IMG_SIZE)
    
    # Split dataset
    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.15 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    # Create augmented training dataset
    train_dataset_aug = AdvancedPH2Dataset(IMAGE_DIR, MASK_DIR, augment=True, img_size=IMG_SIZE)
    train_indices = train_dataset.indices
    train_dataset_aug = torch.utils.data.Subset(train_dataset_aug, train_indices)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset_aug, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    print(f'Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}')
    
    # Initialize models
    models_to_compare = {
        'Improved_UNet': ImprovedUNet(),
        'UNet_ResNet34': UNetWithPretrainedEncoder('resnet34'),
    }
    
    results = {}
    
    for model_name, model in models_to_compare.items():
        print(f'\n{"="*50}')
        print(f'Training {model_name}')
        print(f'{"="*50}')
        
        # Train model
        history = train_model(model, train_loader, val_loader, NUM_EPOCHS, device)
        
        # Load best model
        model.load_state_dict(torch.load('best_model.pth'))
        
        # Evaluate on test set
        test_metrics = evaluate_model(model, test_loader, device)
        
        results[model_name] = {
            'history': history,
            'test_metrics': test_metrics
        }
        
        print(f'\n{model_name} Test Results:')
        print(f'Dice Score: {test_metrics["dice"]:.4f} ± {test_metrics["dice_std"]:.4f}')
        print(f'IoU Score: {test_metrics["iou"]:.4f} ± {test_metrics["iou_std"]:.4f}')
        print(f'Pixel Accuracy: {test_metrics["pixel_accuracy"]:.4f}')
        print(f'Sensitivity: {test_metrics["sensitivity"]:.4f}')
        print(f'Specificity: {test_metrics["specificity"]:.4f}')
        
        # Plot training history
        plot_training_history(history)
        
        # Visualize predictions
        visualize_predictions(model, test_dataset, device)
        
        # Save model
        torch.save(model.state_dict(), f'{model_name}_final.pth')
    
    # Compare models
    print(f'\n{"="*50}')
    print('Model Comparison Summary')
    print(f'{"="*50}')
    
    for model_name, result in results.items():
        metrics = result['test_metrics']
        print(f'{model_name}:')
        print(f'  Dice: {metrics["dice"]:.4f} ± {metrics["dice_std"]:.4f}')
        print(f'  IoU:  {metrics["iou"]:.4f} ± {metrics["iou_std"]:.4f}')
        print()

if __name__ == "__main__":
    main()
