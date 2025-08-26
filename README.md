# Advanced Deep Learning for Skin Lesion Segmentation

**Student Name**: Girish Hiremath  
**Institution**: IIIT Dharwad  
**Course**: AI in Healthcare  
**Assignment**: Case Study 2 - Deep learning for Segmentation tasks

---

This project implements an improved deep learning pipeline for skin lesion segmentation, addressing the challenges and improvements mentioned in the reference code. It provides a comprehensive comparison of multiple state-of-the-art segmentation architectures with robust evaluation methodologies.

## 🚀 Key Improvements Over Reference Code

### 1. **Enhanced Data Pipeline**

- **Advanced Data Augmentation**: Geometric transformations (rotation, flipping, scaling) and color jittering
- **Proper Normalization**: ImageNet statistics for pretrained models
- **Synchronized Augmentations**: Same geometric transforms applied to both image and mask

### 2. **Multiple Architecture Support**

- **Improved U-Net**: Enhanced with batch normalization and better skip connections
- **U-Net with Pretrained Encoders**: ResNet34/50 backbones for better feature extraction
- **FCN (Fully Convolutional Networks)**: Classic segmentation architecture
- **DeepLabV3+**: State-of-the-art with Atrous Spatial Pyramid Pooling (ASPP)
- **Attention U-Net**: U-Net with attention mechanisms for better feature focusing
- **U-Net++**: Nested U-Net architecture with dense skip connections

### 3. **Advanced Training Techniques**

- **Combined Loss Function**: BCE + Dice Loss for better segmentation performance
- **Early Stopping**: Prevents overfitting with patience-based stopping
- **Learning Rate Scheduling**: ReduceLROnPlateau for adaptive learning
- **Cross-Validation**: K-fold validation for robust model evaluation

### 4. **Comprehensive Metrics**

- **Dice Coefficient**: Primary segmentation metric
- **IoU (Intersection over Union)**: Jaccard index for overlap measurement
- **Pixel Accuracy**: Overall pixel-wise accuracy
- **Sensitivity/Recall**: True positive rate
- **Specificity**: True negative rate

### 5. **Advanced Visualizations**

- **Training History Plots**: Loss and metric curves
- **Prediction Visualizations**: Side-by-side comparisons
- **Box Plots**: Cross-validation performance distribution
- **Radar Charts**: Multi-metric model comparison
- **Statistical Analysis**: Dataset characteristics and model performance

## 📁 Project Structure

```
├── improved_segmentation.py      # Main segmentation pipeline with enhanced U-Net
├── additional_architectures.py   # FCN, DeepLab, Attention U-Net, U-Net++
├── comprehensive_comparison.py   # Cross-validation comparison framework
├── demo_segmentation.py         # Quick demo and dataset analysis
├── README.md                    # This file
├── trainx/                      # Training images (RGB .bmp files)
├── trainy/                      # Training masks (binary .bmp files)
└── Generated Files:
    ├── *.png                    # Visualization plots
    ├── *.pth                    # Trained model weights
    ├── *.json                   # Results and metrics
    └── *.csv                    # Summary tables
```

## 🛠️ Installation and Setup

### Prerequisites

```bash
pip install torch torchvision
pip install opencv-python
pip install matplotlib seaborn
pip install scikit-learn pandas
pip install tqdm numpy
```

### Dataset Structure

Ensure your dataset follows this structure:

```
trainx/          # RGB images
├── IMD002.bmp
├── IMD003.bmp
└── ...

trainy/          # Binary masks
├── IMD002_lesion.bmp
├── IMD003_lesion.bmp
└── ...
```

## 🚀 Usage

### 1. Quick Demo

Run a quick demonstration with basic training and visualization:

```bash
python demo_segmentation.py
```

This will:

- Analyze dataset statistics
- Show sample images and masks
- Train two models briefly (5 epochs)
- Display predictions and metrics

### 2. Single Model Training

Train a specific model with the improved pipeline:

```bash
python improved_segmentation.py
```

This will:

- Train Improved U-Net and U-Net with ResNet34 encoder
- Use data augmentation and advanced training techniques
- Generate training history plots and prediction visualizations
- Save trained models

### 3. Comprehensive Model Comparison

Run a full comparison of all architectures with cross-validation:

```bash
python comprehensive_comparison.py
```

This will:

- Perform 5-fold cross-validation on all models
- Generate comprehensive performance reports
- Create multiple visualization plots
- Save detailed results in JSON and CSV formats

**Note**: This is computationally intensive and may take several hours depending on your hardware.

## 🏗️ Architecture Details

### Improved U-Net

- Enhanced skip connections
- Batch normalization for stable training
- Dropout for regularization
- Sigmoid activation for binary segmentation

### U-Net with Pretrained Encoder

- ResNet34/50 backbone pretrained on ImageNet
- Transfer learning for better feature extraction
- Custom decoder with skip connections

### FCN (Fully Convolutional Network)

- Classic segmentation architecture
- Pretrained backbone with classification head replaced
- Bilinear upsampling to original resolution

### DeepLabV3+

- Atrous Spatial Pyramid Pooling (ASPP)
- Multi-scale feature extraction
- Low-level feature integration
- State-of-the-art performance

### Attention U-Net

- Attention gates for feature focusing
- Suppresses irrelevant regions
- Highlights salient features automatically

### U-Net++ (Nested U-Net)

- Dense skip connections
- Multiple decoder paths
- Optional deep supervision
- Improved gradient flow

## 📊 Evaluation Metrics

### Primary Metrics

- **Dice Coefficient**: `2 * |A ∩ B| / (|A| + |B|)`
- **IoU Score**: `|A ∩ B| / |A ∪ B|`

### Secondary Metrics

- **Pixel Accuracy**: Overall pixel-wise correctness
- **Sensitivity**: True Positive Rate (TPR)
- **Specificity**: True Negative Rate (TNR)

### Statistical Analysis

- Mean ± Standard deviation across folds
- Min/Max performance ranges
- Training time comparisons

## 🎯 Key Features

### Data Augmentation

```python
# Geometric transformations
- Random horizontal/vertical flips
- Random rotations (-30° to +30°)
- Random scaling (0.9x to 1.1x)
- Random translations

# Color augmentations
- Brightness adjustment
- Contrast modification
- Saturation changes
- Hue shifts
```

### Loss Function

```python
Combined Loss = α * BCE_Loss + β * Dice_Loss
```

Where α and β are weighting factors (default: 0.5 each)

### Training Strategy

- AdamW optimizer with weight decay
- Learning rate scheduling
- Early stopping with patience
- Model checkpointing

## 📈 Expected Results

Based on the improvements implemented, you can expect:

1. **Better Segmentation Quality**

   - Higher Dice scores (typically 0.85-0.95)
   - Improved boundary delineation
   - Reduced false positives/negatives

2. **More Robust Training**

   - Stable convergence
   - Reduced overfitting
   - Better generalization

3. **Comprehensive Evaluation**
   - Statistical significance testing
   - Cross-validation reliability
   - Multiple architecture comparison

## 🔧 Customization

### Adding New Architectures

1. Implement your model in `additional_architectures.py`
2. Add it to the `get_model()` factory function
3. Include it in the comparison configuration

### Modifying Training Parameters

Edit the configuration section in each script:

```python
BATCH_SIZE = 8
NUM_EPOCHS = 50
IMG_SIZE = 256
LEARNING_RATE = 1e-4
```

### Custom Loss Functions

Implement new loss functions in the `CombinedLoss` class or create new ones.

## 📋 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**

   - Reduce batch size
   - Use smaller image size
   - Enable gradient checkpointing

2. **Slow Training**

   - Reduce number of workers if CPU-bound
   - Use mixed precision training
   - Consider smaller models for quick experiments

3. **Poor Performance**
   - Check data preprocessing
   - Verify mask alignment
   - Adjust learning rate
   - Increase training epochs

### Performance Tips

1. **For Quick Experiments**

   - Use `demo_segmentation.py`
   - Reduce epochs and image size
   - Test on subset of data

2. **For Best Results**
   - Use full `comprehensive_comparison.py`
   - Enable data augmentation
   - Use pretrained backbones
   - Perform cross-validation

## 🤝 Contributing

Feel free to contribute by:

- Adding new architectures
- Implementing additional metrics
- Improving visualization
- Optimizing performance
- Adding documentation

## 📚 References

1. **U-Net**: Ronneberger, O., et al. "U-net: Convolutional networks for biomedical image segmentation." MICCAI 2015.

2. **DeepLabV3+**: Chen, L.C., et al. "Encoder-decoder with atrous separable convolution for semantic image segmentation." ECCV 2018.

3. **Attention U-Net**: Oktay, O., et al. "Attention u-net: Learning where to look for the pancreas." MIDL 2018.

4. **U-Net++**: Zhou, Z., et al. "Unet++: A nested u-net architecture for medical image segmentation." DLMIA 2018.

## 📄 License

This project is open source and available under the MIT License.

---

**Note**: This implementation addresses all the challenges mentioned in the reference code:

- ✅ Data augmentation
- ✅ Pretrained backbones
- ✅ Multiple architecture comparison
- ✅ Advanced metrics and evaluation
- ✅ Cross-validation
- ✅ Comprehensive visualization
- ✅ Statistical analysis
