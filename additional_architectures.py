"""
Additional Segmentation Architectures for Comparison
Implements FCN, DeepLab, and Attention U-Net architectures
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import torchvision.transforms.functional as TF

class FCN(nn.Module):
    """Fully Convolutional Network (FCN) implementation"""
    
    def __init__(self, num_classes=1, backbone='resnet50', pretrained=True):
        super().__init__()
        
        if backbone == 'resnet50':
            resnet = models.resnet50(pretrained=pretrained)
            # Remove the last two layers (avgpool and fc)
            self.backbone = nn.Sequential(*list(resnet.children())[:-2])
            backbone_out_channels = 2048
        elif backbone == 'resnet34':
            resnet = models.resnet34(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(resnet.children())[:-2])
            backbone_out_channels = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # FCN head
        self.classifier = nn.Sequential(
            nn.Conv2d(backbone_out_channels, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, num_classes, 1)
        )
        
    def forward(self, x):
        input_size = x.size()[2:]
        
        # Extract features
        features = self.backbone(x)
        
        # Apply classifier
        out = self.classifier(features)
        
        # Upsample to input size
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=False)
        
        return torch.sigmoid(out)

class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling module for DeepLab"""
    
    def __init__(self, in_channels, out_channels=256, atrous_rates=[6, 12, 18]):
        super().__init__()
        
        # 1x1 convolution
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Atrous convolutions
        self.atrous_convs = nn.ModuleList()
        for rate in atrous_rates:
            self.atrous_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        
        # Global average pooling
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Final projection
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(atrous_rates) + 2), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
    
    def forward(self, x):
        size = x.size()[2:]
        
        # Apply different branches
        conv1x1_out = self.conv1x1(x)
        
        atrous_outs = []
        for atrous_conv in self.atrous_convs:
            atrous_outs.append(atrous_conv(x))
        
        global_out = self.global_avg_pool(x)
        global_out = F.interpolate(global_out, size=size, mode='bilinear', align_corners=False)
        
        # Concatenate all outputs
        out = torch.cat([conv1x1_out] + atrous_outs + [global_out], dim=1)
        
        return self.project(out)

class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ implementation"""
    
    def __init__(self, num_classes=1, backbone='resnet50', pretrained=True):
        super().__init__()
        
        if backbone == 'resnet50':
            resnet = models.resnet50(pretrained=pretrained)
            low_level_channels = 256
            high_level_channels = 2048
        elif backbone == 'resnet34':
            resnet = models.resnet34(pretrained=pretrained)
            low_level_channels = 64
            high_level_channels = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Encoder
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # ASPP
        self.aspp = ASPP(high_level_channels)
        
        # Low-level feature projection
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, num_classes, 1)
        )
    
    def forward(self, x):
        input_size = x.size()[2:]
        
        # Encoder
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        low_level_feat = self.layer1(x)
        x = self.layer2(low_level_feat)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # ASPP
        x = self.aspp(x)
        x = F.interpolate(x, size=low_level_feat.size()[2:], mode='bilinear', align_corners=False)
        
        # Low-level feature processing
        low_level_feat = self.low_level_conv(low_level_feat)
        
        # Concatenate and decode
        x = torch.cat([x, low_level_feat], dim=1)
        x = self.decoder(x)
        
        # Upsample to input size
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)
        
        return torch.sigmoid(x)

class AttentionBlock(nn.Module):
    """Attention block for Attention U-Net"""
    
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class AttentionUNet(nn.Module):
    """Attention U-Net implementation"""
    
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super().__init__()
        
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.attentions = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Down part of UNET
        for feature in features:
            self.downs.append(self.double_conv(in_channels, feature))
            in_channels = feature
        
        # Up part of UNET with attention
        for i, feature in enumerate(reversed(features)):
            self.ups.append(
                nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2)
            )
            self.ups.append(self.double_conv(feature*2, feature))
            
            # Add attention blocks
            if i < len(features) - 1:
                self.attentions.append(
                    AttentionBlock(F_g=feature*2, F_l=feature, F_int=feature//2)
                )
        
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
            
            # Apply attention if available
            if idx//2 < len(self.attentions):
                skip_connection = self.attentions[idx//2](x, skip_connection)
            
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx+1](concat_skip)
        
        return torch.sigmoid(self.final_conv(x))

class NestedUNet(nn.Module):
    """U-Net++ (Nested U-Net) implementation"""
    
    def __init__(self, in_channels=3, out_channels=1, deep_supervision=False):
        super().__init__()
        
        self.deep_supervision = deep_supervision
        
        nb_filter = [32, 64, 128, 256, 512]
        
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        self.conv0_0 = self.conv_block(in_channels, nb_filter[0])
        self.conv1_0 = self.conv_block(nb_filter[0], nb_filter[1])
        self.conv2_0 = self.conv_block(nb_filter[1], nb_filter[2])
        self.conv3_0 = self.conv_block(nb_filter[2], nb_filter[3])
        self.conv4_0 = self.conv_block(nb_filter[3], nb_filter[4])
        
        self.conv0_1 = self.conv_block(nb_filter[0]+nb_filter[1], nb_filter[0])
        self.conv1_1 = self.conv_block(nb_filter[1]+nb_filter[2], nb_filter[1])
        self.conv2_1 = self.conv_block(nb_filter[2]+nb_filter[3], nb_filter[2])
        self.conv3_1 = self.conv_block(nb_filter[3]+nb_filter[4], nb_filter[3])
        
        self.conv0_2 = self.conv_block(nb_filter[0]*2+nb_filter[1], nb_filter[0])
        self.conv1_2 = self.conv_block(nb_filter[1]*2+nb_filter[2], nb_filter[1])
        self.conv2_2 = self.conv_block(nb_filter[2]*2+nb_filter[3], nb_filter[2])
        
        self.conv0_3 = self.conv_block(nb_filter[0]*3+nb_filter[1], nb_filter[0])
        self.conv1_3 = self.conv_block(nb_filter[1]*3+nb_filter[2], nb_filter[1])
        
        self.conv0_4 = self.conv_block(nb_filter[0]*4+nb_filter[1], nb_filter[0])
        
        if self.deep_supervision:
            self.final1 = nn.Conv2d(nb_filter[0], out_channels, kernel_size=1)
            self.final2 = nn.Conv2d(nb_filter[0], out_channels, kernel_size=1)
            self.final3 = nn.Conv2d(nb_filter[0], out_channels, kernel_size=1)
            self.final4 = nn.Conv2d(nb_filter[0], out_channels, kernel_size=1)
        else:
            self.final = nn.Conv2d(nb_filter[0], out_channels, kernel_size=1)
    
    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))
        
        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], 1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))
        
        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], 1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))
        
        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))
        
        if self.deep_supervision:
            output1 = torch.sigmoid(self.final1(x0_1))
            output2 = torch.sigmoid(self.final2(x0_2))
            output3 = torch.sigmoid(self.final3(x0_3))
            output4 = torch.sigmoid(self.final4(x0_4))
            return [output1, output2, output3, output4]
        else:
            output = torch.sigmoid(self.final(x0_4))
            return output

def get_model(model_name, **kwargs):
    """Factory function to get models by name"""
    
    models = {
        'fcn_resnet50': lambda: FCN(backbone='resnet50', **kwargs),
        'fcn_resnet34': lambda: FCN(backbone='resnet34', **kwargs),
        'deeplabv3plus_resnet50': lambda: DeepLabV3Plus(backbone='resnet50', **kwargs),
        'deeplabv3plus_resnet34': lambda: DeepLabV3Plus(backbone='resnet34', **kwargs),
        'attention_unet': lambda: AttentionUNet(**kwargs),
        'nested_unet': lambda: NestedUNet(**kwargs),
        'nested_unet_ds': lambda: NestedUNet(deep_supervision=True, **kwargs),
    }
    
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available models: {list(models.keys())}")
    
    return models[model_name]()

if __name__ == "__main__":
    # Test all models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    models_to_test = [
        'fcn_resnet50',
        'deeplabv3plus_resnet50', 
        'attention_unet',
        'nested_unet'
    ]
    
    for model_name in models_to_test:
        print(f"Testing {model_name}...")
        model = get_model(model_name)
        model.to(device)
        
        # Test forward pass
        x = torch.randn(2, 3, 256, 256).to(device)
        with torch.no_grad():
            output = model(x)
            if isinstance(output, list):  # For models with deep supervision
                print(f"  Output shapes: {[o.shape for o in output]}")
            else:
                print(f"  Output shape: {output.shape}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print()
