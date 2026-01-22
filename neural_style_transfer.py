#!/usr/bin/env python3
"""
Neural Style Transfer Implementation
Applies artistic styles to photographs using deep learning with VGG19.

Author: AI Assistant
Date: January 2026
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
import argparse


# ============================================================================
# CONFIGURATION
# ============================================================================

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ImageNet normalization values
imageNet_mean = torch.tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
imageNet_std = torch.tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)

# Layer mapping for VGG19
layer_name_mapping = {
    'relu_1': 1,
    'relu_2': 6,
    'relu_3': 11,
    'relu_4': 20,
    'relu_5': 29
}


# ============================================================================
# IMAGE PROCESSING
# ============================================================================

def load_image(image_path, size=512):
    """
    Load and preprocess an image from a file path.
    
    Args:
        image_path (str): Path to the image file
        size (int): Target size for the image (will be resized to size x size)
    
    Returns:
        torch.Tensor: Preprocessed image tensor on the specified device
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = Image.open(image_path).convert('RGB')
    image = image.resize((size, size), Image.Resampling.LANCZOS)
    image_tensor = transforms.ToTensor()(image)
    image_tensor = (image_tensor - imageNet_mean.to(device)) / imageNet_std.to(device)
    return image_tensor.unsqueeze(0).to(device)


def tensor_to_image(tensor):
    """
    Convert a normalized tensor back to a PIL Image.
    
    Args:
        tensor (torch.Tensor): Normalized image tensor
    
    Returns:
        PIL.Image: PIL Image object
    """
    image = tensor.cpu().clone().squeeze(0)
    image = image * imageNet_std.cpu() + imageNet_mean.cpu()
    image = image.clamp(0, 1)
    return transforms.ToPILImage()(image)


def create_sample_images(output_dir='images'):
    """
    Create simple sample images for demonstration.
    
    Args:
        output_dir (str): Directory to save sample images
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create content image (gradient)
    content_array = np.zeros((256, 256, 3), dtype=np.uint8)
    for i in range(256):
        for j in range(256):
            content_array[i, j] = [i, j, (i+j)//2]
    
    content_img = Image.fromarray(content_array, 'RGB')
    content_img.save(os.path.join(output_dir, 'sample_content.jpg'))
    
    # Create style image (pattern)
    style_array = np.zeros((256, 256, 3), dtype=np.uint8)
    for i in range(256):
        for j in range(256):
            style_array[i, j] = [255 - i, (j * 2) % 256, 128]
    
    style_img = Image.fromarray(style_array, 'RGB')
    style_img.save(os.path.join(output_dir, 'sample_style.jpg'))
    
    print(f"Sample images created in '{output_dir}/' directory")


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

def compute_content_loss(generated_features, content_features):
    """
    Compute content loss using Mean Squared Error.
    
    Args:
        generated_features (torch.Tensor): Features of the generated image
        content_features (torch.Tensor): Features of the original content image
    
    Returns:
        torch.Tensor: Content loss value
    """
    return F.mse_loss(generated_features, content_features)


def gram_matrix(features):
    """
    Compute Gram matrix for a given feature map.
    The Gram matrix captures style information by computing correlations between filters.
    
    Args:
        features (torch.Tensor): Feature tensor of shape (batch, channels, height, width)
    
    Returns:
        torch.Tensor: Gram matrix of shape (batch, channels, channels)
    """
    batch, channels, height, width = features.size()
    features = features.view(batch, channels, height * width)
    gram = torch.bmm(features, features.transpose(1, 2))
    return gram / (batch * channels * height * width)


def compute_style_loss(generated_gram, style_gram):
    """
    Compute style loss using Mean Squared Error on Gram matrices.
    
    Args:
        generated_gram (torch.Tensor): Gram matrix of generated image features
        style_gram (torch.Tensor): Gram matrix of style image features
    
    Returns:
        torch.Tensor: Style loss value
    """
    return F.mse_loss(generated_gram, style_gram)


def compute_total_variation_loss(image, weight=0.01):
    """
    Total Variation Loss reduces high-frequency noise.
    
    Args:
        image (torch.Tensor): Image tensor of shape (1, 3, height, width)
        weight (float): Weight parameter for TV loss
    
    Returns:
        torch.Tensor: Total variation loss
    """
    diff_h = torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :]).mean()
    diff_w = torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1]).mean()
    return weight * (diff_h + diff_w)


# ============================================================================
# STYLE TRANSFER CLASS
# ============================================================================

class StyleTransfer:
    """
    Neural Style Transfer implementation using VGG19.
    """
    
    def __init__(self, content_layers=None, style_layers=None):
        """
        Initialize the StyleTransfer class.
        
        Args:
            content_layers (list): Layer names for content representation
            style_layers (list): Layer names for style representation
        """
        self.content_layers = content_layers or ['relu_4']
        self.style_layers = style_layers or ['relu_1', 'relu_2', 'relu_3', 'relu_4', 'relu_5']
        self.layer_indices = layer_name_mapping
        
        # Load pre-trained VGG19
        self.model = models.vgg19(pretrained=True).features.to(device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        
        print("VGG19 model loaded successfully!")
    
    def extract_features(self, image, target_layers):
        """
        Extract features from specified layers.
        
        Args:
            image (torch.Tensor): Input image tensor
            target_layers (list): Layer names to extract features from
        
        Returns:
            dict: Dictionary mapping layer names to feature tensors
        """
        features = {}
        x = image
        relu_count = 0
        
        for layer in self.model:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                relu_count += 1
                layer_id = f'relu_{relu_count}'
                if layer_id in target_layers:
                    features[layer_id] = x
        
        return features
    
    def neural_style_transfer(self, content_path, style_path, iterations=500,
                             content_weight=1.0, style_weight=1000000.0,
                             tv_weight=0.01, learning_rate=0.002):
        """
        Perform neural style transfer.
        
        Args:
            content_path (str): Path to content image
            style_path (str): Path to style image
            iterations (int): Number of optimization iterations
            content_weight (float): Weight for content loss
            style_weight (float): Weight for style loss
            tv_weight (float): Weight for total variation loss
            learning_rate (float): Learning rate for optimizer
        
        Returns:
            tuple: (Generated image tensor, loss history)
        """
        print(f"\nStarting Style Transfer...")
        print(f"Content: {content_path}")
        print(f"Style: {style_path}")
        print(f"Iterations: {iterations}")
        
        # Load images
        content = load_image(content_path)
        style = load_image(style_path)
        
        # Initialize generated image
        generated = (torch.randn_like(content) * 0.1 + content * 0.5).clone().detach().requires_grad_(True)
        
        # Extract target features
        with torch.no_grad():
            content_features = self.extract_features(content, self.content_layers)
            style_features = self.extract_features(style, self.style_layers)
            style_gram_matrices = {name: gram_matrix(features)
                                 for name, features in style_features.items()}
        
        # Initialize optimizer
        optimizer = optim.Adam([generated], lr=learning_rate)
        loss_history = []
        
        # Optimization loop
        for iteration in range(iterations):
            optimizer.zero_grad()
            
            generated_features = self.extract_features(generated, self.content_layers + self.style_layers)
            
            # Content loss
            content_loss = 0
            for layer in self.content_layers:
                if layer in generated_features and layer in content_features:
                    content_loss += compute_content_loss(generated_features[layer], content_features[layer])
            
            # Style loss
            style_loss = 0
            for layer in self.style_layers:
                if layer in generated_features:
                    generated_gram = gram_matrix(generated_features[layer])
                    style_loss += compute_style_loss(generated_gram, style_gram_matrices[layer])
            
            # Total variation loss
            tv_loss = compute_total_variation_loss(generated, weight=tv_weight)
            
            # Total loss
            total_loss = (content_weight * content_loss +
                         style_weight * style_loss +
                         tv_loss)
            
            total_loss.backward()
            optimizer.step()
            
            loss_history.append(total_loss.item())
            
            if (iteration + 1) % 50 == 0:
                print(f"Iteration {iteration + 1}/{iterations}, Loss: {total_loss.item():.4f}")
        
        print("Style transfer completed!")
        return generated.detach(), loss_history


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main function to run style transfer."""
    parser = argparse.ArgumentParser(description='Neural Style Transfer')
    parser.add_argument('--content', type=str, default='images/sample_content.jpg',
                       help='Path to content image')
    parser.add_argument('--style', type=str, default='images/sample_style.jpg',
                       help='Path to style image')
    parser.add_argument('--output', type=str, default='outputs/styled_image.jpg',
                       help='Path to save styled image')
    parser.add_argument('--iterations', type=int, default=500,
                       help='Number of optimization iterations')
    parser.add_argument('--style_weight', type=float, default=1000000.0,
                       help='Weight for style loss')
    parser.add_argument('--content_weight', type=float, default=1.0,
                       help='Weight for content loss')
    
    args = parser.parse_args()
    
    # Create sample images if they don't exist
    if not os.path.exists(args.content) or not os.path.exists(args.style):
        create_sample_images()
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output) or 'outputs', exist_ok=True)
    
    # Perform style transfer
    style_transfer = StyleTransfer()
    generated, loss_history = style_transfer.neural_style_transfer(
        args.content,
        args.style,
        iterations=args.iterations,
        content_weight=args.content_weight,
        style_weight=args.style_weight
    )
    
    # Save result
    styled_image = tensor_to_image(generated)
    styled_image.save(args.output)
    print(f"\nStyled image saved to: {args.output}")
    
    # Plot loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel('Total Loss')
    plt.title('Style Transfer Loss Curve')
    plt.grid(True, alpha=0.3)
    plt.show()


if __name__ == '__main__':
    main()
