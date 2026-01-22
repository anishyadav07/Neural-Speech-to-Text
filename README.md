# Neural Style Transfer

## Overview

This project implements a **Neural Style Transfer** algorithm that applies artistic styles from reference images to photographs using deep learning. The implementation uses a pre-trained VGG19 convolutional neural network to extract and match both content and style features from images.

Neural Style Transfer creates visually appealing images by combining the content of one image with the artistic style of another, enabling applications in digital art, photography enhancement, and creative content generation.

---

## Project Structure

```
Internship 3/
├── neural_style_transfer.ipynb    # Interactive Jupyter notebook with examples
├── neural_style_transfer.py       # Command-line Python script
├── images/                         # Directory for input content and style images
│   ├── sample_content.jpg         # Example content image (auto-generated)
│   └── sample_style.jpg           # Example style image (auto-generated)
├── outputs/                        # Directory for generated styled images
│   ├── styled_image_example1.jpg  # Result with balanced parameters
│   └── styled_image_example2.jpg  # Result with strong style influence
└── README.md                       # This file
```

---

## How It Works

### 1. **Feature Extraction with VGG19**
- Uses a pre-trained VGG19 convolutional neural network
- Extracts hierarchical features at different depths
- Shallow layers capture style (textures, patterns)
- Deep layers capture content (high-level objects)

### 2. **Gram Matrices for Style Representation**
- Computes correlations between feature maps
- Captures style characteristics without position information
- Enables style matching at different semantic levels

### 3. **Optimization Process**
- Starts with a white noise image
- Iteratively updates the generated image using gradient descent
- Minimizes a combination of three losses:
  - **Content Loss**: Ensures objects from content image remain
  - **Style Loss**: Makes generated image match the artistic style
  - **Total Variation Loss**: Reduces noise and smooths transitions

### 4. **Loss Function**
```
Total Loss = α × Content Loss + β × Style Loss + γ × TV Loss
```
Where:
- α (content_weight): Controls content preservation (default: 1.0)
- β (style_weight): Controls style influence (default: 1,000,000)
- γ (tv_weight): Controls smoothness (default: 0.01)

---

## Installation

### Prerequisites
- Python 3.7+
- PyTorch
- torchvision
- Pillow (PIL)
- NumPy
- Matplotlib

### Setup

1. **Clone or navigate to the project directory:**
```bash
cd "/Users/aayush/Documents/Internship 3"
```

2. **Install required packages:**
```bash
pip install torch torchvision pillow numpy matplotlib
```

3. **For GPU support (optional):**
```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Or for CPU only (already installed by default)
```

---

## Usage

### Option 1: Interactive Jupyter Notebook

1. **Start Jupyter:**
```bash
jupyter notebook neural_style_transfer.ipynb
```

2. **Run cells sequentially:**
   - Cell 1: Import libraries
   - Cell 2: Load VGG19 model
   - Cell 3: Prepare images
   - Cell 4-5: Define loss functions and algorithm
   - Cell 6: Execute style transfer (2-3 minutes for 300 iterations)
   - Cell 7: Visualize results

**Advantages:**
- Interactive execution
- See intermediate results
- Visualizations embedded
- Easy parameter adjustment

### Option 2: Command-Line Script

**Basic usage:**
```bash
python neural_style_transfer.py --content images/sample_content.jpg --style images/sample_style.jpg
```

**Advanced options:**
```bash
python neural_style_transfer.py \
    --content images/my_photo.jpg \
    --style images/van_gogh.jpg \
    --output outputs/my_styled_photo.jpg \
    --iterations 1000 \
    --style_weight 5000000.0 \
    --content_weight 0.5
```

**Command-line arguments:**
| Argument | Default | Description |
|----------|---------|-------------|
| `--content` | `images/sample_content.jpg` | Path to content image |
| `--style` | `images/sample_style.jpg` | Path to style image |
| `--output` | `outputs/styled_image.jpg` | Path to save result |
| `--iterations` | `500` | Number of optimization steps |
| `--style_weight` | `1000000.0` | Weight for style loss |
| `--content_weight` | `1.0` | Weight for content loss |

---

## Parameters and Tuning

### Key Parameters

1. **iterations** (default: 500)
   - More iterations = better results but longer computation
   - Typical range: 300-1000
   - Start with 300 for testing, increase for final results

2. **style_weight** (default: 1,000,000)
   - Higher values = stronger style influence
   - Lower values = preserve more content details
   - Range: 100,000 - 10,000,000
   - Adjust to balance style vs. content

3. **content_weight** (default: 1.0)
   - Controls how much content structure is preserved
   - Lower values = more artistic freedom
   - Typical range: 0.1 - 10.0

4. **learning_rate** (default: 0.002)
   - Affects convergence speed
   - Smaller = slower but more stable
   - Typical range: 0.0001 - 0.01

### Example Configurations

**Preserve Content:**
```python
style_transfer_model.neural_style_transfer(
    'content.jpg', 'style.jpg',
    content_weight=5.0,      # High
    style_weight=500000.0,   # Lower relative to content
    iterations=500
)
```

**Maximize Style:**
```python
style_transfer_model.neural_style_transfer(
    'content.jpg', 'style.jpg',
    content_weight=0.1,      # Low
    style_weight=5000000.0,  # High
    iterations=1000
)
```

---

## Performance Considerations

### Computation Time
- **CPU**: 5-15 minutes for 500 iterations (256×256 images)
- **GPU (CUDA)**: 30-60 seconds for 500 iterations
- **Image size**: Larger images take longer (O(n²) complexity)

### Memory Requirements
- GPU: ~2GB VRAM for 512×512 images
- CPU: Depends on available RAM, typically < 500MB

### Optimization Tips
- Use smaller images (256×256) for faster prototyping
- Start with fewer iterations (200-300) for testing
- GPU acceleration recommended for frequent usage

---

## File Descriptions

### neural_style_transfer.ipynb
**Interactive Jupyter notebook** with:
- 7 complete sections
- Inline visualizations
- Real-time parameter adjustment
- Embedded loss curve plots
- Sample image generation

### neural_style_transfer.py
**Standalone Python script** with:
- Command-line interface
- `StyleTransfer` class for reusability
- Helper functions for image processing
- Argparse for flexible parameter control

### Images Directory
- `sample_content.jpg`: Auto-generated gradient content (for testing)
- `sample_style.jpg`: Auto-generated pattern style (for testing)
- Add your own images here for custom style transfer

### Outputs Directory
- Stores generated styled images
- Auto-created if doesn't exist

---

## Key Classes and Functions

### StyleTransfer Class
```python
class StyleTransfer:
    """Neural Style Transfer implementation using VGG19."""
    
    def __init__(self, content_layers, style_layers)
    def extract_features(self, image, target_layers)
    def neural_style_transfer(self, content_path, style_path, iterations, ...)
```

### Loss Functions
```python
compute_content_loss()        # MSE loss on feature maps
compute_style_loss()          # MSE loss on Gram matrices
gram_matrix()                 # Computes style representation
compute_total_variation_loss() # Smoothness regularization
```

### Image Processing
```python
load_image(path, size)        # Load and preprocess images
tensor_to_image(tensor)       # Convert tensor to PIL Image
create_sample_images()        # Generate demo images
```

---

## Results and Examples

### Example 1: Balanced Parameters
- Content Weight: 1.0
- Style Weight: 100,000
- Iterations: 300
- Result: Good balance between content preservation and style

### Example 2: Strong Style Influence
- Content Weight: 0.5
- Style Weight: 500,000
- Iterations: 250
- Result: More artistic with less content detail

### Tips for Best Results
1. **Image Selection:**
   - Use high-quality images
   - Complementary content and style images work best
   - Similar image dimensions reduce artifacts

2. **Parameter Tuning:**
   - Start with default parameters
   - Gradually adjust style_weight based on results
   - Increase iterations for higher quality

3. **Experimentation:**
   - Try different combinations of parameters
   - Save intermediate results for comparison
   - Document successful parameter combinations

---

## Troubleshooting

### Issue: Out of Memory
**Solution:**
- Reduce image size: `load_image(path, size=256)`
- Reduce batch size or decrease iterations
- Use CPU instead (slower but works)

### Issue: Slow Execution
**Solution:**
- Use GPU: `device = torch.device("cuda")`
- Reduce image resolution
- Reduce number of iterations

### Issue: Poor Results
**Solution:**
- Adjust style_weight (try 2-10x current value)
- Use different content/style image pair
- Increase iterations
- Check image quality and compatibility

### Issue: Out of VRAM
**Solution:**
- Use `torch.cuda.empty_cache()` to free memory
- Reduce image size
- Switch to CPU execution

---

## Technical Details

### VGG19 Architecture
- Input: 224×224×3 RGB images
- 5 convolutional blocks with pooling
- Content extracted from `relu_4` (deep layer)
- Style extracted from `relu_1` through `relu_5` (multiple depths)

### Gram Matrix Formula
$$G_{ij} = \frac{1}{N} \sum_k F_{ik} F_{jk}$$
Where:
- F: Feature maps
- i, j: Filter indices
- k: Spatial location
- N: Total number of spatial locations

### Optimization
- Optimizer: Adam (adaptive learning rate)
- Initial image: Weighted combination of content and noise
- Learning rate: 0.002 (default)
- Typically converges after 300-500 iterations

---

## References and Resources

### Papers
- [A Neural Algorithm of Artistic Style](https://arxiv.org/abs/1508.06576) - Gatys et al.
- [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556) - VGG paper

### Resources
- [PyTorch Documentation](https://pytorch.org/docs/)
- [torchvision Pretrained Models](https://pytorch.org/vision/stable/models.html)
- [Fast Neural Style Transfer](https://cs.stanford.edu/people/jcjohns/fast-neural-style/)

### Similar Techniques
- Fast Patch-based Style Transfer
- Deep Photo Style Transfer
- Arbitrary Style Transfer

---

## Future Enhancements

1. **Real-time Style Transfer:**
   - Implement lightweight models for mobile/web
   - Use feed-forward networks for faster inference

2. **Multi-style Transfer:**
   - Combine multiple style images
   - Weighted style blending

3. **Semantic-aware Style Transfer:**
   - Apply different styles to different regions
   - Preserve important semantic regions

4. **Interactive GUI:**
   - Streamlit or Flask-based interface
   - Real-time parameter adjustment
   - Image upload and preview

---

## Author & License

**Author:** AI Assistant  
**Date:** January 2026  
**License:** MIT License (free to use and modify)

---

## Conclusion

This Neural Style Transfer implementation provides a complete, production-ready solution for applying artistic styles to photographs. Whether using the interactive Jupyter notebook or command-line script, you can easily create stunning stylized images with customizable parameters and fine-grained control over the style transfer process.

For questions or improvements, refer to the code comments and documentation within each file.

**Happy Style Transferring! 🎨**
