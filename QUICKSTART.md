# Quick Start Guide - Neural Style Transfer

## 5-Minute Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Notebook (Recommended)
```bash
jupyter notebook neural_style_transfer.ipynb
```
- Press "Run All" or execute cells one by one
- Results appear inline with visualizations

### 3. Or Use the Script
```bash
python neural_style_transfer.py
```
This will automatically:
- Create sample images
- Run style transfer (300 iterations)
- Save result to `outputs/styled_image.jpg`

---

## Customization Examples

### Example 1: Use Your Own Images
```bash
python neural_style_transfer.py \
    --content your_photo.jpg \
    --style artistic_style.jpg \
    --output my_result.jpg
```

### Example 2: Increase Quality (takes longer)
```bash
python neural_style_transfer.py \
    --iterations 1000 \
    --style_weight 5000000
```

### Example 3: Preserve Content Details
```bash
python neural_style_transfer.py \
    --style_weight 500000 \
    --content_weight 5.0
```

---

## Expected Output

**Using default parameters (~2-3 minutes on CPU):**
- Generated styled image saved to `outputs/styled_image.jpg`
- Loss curve plot displayed
- Console output shows optimization progress

**Success indicators:**
- ✓ "Style transfer completed!" message
- ✓ Loss value decreases over iterations
- ✓ Image saved successfully

---

## File Structure After First Run

```
Internship 3/
├── neural_style_transfer.ipynb      ← Run this (interactive)
├── neural_style_transfer.py         ← Or run this (CLI)
├── README.md                         ← Full documentation
├── QUICKSTART.md                     ← This file
├── requirements.txt                  ← Dependencies
├── .gitignore                        ← Git configuration
├── images/
│   ├── sample_content.jpg           ← Auto-generated
│   └── sample_style.jpg             ← Auto-generated
└── outputs/
    ├── styled_image.jpg             ← Generated result
    └── *.jpg                         ← More results
```

---

## Common Issues & Fixes

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'torch'` | Run: `pip install -r requirements.txt` |
| Takes very long (> 10 min) | Use smaller images or reduce iterations |
| Bad quality results | Increase `--iterations` to 1000+ |
| Out of memory error | Reduce image size in code or use CPU |
| GPU not detected | Install CUDA drivers or use CPU |

---

## Next Steps

1. **Experiment with Parameters:**
   - Modify `style_weight` and `content_weight`
   - Observe how results change

2. **Try Different Images:**
   - Use your own photos and styles
   - Compare results with different image pairs

3. **Optimize for Speed:**
   - Use GPU with CUDA
   - Reduce image resolution
   - Use fast neural style transfer models

4. **Create a Gallery:**
   - Save multiple results with different parameters
   - Document your favorite settings

5. **Deploy to Production:**
   - Use lightweight models
   - Implement real-time processing
   - Create a web interface

---

## Resources

- **Full Documentation:** See `README.md`
- **Code Examples:** Check comments in `.py` and `.ipynb` files
- **PyTorch Docs:** https://pytorch.org/docs/
- **Style Transfer Paper:** https://arxiv.org/abs/1508.06576

---

**Ready to create beautiful stylized images? Run one of the commands above and enjoy! 🎨**
