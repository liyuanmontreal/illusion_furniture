# Optical Illusion Furniture Generator 
Create whimsical “trompe-l'œil” furniture looks from a normal furniture photo using classic image warps.
This is a lightweight, runnable prototype that does not require large models. It uses OpenCV to create:
- **Melt** (Dali-like droop)
- **Bend** (cartoon bow / spinal curve)
- **Twist** (perspective skew)
- **Bounce** (bulge/pinch)
- **Cartoon** (edge + bilateral)

Todo：
plug in Stable Diffusion + ControlNet (Depth/Seg/Inpaint) and Blender shape keys for higher fidelity.

## Quickstart
```bash
# 1) Create a virtual env (recommended)
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Launch the app
python app.py
# Then open the URL shown in terminal.
```

## Usage
- Upload a furniture image (cabinet, dresser, table…).
- Pick a **Style** and adjust sliders (intensity, bend center, twist angle, etc.).
- Download the transformed result.
- Try chaining two transforms (e.g., **Bend → Melt**).


```

## Notes
- Results depend on the input silhouette. Clean background works best.
- For better separation, consider background removal (e.g. `rembg`) before processing.

## Roadmap 
- **v2 (GenAI)**: SDXL + ControlNet-Depth/Lineart for geometry-coherent bending; Inpaint for drawer misalignment.
- **v3 (3D)**: Blender auto-rigged “cabinet rig” (spine + drawer bones) → batch render stylized views; Gaussian Splatting for real scenes.
- **v4 (Research)**: “Illusion Benchmark” — Human/Model perceptual study; optimize for “perceived animacy” score.


