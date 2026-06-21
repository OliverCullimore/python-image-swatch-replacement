# Python Image Swatch Replacement Engine

This project is a FastAPI-based Component-Aware Sofa & Feet Processing Engine that automates fabric swatch replacement on showrooms using state-of-the-art vision models: Google's **OWL-ViT** for zero-shot object/component detection and Meta's **Segment Anything Model (SAM)** for high-fidelity masking and segmenting.

## Prerequisites & Installation

Make sure you have [uv](https://github.com/astral-sh/uv) installed, which is the recommended package manager for this repository.

1. **Clone the repository** (if not already done).
2. **Install dependencies**:
   ```bash
   uv sync
   ```

---

## Downloading SAM Checkpoint Models

The engine requires Meta's local SAM checkpoint weights to run the segmentation pipeline. By default, the application is configured to look for the **ViT-H (ViT-Huge)** model checkpoint named `sam_vit_h_4b8939.pth` in the root directory of the project.

### 1. Direct Download Links

Choose one of the following models, though **ViT-H** is required for the default configuration in `app.py`:

* **ViT-H (Huge - Default)**: [sam_vit_h_4b8939.pth (2.4 GB)](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)
* **ViT-L (Large)**: [sam_vit_l_0b3195.pth (1.25 GB)](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth)
* **ViT-B (Base)**: [sam_vit_b_01ec64.pth (375 MB)](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)

### 2. Download via Terminal (Recommended)

To download the default model directly to your project root folder, execute one of the following commands in your terminal:

#### Using `curl`:
```bash
curl -L -o sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

#### Using `wget`:
```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

### 3. Model Placement

Place the downloaded `.pth` file in the root directory of this repository:

```
python-image-swatch-replacement/
├── app.py
├── pyproject.toml
├── sam_vit_h_4b8939.pth  <-- Place here!
└── ...
```

*Note: If you decide to use a smaller model variant (like ViT-B or ViT-L) to save memory/disk space, remember to update `SAM_CHECKPOINT` and `SAM_TYPE` variables at the top of `app.py`.*

---

## Running the Engine

Once the checkpoint is downloaded and placed in the project root, you can start the FastAPI application:

```bash
uv run uvicorn app:app --reload
```

The application will automatically detect the checkpoint, initialize the OWL-ViT and SAM pipelines on your GPU/CPU, and make the `/process-fabric` API endpoint available for use.

---

## Disclaimer

> **Note:** Artificial Intelligence (AI) was used to design, write, and structure this entire project.
