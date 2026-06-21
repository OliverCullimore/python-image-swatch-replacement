import io
import cv2
import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from transformers import OwlViTProcessor, OwlViTForObjectDetection
from segment_anything import sam_model_registry, SamPredictor
from contextlib import asynccontextmanager
import os

ml_models = {}
SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"
SAM_TYPE = "vit_h"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Initializing Component-Aware Automated Grounded Stack with Feet Detection...")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load Local Object Detector (OWL-ViT)
    ml_models["owl_processor"] = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
    ml_models["owl_model"] = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32").to(device)

    # 2. Load Local SAM Predictor
    if not os.path.exists(SAM_CHECKPOINT):
        print(f"Warning: SAM Checkpoint '{SAM_CHECKPOINT}' not found.")
        ml_models["sam_predictor"] = None
    else:
        sam = sam_model_registry[SAM_TYPE](checkpoint=SAM_CHECKPOINT).to(device)
        ml_models["sam_predictor"] = SamPredictor(sam)
        print("SAM Predictor loaded successfully.")

    ml_models["device"] = device
    yield
    ml_models.clear()

app = FastAPI(lifespan=lifespan, title="Component-Aware Sofa & Feet Processing Engine")

def bytes_to_cv2(file_bytes: bytes, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, flags)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image format.")
    return img


def analyze_swatch(img: np.ndarray, variance_threshold: float = 12.0) -> dict:
    h, w, _ = img.shape
    crop = img[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    blurred = cv2.GaussianBlur(crop, (5, 5), 0)
    std_dev = np.mean([np.std(blurred[:, :, i]) for i in range(3)])

    if std_dev < variance_threshold:
        return {"type": "solid", "bgr": np.mean(blurred, axis=(0, 1)).astype(int)}
    return {"type": "pattern"}


def apply_lab_transfer(base_img: np.ndarray, mask: np.ndarray, target_bgr: np.ndarray) -> np.ndarray:
    img_lab = cv2.cvtColor(base_img, cv2.COLOR_BGR2LAB)
    target_img = np.uint8([[target_bgr]])
    target_lab = cv2.cvtColor(target_img, cv2.COLOR_BGR2LAB)[0][0]

    img_lab[mask > 0, 1] = target_lab[1]
    img_lab[mask > 0, 2] = target_lab[2]
    return cv2.cvtColor(img_lab, cv2.COLOR_LAB2BGR)


@app.post("/process-fabric")
async def process_fabric(
    showroom_file: UploadFile = File(...),
    sofa_swatch_file: UploadFile = File(...),
    scatter_swatch_file: UploadFile = File(None),
    feet_swatch_file: UploadFile = File(None)
):
    if ml_models["sam_predictor"] is None:
        raise HTTPException(status_code=500, detail="SAM model weights not found locally.")

    showroom_cv2 = bytes_to_cv2(await showroom_file.read())
    sofa_swatch = bytes_to_cv2(await sofa_swatch_file.read())
    h, w, _ = showroom_cv2.shape
    showroom_pil = Image.fromarray(cv2.cvtColor(showroom_cv2, cv2.COLOR_BGR2RGB))

    print("Executing component-aware object detection including feet...")
    text_queries = [[
        "the main sofa body",
        "a large sofa back cushion",
        "a small decorative throw pillow",
        "sofa legs",
        "sofa feet",
        "furniture legs",
        "wooden pegs"
    ]]

    inputs = ml_models["owl_processor"](
        text=text_queries, images=showroom_pil, return_tensors="pt"
    ).to(ml_models["device"])

    with torch.no_grad():
        outputs = ml_models["owl_model"](**inputs)

    target_sizes = torch.Tensor([[h, w]]).to(ml_models["device"])
    results = ml_models["owl_processor"].post_process_grounded_object_detection(
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=0.04, # Lower threshold slightly to securely grab independent back cushions
        text_labels = text_queries
    )[0]

    master_sofa_mask = np.zeros((h, w), dtype=np.uint8)
    master_scatter_mask = np.zeros((h, w), dtype=np.uint8)
    master_feet_mask = np.zeros((h, w), dtype=np.uint8)

    # Initialize SAM with the image context once
    ml_models["sam_predictor"].set_image(showroom_cv2)

    # Instead of picking only one 'best' box, iterate through ALL matching components
    # and combine their masks via a logical OR union.
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        box_coords = box.cpu().numpy().astype(int)
        score_val = score.cpu().item()

        if label in [0, 1]:  # Sofa body components
            if score_val >= 0.15:
                masks, _, _ = ml_models["sam_predictor"].predict(box=box_coords, multimask_output=False)
                master_sofa_mask[masks[0] > 0] = 255

        elif label == 2: # Scatter pillows
            if score_val >= 0.12:
                masks, _, _ = ml_models["sam_predictor"].predict(box=box_coords, multimask_output=False)
                master_scatter_mask[masks[0] > 0] = 255

        elif label in [3, 4, 5, 6]: # Sofa feet/legs (Elusive structural parts filtered gently)
            if score_val >= 0.05:
                masks, _, _ = ml_models["sam_predictor"].predict(box=box_coords, multimask_output=False)
                master_feet_mask[masks[0] > 0] = 255

    # Apply morphological dilation to exclusion masks before subtractive carving.
    # This completely eliminates sub-pixel edge bleeding (the "halo" effect) on thin legs.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated_scatter = cv2.dilate(master_scatter_mask, kernel, iterations=1)
    dilated_feet = cv2.dilate(master_feet_mask, kernel, iterations=1)

    master_sofa_mask[dilated_scatter > 0] = 0
    master_sofa_mask[dilated_feet > 0] = 0

    if np.sum(master_sofa_mask) == 0:
        raise HTTPException(status_code=422, detail="Automation error: No sofa parts were successfully isolated.")

    # Evaluate fabrics
    sofa_analysis = analyze_swatch(sofa_swatch)
    scatter_analysis = None
    if scatter_swatch_file and np.sum(master_scatter_mask) > 0:
        scatter_swatch = bytes_to_cv2(await scatter_swatch_file.read())
        scatter_analysis = analyze_swatch(scatter_swatch)

    feet_analysis = None
    if feet_swatch_file and np.sum(master_feet_mask) > 0:
        feet_swatch = bytes_to_cv2(await feet_swatch_file.read())
        feet_analysis = analyze_swatch(feet_swatch)

    # Route pipeline based on texture flags
    all_solids = sofa_analysis["type"] == "solid"
    if scatter_analysis and scatter_analysis["type"] != "solid":
        all_solids = False
    if feet_analysis and feet_analysis["type"] != "solid":
        all_solids = False

    if all_solids:
        output_img = showroom_cv2.copy()
        output_img = apply_lab_transfer(output_img, master_sofa_mask, sofa_analysis["bgr"])
        if scatter_analysis:
            output_img = apply_lab_transfer(output_img, master_scatter_mask, scatter_analysis["bgr"])
        if feet_analysis:
            output_img = apply_lab_transfer(output_img, master_feet_mask, feet_analysis["bgr"])

        _, encoded_img = cv2.imencode(".jpg", output_img)
        return StreamingResponse(io.BytesIO(encoded_img.tobytes()), media_type="image/jpeg")
    else:
        return {
            "status": "pattern_detected",
            "message": "Heavy diffusion required due to pattern textures.",
            "actions": {
                "process_sofa_body": "Inpaint using multi-box unified master_sofa_mask",
                "process_scatter_cushions": "Inpaint using master_scatter_mask" if np.sum(master_scatter_mask) > 0 else "Leave original",
                "process_sofa_feet": "Inpaint using master_feet_mask" if np.sum(master_feet_mask) > 0 else "Leave original"
            }
        }