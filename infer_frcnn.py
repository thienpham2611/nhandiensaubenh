import torch
import torchvision
from torchvision.transforms import functional as F
from PIL import Image, ImageDraw, ImageFont
import numpy as np

CLASSES = ["Ca_chua_bac_la", "Ca_chua_dom_la_Septoria", "Ca_chua_healthy", "Ca_chua_heo_Verticillium",
           "Ca_chua_la_xoan","Chuoi_healthy","Chuoi_nam_cordana","Chuoi_nam_sigatoka","Chuoi_pestalotiopsis",
           "Dieu_bo_cat_la","Dieu_chay_mu","Dieu_dom_ri_sat","Dieu_healthy","Dieu_than_thu",
           "Khoai_mi_bac_la_do_vi_khuan","Khoai_mi_dom_la_nau","Khoai_mi_healthy","Khoai_mi_kham_la_san",
           "Khoai_mi_sau_xanh","Ngo_bac_la","Ngo_bo_la","Ngo_chau_chau","Ngo_dom_la","Ngo_healthy",
           "Ngo_sau_keo_mua_thu","Ngo_soc_la","Xoai_bo_cat_la","Xoai_domden_vi_khuan","Xoai_healthy",
           "Xoai_kho_la","Xoai_nam_bo_hong","Xoai_phan_trang","Xoai_ruoi_duc_xoai","Xoai_than_thu"]

NUM_CLASSES = len(CLASSES)   # = 34
# =========================
# Load model Faster R-CNN
# =========================
def load_frcnn_model(weight_path, num_classes=34):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None, num_classes=num_classes)
    model.load_state_dict(torch.load(weight_path, map_location="cpu"))
    model.eval()
    return model


# =========================
# Dự đoán từ ảnh PIL
# =========================
def predict_image_from_pil(model, img_pil, conf_thresh=0.3):
    img = img_pil.convert("RGB")
    img_tensor = F.to_tensor(img)

    with torch.no_grad():
        preds = model([img_tensor])[0]

    boxes = preds["boxes"].cpu().numpy()
    scores = preds["scores"].cpu().numpy()
    labels = preds["labels"].cpu().numpy()

    results = []
    for box, score, label in zip(boxes, scores, labels):
        if score >= conf_thresh:
            results.append({
                "box": box.astype(int),
                "score": float(score),
                "class_id": int(label)
            })

    return results


# =========================
# Vẽ khung + class + % giống YOLO
# =========================
def draw_boxes(img_pil, predictions, class_names):
    img = img_pil.copy()
    draw = ImageDraw.Draw(img)

    # font
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()

    for pred in predictions:
        x1, y1, x2, y2 = pred["box"]
        cls_id = pred["class_id"]
        score = pred["score"]
        cls_name = class_names[cls_id]

        label = f"{cls_name} {score*100:.1f}%"

        # khung
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        # label
        text_w, text_h = draw.textsize(label, font)
        draw.rectangle([x1, y1 - text_h - 4, x1 + text_w + 4, y1], fill="red")
        draw.text((x1 + 2, y1 - text_h - 2), label, fill="white", font=font)

    return img
