import os
import numpy as np
import torch
import torch.utils.data
from PIL import Image
import xml.etree.ElementTree as ET
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from torch.utils.data import DataLoader
from torchvision.ops import box_iou


# ==============================
# 1) Dataset dạng VOC XML
# ==============================
class VOCDataset(torch.utils.data.Dataset):
    def __init__(self, root, classes, transforms=None):
        self.root = root
        self.transforms = transforms
        self.classes = classes            # ["background", "person", "cat", ...]
        self.image_files = sorted([f for f in os.listdir(root) if f.endswith(".jpg")])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root, self.image_files[idx])
        xml_path = img_path.replace(".jpg", ".xml")

        # Load image
        img = Image.open(img_path).convert("RGB")

        # Read XML
        tree = ET.parse(xml_path)
        root = tree.getroot()

        boxes = []
        labels = []

        for obj in root.findall("object"):
            cls = obj.find("name").text
            if cls not in self.classes:
                continue

            bbox = obj.find("bndbox")
            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.classes.index(cls))

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels
        }

        if self.transforms:
            img = self.transforms(img)

        return img, target


# ==============================
# 2) Training utilities
# ==============================
def collate_fn(batch):
    return tuple(zip(*batch))


def calculate_map(preds, gts):
    """
    Tính mAP@0.5 rất đơn giản để log trong quá trình train.
    """
    aps = []

    for pred_boxes, gt_boxes in zip(preds, gts):
        if len(pred_boxes) == 0 or len(gt_boxes) == 0:
            continue

        ious = box_iou(pred_boxes, gt_boxes)
        tp = (ious.max(dim=1)[0] >= 0.5).sum().item()
        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - tp

        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)

        aps.append(precision * recall)

    return np.mean(aps) if aps else 0


# ==============================
# 3) MAIN TRAINING
# ==============================
def main():
    # ------------------------------
    # Config
    # ------------------------------
    DATASET_TRAIN = "dataset/train"      # chứa *.jpg + *.xml
    DATASET_VAL = "dataset/val"
    DATASET_TEST = "dataset/test"
    NUM_CLASSES = 34   # VD: background + 5 người

    classes = ["Ca_chua_bac_la", "Ca_chua_dom_la_Septoria", "Ca_chua_healthy", "Ca_chua_heo_Verticillium", "Ca_chua_la_xoan","Chuoi_healthy","Chuoi_nam_cordana","Chuoi_nam_sigatoka","Chuoi_pestalotiopsis","Dieu_bo_cat_la","Dieu_chay_mu","Dieu_dom_ri_sat","Dieu_healthy","Dieu_than_thu","Khoai_mi_bac_la_do_vi_khuan","Khoai_mi_dom_la_nau","Khoai_mi_healthy","Khoai_mi_kham_la_san","Khoai_mi_sau_xanh","Ngo_bac_la","Ngo_bo_la","Ngo_chau_chau","Ngo_dom_la","Ngo_healthy","Ngo_sau_keo_mua_thu","Ngo_soc_la","Xoai_bo_cat_la","Xoai_domden_vi_khuan","Xoai_healthy","Xoai_kho_la","Xoai_nam_bo_hong","Xoai_phan_trang","Xoai_ruoi_duc_xoai","Xoai_than_thu"]

    NUM_EPOCHS = 1
    LR = 0.0004
    BATCH_SIZE = 8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ------------------------------
    # Dataset & DataLoader
    # ------------------------------
    train_ds = VOCDataset(DATASET_TRAIN, classes, transforms=F.to_tensor)
    val_ds = VOCDataset(DATASET_VAL, classes, transforms=F.to_tensor)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1,
                            shuffle=False, collate_fn=collate_fn)

    # ------------------------------
    # Model
    # ------------------------------
    model = fasterrcnn_resnet50_fpn(
    weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,   # pretrained dùng COCO
)

    # Thay box predictor cho số lớp mới
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

    model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.3)

    # ------------------------------
    # Training Loop
    # ------------------------------
    best_map = 0
    import csv

    # file csv log
    with open("results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "map"])

    for epoch in range(NUM_EPOCHS):
        model.train()
        losses_epoch = []

        for imgs, targets in train_loader:
            imgs = [img.to(device) for img in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(imgs, targets)
            loss = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses_epoch.append(loss.item())

        lr_scheduler.step()

        # ------------------------------
        # Evaluate mAP
        # ------------------------------
        model.eval()
        preds_boxes = []
        gts_boxes = []

        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = [img.to(device) for img in imgs]
                outputs = model(imgs)

                preds_boxes.append(outputs[0]["boxes"].cpu())
                gts_boxes.append(targets[0]["boxes"])

        map05 = calculate_map(preds_boxes, gts_boxes)
        avg_loss = np.mean(losses_epoch)

        print(f"[Epoch {epoch+1}/{NUM_EPOCHS}] Loss: {avg_loss:.4f} | mAP@0.5: {map05:.3f}")

        # ------------------------------
        # Save logs to CSV
        # ------------------------------
        with open("results.csv", "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, avg_loss, map05])

        # ------------------------------
        # Save last.pth
        # ------------------------------
        torch.save(model.state_dict(), "last.pth")

        # ------------------------------
        # Save best.pth (nếu mAP tốt hơn)
        # ------------------------------
        if map05 > best_map:
            best_map = map05
            torch.save(model.state_dict(), "best.pth")
            print(f"🔥 Saved new BEST model (mAP={best_map:.3f})")

    print("Training finished!")


if __name__ == "__main__":
    main()
