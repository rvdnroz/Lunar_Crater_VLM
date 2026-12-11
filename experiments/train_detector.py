"""Faster R-CNN krater dedektörünü hazır etiketli verilerle eğitir (test görüntüleri kullanılmaz).

Aşama 1: Robbins + elle etiketli veri. Aşama 2: yalnız elle etiketli veriyle ince ayar.
Model seçimi elle etiketli doğrulama bölümüne göre yapılır; pilot (10 görüntü) güven eşiği içindir.

    python -m experiments.train_detector [--smoke]
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

from src.izleme.izlem import Izlem
from src.evaluation.matching import match_iou

ROOT = Path(__file__).resolve().parents[1] / "data" / "ek_veri"
SIZE, BATCH, SEED = 640, 12, 2209
CONFS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def excluded() -> set[tuple[str, int]]:
    path = ROOT / "onizleme" / "silinecekler.txt"
    out = set()
    for line in path.read_text().splitlines() if path.exists() else []:
        parts = line.split()
        if len(parts) == 2 and not line.startswith("#") and parts[1].isdigit():
            out.add((parts[0], int(parts[1])))
    return out


def load_list(name: str, split: str) -> list[Path]:
    drop = excluded()
    with open(ROOT / "onizleme" / f"{name}.csv") as f:
        rows = list(csv.DictReader(f))
    return [ROOT / r["gorsel"] for r in rows
            if (name, int(r["no"])) not in drop and f"/images/{split}/" in r["gorsel"]]


def read_boxes(img: Path, width: int, height: int) -> list[list[float]]:
    lab = Path(*["labels" if p == "images" else p for p in img.parts]).with_suffix(".txt")
    out = []
    for line in lab.read_text().splitlines():
        _, x, y, w, h = map(float, line.split()[:5])
        out.append([(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height])
    return out


class Craters(Dataset):
    def __init__(self, files: list[Path], train: bool):
        self.files, self.train = files, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        im = Image.open(self.files[i]).convert("L")
        boxes = torch.tensor(read_boxes(self.files[i], *im.size), dtype=torch.float32).reshape(-1, 4)
        if self.train:  # LUCID ölçeği bilinmediği için geniş ölçek aralığı: rastgele kare kırpma
            side = int(random.uniform(0.35, 1.0) * min(im.size))
            x0, y0 = random.randint(0, im.width - side), random.randint(0, im.height - side)
        else:
            side, x0, y0 = min(im.size), 0, 0
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        boxes = boxes[(cx >= x0) & (cx < x0 + side) & (cy >= y0) & (cy < y0 + side)]
        boxes = (boxes - torch.tensor([x0, y0, x0, y0])).clamp(0, side) * (SIZE / side)
        im = im.crop((x0, y0, x0 + side, y0 + side)).resize((SIZE, SIZE), Image.BICUBIC)
        if self.train:
            im = ImageEnhance.Contrast(im).enhance(random.uniform(0.7, 1.4))
            im = ImageEnhance.Brightness(im).enhance(random.uniform(0.7, 1.3))
        x = to_tensor(im).repeat(3, 1, 1)
        if self.train:
            if random.random() < 0.5:
                x, boxes = x.flip(2), torch.stack([SIZE - boxes[:, 2], boxes[:, 1], SIZE - boxes[:, 0], boxes[:, 3]], 1)
            if random.random() < 0.5:
                x, boxes = x.flip(1), torch.stack([boxes[:, 0], SIZE - boxes[:, 3], boxes[:, 2], SIZE - boxes[:, 1]], 1)
        boxes = boxes[((boxes[:, 2] - boxes[:, 0]) >= 4) & ((boxes[:, 3] - boxes[:, 1]) >= 4)]
        return x, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


def build_model():
    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                       min_size=SIZE, max_size=SIZE, box_detections_per_img=300,
                                       trainable_backbone_layers=4)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


def circles(boxes) -> list[tuple[float, float, float]]:
    return [((a + c) / 2, (b + d) / 2, (c - a + d - b) / 4) for a, b, c, d in boxes]


@torch.inference_mode()
def predict(model, images: list[torch.Tensor]):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model([x.cuda() for x in images])
    return [(o["boxes"].float().cpu().tolist(), o["scores"].float().cpu().tolist()) for o in out]


def f1_table(preds, refs) -> dict[float, float]:
    """Güven eşiği -> daire IoU>=0.5 mikro F1."""
    table = {}
    for conf in CONFS:
        tp = n_pred = n_ref = 0
        for (boxes, scores), ref in zip(preds, refs):
            q = circles([b for b, s in zip(boxes, scores) if s >= conf])
            n_pred, n_ref = n_pred + len(q), n_ref + len(ref)
            if q and ref:
                tp += len(q) - len(match_iou(q, ref).unmatched_pred)
        table[conf] = round(2 * tp / max(n_pred + n_ref, 1), 4)
    return table


def evaluate(model, val_files, pilot) -> tuple[float, dict]:
    ds = Craters(val_files, train=False)
    preds, refs = [], []
    for i in range(0, len(ds), BATCH):
        items = [ds[j] for j in range(i, min(i + BATCH, len(ds)))]
        preds += predict(model, [x for x, _ in items])
        refs += [circles(t["boxes"].tolist()) for _, t in items]
    val = f1_table(preds, refs)
    k = SIZE / 224
    p_preds = predict(model, [x for x, _ in pilot])
    p_preds = [([[v / k for v in b] for b in boxes], scores) for boxes, scores in p_preds]
    pil = f1_table(p_preds, [r for _, r in pilot])
    return max(val.values()), {"val": val, "pilot": pil}


def load_pilot():
    recs = json.loads(Path("results/geometry/pilot/oracle.json").read_text())["records"]
    out = []
    for r in recs:
        im = Image.open(f"data/pilot/{r['image_id']}.png").convert("L").resize((SIZE, SIZE), Image.BICUBIC)
        ref = [(c["x"] * 224, c["y"] * 224, c["r"] * 224) for c in r["craters"]]
        out.append((to_tensor(im).repeat(3, 1, 1), ref))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    random.seed(SEED)
    torch.manual_seed(SEED)

    hand = load_list("el_etiketli", "train")
    val = load_list("el_etiketli", "val")
    robbins = load_list("robbins", "train")
    pilot = load_pilot()
    stages = [("on_egitim", robbins + hand * 3, 12, 1e-4), ("ince_ayar", hand * 3, 8, 3e-5)]
    if args.smoke:
        stages = [(n, f[:36], 1, lr) for n, f, _, lr in stages]
        val = val[:12]

    suffix = "_smoke" if args.smoke else ""
    weights = Path(f"data/raw/detector_cnn{suffix}")
    results = Path(f"results/detector_cnn{suffix}")
    weights.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    loaders = [DataLoader(Craters(f, True), BATCH, shuffle=True, num_workers=8, drop_last=True,
                          collate_fn=lambda b: tuple(zip(*b)), persistent_workers=True) for _, f, _, _ in stages]
    plan = [("Hazırlık", 1)] + [(label, len(l) * s[2]) for label, l, s in zip(["Ön eğitim", "İnce ayar"], loaders, stages)]
    history, best = [], -1.0
    with Izlem("Krater dedektörü", plan, log_dizini=f"logs/det{suffix}") as iz:
        iz.asama()
        iz.log("VERI", f"robbins {len(robbins)}, elle {len(hand)}, dogrulama {len(val)}, pilot {len(pilot)}, elenen {len(excluded())}")
        model = build_model().cuda()
        iz.ilerle(1)
        for (name, _, epochs, lr), loader in zip(stages, loaders):
            iz.asama()
            if name == "ince_ayar":
                model.load_state_dict(torch.load(weights / "best.pt", weights_only=True))
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=len(loader) * epochs, pct_start=0.1)
            step = 0
            for epoch in range(epochs):
                model.train()
                t0 = time.time()
                for images, targets in loader:
                    images = [x.cuda(non_blocking=True) for x in images]
                    targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = sum(model(images, targets).values())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    sched.step()
                    step += 1
                    iz.ilerle(step)
                    if step % 10 == 0:
                        iz.bilgi(tur=f"{epoch + 1}/{epochs}", kayip=round(float(loss), 3))
                score, tables = evaluate(model, val, pilot)
                conf = max(tables["pilot"], key=tables["pilot"].get)
                history.append({"stage": name, "epoch": epoch + 1, "val_f1": score, **tables})
                (results / "history.json").write_text(json.dumps(history, indent=1))
                if score > best:
                    best = score
                    torch.save(model.state_dict(), weights / "best.pt")
                    (results / "best.json").write_text(json.dumps(history[-1], indent=1))
                msg = f"{name} tur {epoch + 1}: dogrulama F1 {score:.3f}, pilot F1 {tables['pilot'][conf]:.3f} (esik {conf}), {time.time() - t0:.0f} sn"
                iz.log("SONUC", msg)
                iz.bilgi(dogrulama_F1=score, pilot_F1=tables["pilot"][conf])
                print(msg, flush=True)


if __name__ == "__main__":
    main()
