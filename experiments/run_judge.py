"""Morfoloji cevaplarını rubrik v1.0 ile açık kaynak hakeme (Qwen3-VL-8B) puanlatır. Kaldığı yerden sürer.

Hakem yalnız LLaVA cevaplarını puanlar. Koşul adını ve model adını görmez.
"""
import json
from pathlib import Path

from PIL import Image

from src.izleme.izlem import Izlem
from src.evaluation.rubric import parse_judge_response
from src.vlm.model_loader import load_model_config
from src.vlm.qwen_backend import QwenVLBackend

DIR = Path("results/metrics/test_v3/judge")
# Plandan sapma: hakem, kanıt verildiği hâlde alanı null bıraktığı için eklenen biçim notu (ölçütler aynı).
FORMAT_NOTE = "\nNot: Bu istekte modele geometrik kanıt VERİLDİ. kanit_tutarliligi alanı null olamaz; 0, 1 ya da 2 yaz."


def main() -> None:
    reqs = [json.loads(l) for l in (DIR / "judge_requests.jsonl").read_text().splitlines() if l.strip()]
    out = DIR / "judge_responses.jsonl"
    done = {json.loads(l)["request_id"] for l in out.read_text().splitlines()} if out.exists() else set()
    with Izlem("Morfoloji hakemi", [("Model yükle", 1), ("Puanla", len(reqs))], log_dizini="logs/judge") as iz:
        iz.asama()
        model = QwenVLBackend(load_model_config("configs/model_qwen.yaml"))
        iz.ilerle(1)
        iz.asama()
        bad = 0
        with open(out, "a") as f:
            for i, r in enumerate(reqs, 1):
                if r["request_id"] not in done:
                    image = Image.open(f"data/images/{r['image_id']}.png")
                    for _ in range(2):
                        text = model.generate(image, r["prompt"] + (FORMAT_NOTE if r["has_evidence"] else ""), max_new_tokens=300)
                        f.write(json.dumps({"request_id": r["request_id"], "response": text}, ensure_ascii=False) + "\n")
                        f.flush()
                        try:
                            parse_judge_response(text, r["has_evidence"])
                            break
                        except ValueError:
                            pass
                    else:
                        bad += 1
                    iz.bilgi(gecersiz=bad)
                iz.ilerle(i)


if __name__ == "__main__":
    main()
