"""İnsan kalibrasyonu (rubrik §5): 30 cevabı hakem puanları görünmeden puanlamak için tek sayfa."""
import base64
import html
import json
from pathlib import Path

import pandas as pd

DIR = Path("results/metrics/test_v3/judge")
OUT = Path.home() / "Desktop" / "krater_etiketleme" / "hakem_kontrol"
DIMS = [("gorsel_dogruluk", "Görsel doğruluk"), ("kanit_tutarliligi", "Kanıtla tutarlılık"),
        ("uydurmadan_kacinma", "Uydurmadan kaçınma")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reqs = {r["request_id"]: r for r in map(json.loads, (DIR / "judge_requests.jsonl").read_text().splitlines())}
    ids = list(pd.read_csv(DIR / "human_scores_template.csv").request_id)
    cards = []
    for n, rid in enumerate(ids, 1):
        r = reqs[rid]
        body = r["prompt"][r["prompt"].index("Referans özeti:"):]
        data = base64.b64encode(Path(f"data/images/{r['image_id']}.png").read_bytes()).decode()
        selects = " ".join(
            f'<label>{label} <select data-id="{rid}" data-dim="{key}"><option value=""></option><option>0</option>'
            f"<option>1</option><option>2</option></select></label>"
            for key, label in DIMS if key != "kanit_tutarliligi" or r["has_evidence"])
        cards.append(f'<section><h3>{n}/30</h3><img src="data:image/png;base64,{data}">'
                     f"<pre>{html.escape(body)}</pre><p>{selects}</p></section>")
    rubric = html.escape(Path("docs/MORPHOLOGY_RUBRIC.md").read_text().split("## 2. Boyutlar ve puanlar")[1].split("## 3.")[0])
    script = """
const ids = %s;
function save(){
  const dims=['gorsel_dogruluk','kanit_tutarliligi','uydurmadan_kacinma'];
  const rows=[['request_id',...dims].join(',')];
  for(const id of ids){rows.push([id,...dims.map(d=>{const e=document.querySelector(`select[data-id="${id}"][data-dim="${d}"]`);return e?e.value:''})].join(','))}
  const empty=[...document.querySelectorAll('select')].filter(e=>!e.value).length;
  if(empty && !confirm(empty+' alan boş. Yine de indirilsin mi?')) return;
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\\n')],{type:'text/csv'}));a.download='human_scores.csv';a.click();
}""" % json.dumps(ids)
    page = ('<!doctype html><meta charset="utf-8"><title>Hakem kontrolü</title><style>body{font-family:sans-serif;max-width:900px;'
            "margin:auto}img{width:448px;image-rendering:pixelated}pre{white-space:pre-wrap;background:#f3f3f3;padding:8px}"
            "section{border-top:2px solid #999;margin-top:24px}label{margin-right:16px}</style>"
            f"<h1>30 cevabı puanlayın</h1><details><summary>Puanlama rubriği</summary><pre>{rubric}</pre></details>"
            + "".join(cards) + f'<p><button onclick="save()">Puanları indir (human_scores.csv)</button></p><script>{script}</script>')
    (OUT / "puanlama.html").write_text(page, encoding="utf-8")
    print(len(ids), "->", OUT / "puanlama.html")


if __name__ == "__main__":
    main()
