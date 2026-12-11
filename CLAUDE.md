# Proje notları (Claude Code için) — Lunar Crater VLM, dal `AI`

Önce `docs/DEVAM_NOTLARI.md` (durum, kurallar) ve `docs/RTX5090_GUIDE.md` (çalıştırma) dosyalarını oku.
Kullanıcıyla Türkçe konuş.

- Çalıştırma: `bash scripts/run_5090.sh [--setup|--check|--smoke-only|--pilot-only|--test-only]` (varsayılan hepsi). Kesilirse aynı komutu tekrar çalıştır (resume).
- Değiştirme: `configs/model.yaml`, `configs/experiments.yaml`, `src/vlm/prompts.py` (v3.0, llava-1.5-13b-hf, 4bit NF4 sabit).
- Dokunma: `results/predictions/{pilot,pilot_v2,test}` ve `results/metrics/{pilot,pilot_v2}` (eski v1/v2 çıktıları).
- Test görüntülerine veya pilot sonuçlarına bakarak prompt/ayar değiştirme. Pilot sonucunu kullanıcıya raporla, test_v3 için kullanıcı onayını bekle (kullanıcı tüm hattı durmadan çalıştır derse gerekmez).
- Tüm 14 koşul aynı GPU'da (RTX 5090) çalışmalı. Colab/T4 kayıtlarını analizde kullanma.
- Bu makinede Colab ve `colabx` araçları kullanılmaz. GPU işini yerel çalıştır.
- Bir görevi bitirince `docs/PROGRESS.md` dosyasına tarih ve kanıt yoluyla işle.
