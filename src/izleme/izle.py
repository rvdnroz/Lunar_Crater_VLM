#!/usr/bin/env python3
"""izle.py - Terminal İzleme Paneli v0.5 (macOS Terminal, Ubuntu, VS Code terminali).

Kullanım:  python izle.py [log_dizini] [--aralik 10] [--esik 60] [--log 6] [--cikti 4]
--log = olay günlüğü satırı, --cikti = logs/stdout.log (kodun kendi çıktısı) satırı
Her aşamanın kendi çubuğu vardır. Pipeline betikler arasında panel kapanmaz.
Renk kapatmak için: NO_COLOR=1. Sadece standart kütüphane, 16 renkli ANSI.
"""
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

RENK = (sys.stdout.isatty() and "NO_COLOR" not in os.environ) or bool(os.environ.get("FORCE_COLOR"))
KOD = {"g": "32", "b": "34", "r": "31", "a": "33", "d": "90", "w": "97", "k": "1"}


def c(metin, renk):
    return f"\033[{KOD[renk]}m{metin}\033[0m" if RENK else metin


def sure(s):
    s = int(max(s, 0))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def cubuk(oran, genislik, renk, yuzde=True):
    oran = min(max(oran, 0.0), 1.0)
    dolu = int(round(oran * genislik))
    s = c("█" * dolu, renk) + c("░" * (genislik - dolu), "d")
    return s + " " + c(f"%{oran * 100:5.1f}", "w") if yuzde else s


def canli_mi(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def son_satirlar(yol, n, genislik):
    try:
        satirlar = Path(yol).read_text(encoding="utf-8").splitlines()[-n:]
    except OSError:
        return []
    return [s[:genislik] for s in satirlar]


def kuyruk(yol, n, genislik):
    """Dosyanın son n satırı. tqdm gibi satır başı (CR) ile güncellenen satırların son halini alır."""
    try:
        with open(yol, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8192))
            ham = f.read().decode("utf-8", "ignore")
    except OSError:
        return None
    sat = []
    for s in ham.split("\n"):
        parcalar = [p for p in s.split("\r") if p.strip()]
        if parcalar:
            sat.append(re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", parcalar[-1]).strip()[:genislik])
    return sat[-n:]


def asama_orani(a):
    if a["durum"] == "ok":
        return 1.0
    return a["i"] / a["toplam"] if a["toplam"] > 0 else 0.0


def genel_oran(d):
    if d["durum"] == "DONE":
        return 1.0
    asm = d["asamalar"]
    # adım ağırlıklı; adım sayısı bilinmeyen aşama 1 adım sayılır
    w = [a["toplam"] if a["toplam"] > 0 else 1 for a in asm]
    return sum(asama_orani(a) * x for a, x in zip(asm, w)) / sum(w)


def ciz(dizin, esik=60, log_n=6, cikti_n=4):
    w = min(shutil.get_terminal_size((80, 24)).columns, 92)
    yol = Path(dizin) / "status.json"
    if not yol.exists():
        return [c("Henüz status.json yok. Kod başlayınca panel kendiliğinden dolacak.", "a")], "yok", None
    try:
        d = json.loads(yol.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [c("status.json okunamadı, bir sonraki yenilemede tekrar denenecek.", "a")], "yok", None

    simdi = time.time()
    asm, n, no = d["asamalar"], len(d["asamalar"]), d["asama_no"]
    final = d["durum"] in ("DONE", "FAIL")
    gecen = (d["guncelleme"] if final else simdi) - d["baslangic"]
    genel = genel_oran(d)

    stale = d["durum"] == "RUNNING" and simdi - d["guncelleme"] > esik
    olu = d["durum"] == "RUNNING" and not canli_mi(d["pid"])
    renk = {"RUNNING": "b", "ARA": "a", "DONE": "g", "FAIL": "r"}[d["durum"]]
    if stale:
        renk = "a"
    if olu:
        renk = "r"

    cizgi = c("─" * w, "d")
    ikon = {"RUNNING": c("▶ ÇALIŞIYOR", "b"), "ARA": c("⏸ ADIM ARASI, sonraki betik bekleniyor", "a"),
            "DONE": c("✔ BİTTİ", "g"), "FAIL": c("✖ HATA", "r")}[d["durum"]]
    cikti = [cizgi, f" {c(d['ad'], 'k')}   {ikon}   {c('PID ' + str(d['pid']), 'd')}", cizgi,
             f" Genel   {cubuk(genel, max(w - 22, 10), renk)}", ""]

    # aşama satırları (her aşamanın kendi çubuğu)
    nw = min(max(len(a["ad"]) for a in asm), 22)
    mw = max(8, min(18, w - (2 + 1 + 1 + 7 + nw + 1 + 1 + 7 + 2 + 11 + 2 + 8)))
    bas, son = 0, n
    if n > 8:
        bas, son = max(0, no - 2), min(n, max(no, 0) + 4)
    if bas > 0:
        cikti.append(c(f"  … {bas} aşama bitti", "d"))
    for k in range(bas, son):
        a = asm[k]
        ik, kr = {"ok": ("✔", "g"), "run": ("▶", renk), "err": ("✖", "r"), "wait": ("·", "d")}[a["durum"]]
        sag = ""
        if a["toplam"] > 0:
            sag += f"({a['i']}/{a['toplam']})"
        if a["bas"]:
            sag += "  " + sure((a["bit"] or simdi) - a["bas"])
        ad = (a["ad"][:nw]).ljust(nw)
        sira = f"{k + 1}/{n}".ljust(5)
        cikti.append(f"  {c(ik, kr)} {sira} {ad} {cubuk(asama_orani(a), mw, kr)}  {c(sag, 'd')}")
    if son < n:
        cikti.append(c(f"  … {n - son} aşama sırada", "d"))
    cikti.append("")

    zaman = f" Geçen {sure(gecen)}"
    if 0 < genel < 1 and genel > 0.02 and d["durum"] == "RUNNING":
        zaman += f"   Genel ETA ~{sure(gecen / genel * (1 - genel))}"
    if 0 <= no < n and asm[no]["durum"] == "run" and asm[no]["toplam"] > 0 and asm[no]["i"] > 0:
        a = asm[no]
        gec = simdi - a["bas"]
        zaman += f"   Hız {a['i'] / gec:.2f}/sn" if gec > 0 else ""
    cikti.append(zaman)
    calisan = asm[no] if 0 <= no < n and asm[no]["durum"] == "run" else None
    if d["durum"] == "RUNNING":
        satir = f" Son güncelleme {sure(simdi - d['guncelleme'])} önce"
        if calisan and calisan["toplam"] > 0:
            ilerleme_yasi = simdi - (calisan.get("son") or calisan["bas"] or simdi)
            satir += f"   Son adım artışı {sure(ilerleme_yasi)} önce"
        cikti.append(c(satir, "d"))
    if d["bilgi"]:
        cikti.append(" " + c("   ".join(f"{k}={v}" for k, v in d["bilgi"].items()), "d"))

    if olu:
        cikti.append(c(" ✖ UYARI: süreç yok (PID bulunamadı). Kod ölmüş olabilir.", "r"))
    elif stale:
        cikti.append(c(f" ⚠ UYARI: {sure(simdi - d['guncelleme'])} süredir güncelleme yok. Takılmış olabilir.", "a"))
    elif calisan and calisan["toplam"] > 0 and simdi - (calisan.get("son") or calisan["bas"] or simdi) > esik:
        cikti.append(c(f" ⚠ UYARI: {sure(simdi - (calisan.get('son') or calisan['bas']))} süredir adım artmadı. "
                       "Süreç canlı, uzun bir adım olabilir.", "a"))
    if d["hata"]:
        cikti.append(c(f" ✖ {d['hata']}", "r"))

    cikti.append(cizgi)
    cikti.append(c(" olay günlüğü (run.log)", "k"))
    for s in son_satirlar(Path(dizin) / "run.log", log_n, w - 2):
        r = "r" if "[FAIL]" in s else "a" if "[UYARI]" in s else "d"
        cikti.append(" " + c(s, r))
    cikti.append(cizgi)
    out = kuyruk(Path(dizin) / "stdout.log", cikti_n, w - 2) if cikti_n else None
    if out is not None:
        cikti.append(c(" kodun çıktısı (stdout.log)", "k"))
        cikti += [" " + c(s, "d") for s in out] or [c(" (henüz çıktı yok)", "d")]
        cikti.append(cizgi)
    return cikti, d["durum"], d["baslangic"]


def main():
    args = sys.argv[1:]
    secenek = {"--aralik": 10, "--esik": 60, "--log": 6, "--cikti": 4}
    for ad in secenek:
        if ad in args:
            k = args.index(ad)
            secenek[ad] = int(args[k + 1])
            del args[k:k + 2]
    dizin = args[0] if args else "logs"
    aralik, esik = secenek["--aralik"], secenek["--esik"]
    ilk_bas = gordu_aktif = None
    sys.stdout.write("\033[?25l\033[2J")
    try:
        while True:
            satirlar, durum, bas = ciz(dizin, esik, secenek["--log"], secenek["--cikti"])
            final = durum in ("DONE", "FAIL")
            if bas is not None:
                if ilk_bas is None:
                    ilk_bas = bas
                if bas != ilk_bas:  # yeni bir koşu başladı
                    ilk_bas, gordu_aktif = bas, None
                if not final:
                    gordu_aktif = True
            not_ = f" (her {aralik} sn yenilenir, çıkmak için Ctrl+C)"
            if final and not gordu_aktif:
                not_ = " (bu bitmiş eski bir koşu; yeni koşu bekleniyor, çıkmak için Ctrl+C)"
            satirlar.append(c(not_, "d"))
            sys.stdout.write("\033[H" + "".join(s + "\033[K\n" for s in satirlar) + "\033[J")
            sys.stdout.flush()
            if final and gordu_aktif:
                break
            time.sleep(aralik)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
