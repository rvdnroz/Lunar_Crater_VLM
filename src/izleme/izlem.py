"""izlem.py - Terminal İzleme Standardı v0.5 (sadece standart kütüphane).

Pipeline destekler: her aşamanın kendi çubuğu vardır.
Tek betikte:   with Izlem("Ad", [("Veri", 100), ("Eğit", 500), "Rapor"]) as iz: ...
Çok betikte:   her betikte Izlem("Ad", ASAMALAR, devam=True). Panel betikler arasında kapanmaz.
Aşama tanımı:  "Ad" (adım sayısı bilinmiyor) veya ("Ad", toplam_adım).
"""
import json
import os
import time
import traceback
from pathlib import Path


class Izlem:
    def __init__(self, ad, asamalar, log_dizini="logs", yazma_araligi=1.0, devam=False, log_yuzde=10):
        self.dizin = Path(log_dizini)
        self.dizin.mkdir(parents=True, exist_ok=True)
        self.durum_yolu = self.dizin / "status.json"
        self.log_yolu = self.dizin / "run.log"
        self.aralik = yazma_araligi
        self.devam = devam
        self.log_yuzde = log_yuzde  # her %N'de bir ILERLEME satırı yazar (0 = kapalı)
        self._son_yazma = 0.0

        if devam and self._devam_et(ad):
            return

        if self.log_yolu.exists() and self.log_yolu.stat().st_size > 0:
            eski = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.log_yolu.stat().st_mtime))
            self.log_yolu.rename(self.dizin / f"run_{eski}.log")  # önceki koşuyu arşivle
        simdi = time.time()
        self.d = {
            "ad": ad, "pid": os.getpid(), "durum": "RUNNING",
            "baslangic": simdi, "guncelleme": simdi, "asama_no": -1,
            "asamalar": [self._yeni(a) for a in asamalar],
            "bilgi": {}, "hata": None,
        }
        self.log("BASLADI", ad)
        self._yaz(zorla=True)

    @staticmethod
    def _yeni(a):
        ad, toplam = (a, 0) if isinstance(a, str) else (a[0], int(a[1]))
        return {"ad": ad, "toplam": toplam, "i": 0, "durum": "wait", "bas": None, "bit": None,
                "son": None, "dilim": 0, "tasti": False}

    def _devam_et(self, ad):
        try:
            eski = json.loads(self.durum_yolu.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if eski.get("ad") != ad or eski.get("durum") not in ("RUNNING", "ARA"):
            return False
        self.d = eski
        self.d.update(durum="RUNNING", pid=os.getpid(), hata=None)
        self.log("DEVAM", f"yeni betik, PID {os.getpid()}")
        self._yaz(zorla=True)
        return True

    @property
    def _a(self):
        return self.d["asamalar"][self.d["asama_no"]]

    # ---- kodda kullanılan komutlar ----
    def asama(self, toplam=None):
        """Sıradaki aşamaya geç (öncekini bitmiş sayar). toplam verilirse tanımı ezer."""
        simdi = time.time()
        if self.d["asama_no"] >= 0:
            self._kapat_asama("ok", simdi)
        self.d["asama_no"] += 1
        if self.d["asama_no"] >= len(self.d["asamalar"]):
            raise IndexError("asama() çağrısı, tanımlı aşama sayısından fazla")
        a = self._a
        a["durum"], a["bas"], a["son"] = "run", simdi, simdi
        if toplam is not None:
            a["toplam"] = toplam
        self.log("ASAMA", f"{self.d['asama_no'] + 1}/{len(self.d['asamalar'])} {a['ad']}")
        self._yaz(zorla=True)

    def ilerle(self, i):
        """Aşamada i. adıma gelindi (mutlak değer)."""
        a = self._a
        simdi = time.time()
        if i != a["i"]:
            a["son"] = simdi  # gerçek ilerleme zamanı (nabız bunu değiştirmez)
        a["i"] = i
        if a["toplam"] > 0:
            if i > a["toplam"] and not a["tasti"]:
                a["tasti"] = True
                self.log("UYARI", f"{a['ad']}: adım {i} > toplam {a['toplam']}. Sayım yanlış olabilir.")
            if self.log_yuzde:
                dilim = int(min(i / a["toplam"], 1.0) * 100 // self.log_yuzde)
                if dilim > a["dilim"]:
                    a["dilim"] = dilim
                    gec = max(simdi - (a["bas"] or simdi), 1e-9)
                    self.log("ILERLEME", f"{a['ad']} {i}/{a['toplam']} (%{i / a['toplam'] * 100:.0f}) hız {i / gec:.2f}/sn")
        self._yaz()

    def adim(self, n=1):
        self.ilerle(self._a["i"] + n)

    def nabiz(self):
        """Uzun tek bir işlem sırasında 'çalışıyorum' sinyali (takıldı uyarısını önler)."""
        self._yaz(zorla=True)

    def bilgi(self, **kv):
        """Panelde gösterilecek anahtar-değerler. Örn: iz.bilgi(loss=0.12)"""
        self.d["bilgi"].update(kv)
        self._yaz()

    def log(self, etiket, mesaj=""):
        with open(self.log_yolu, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] [{etiket}] {mesaj}\n")

    def ara(self):
        """Betik bitti ama pipeline sürüyor. Panel kapanmaz, sonraki betiği bekler."""
        if self.d["asama_no"] >= 0:
            self._kapat_asama("ok", time.time())
        self.d["durum"] = "ARA"
        self.log("ARA", "sonraki betik bekleniyor")
        self._yaz(zorla=True)

    def bitir(self):
        if self.d["asama_no"] >= 0:
            self._kapat_asama("ok", time.time())
        self.d["durum"] = "DONE"
        self.log("DONE", f"süre {time.time() - self.d['baslangic']:.0f} sn")
        self._yaz(zorla=True)

    def hata(self, e):
        if self.d["asama_no"] >= 0:
            self._kapat_asama("err", time.time())
        self.d["durum"] = "FAIL"
        self.d["hata"] = f"{type(e).__name__}: {e}"
        self.log("FAIL", self.d["hata"])
        self.log("TRACEBACK", traceback.format_exc().strip().replace("\n", " | "))
        self._yaz(zorla=True)

    # ---- with desteği ----
    def __enter__(self):
        return self

    def __exit__(self, tip, deger, tb):
        if deger is not None:
            self.hata(deger)
        elif self.d["durum"] == "RUNNING":
            kalan = any(a["durum"] == "wait" for a in self.d["asamalar"])
            self.ara() if (self.devam and kalan) else self.bitir()
        return False  # hatayı yutma, terminale de düşsün

    # ---- iç ----
    def _kapat_asama(self, durum, simdi):
        a = self._a
        a["durum"], a["bit"] = durum, simdi
        if durum == "ok" and a["toplam"] > 0:
            if a["i"] < a["toplam"] and a["toplam"] > 1:  # toplam=1: kısa aşama, sayaç şart değil
                self.log("UYARI", f"{a['ad']}: {a['i']}/{a['toplam']} adımda bitti. Sayım yanlış olabilir.")
            a["i"] = a["toplam"]

    def _yaz(self, zorla=False):
        simdi = time.time()
        if not zorla and simdi - self._son_yazma < self.aralik:
            return
        self._son_yazma = simdi
        self.d["guncelleme"] = simdi
        gecici = self.durum_yolu.with_suffix(".tmp")
        gecici.write_text(json.dumps(self.d, ensure_ascii=False), encoding="utf-8")
        os.replace(gecici, self.durum_yolu)  # atomik: izleyici yarım dosya görmez
