"""Append-only JSONL checkpoint/resume ve benzersiz örnek anahtarı yönetimi (M22–M23, C07)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

RecordKey = tuple[str, str, str]  # (run_id, image_id, question_type)
OK_STATUSES = frozenset({"ok", "success", "parsed"})


def make_record_key(record: Mapping[str, Any]) -> RecordKey:
    """Benzersiz deney örneği anahtarını döndürür: ``(run_id, image_id, question_type)``."""
    return (
        str(record["run_id"]),
        str(record["image_id"]),
        str(record["question_type"]).strip().lower(),
    )


def compute_config_hash(*items: Any) -> str:
    """Konfigürasyon sözlükleri veya dosyalarından deterministik SHA-256 özeti üretir."""
    h = hashlib.sha256()
    for item in items:
        if isinstance(item, Path):
            h.update(item.read_bytes())
        else:
            payload = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
            h.update(payload.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def get_git_commit() -> str | None:
    """Mevcut Git commit özetini döndürür; Git yoksa ``None`` verir."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


class JSONLCheckpointStore:
    """Kesintiden devam (resume) destekli, üzerine yazmayan (append-only) JSONL kayıt deposu."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records_by_key: dict[RecordKey, list[dict[str, Any]]] = {}
        self._total_rows = 0
        if self.path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        with open(self.path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Bozuk JSONL satırı: {self.path}:{line_no} ({exc})"
                    ) from exc
                key = make_record_key(rec)
                self._records_by_key.setdefault(key, []).append(rec)
                self._total_rows += 1

    @property
    def total_rows(self) -> int:
        return self._total_rows

    def completed_keys(self, *, only_ok: bool = False) -> set[RecordKey]:
        """Kayıtlı benzersiz anahtarları döndürür.

        ``only_ok=True`` verilirse yalnızca son denemesi başarılı (``parse_status='ok'``)
        olan örnekleri tamamlanmış sayar; varsayılan olarak tüm işlenmiş örnekler atlanır.
        """
        if not only_ok:
            return set(self._records_by_key.keys())
        done: set[RecordKey] = set()
        for key, attempts in self._records_by_key.items():
            latest = max(attempts, key=lambda r: int(r.get("attempt", 1)))
            if str(latest.get("parse_status", "")).lower() in OK_STATUSES:
                done.add(key)
        return done

    def latest_record(self, key: RecordKey) -> dict[str, Any] | None:
        attempts = self._records_by_key.get(key)
        if not attempts:
            return None
        return max(attempts, key=lambda r: int(r.get("attempt", 1)))

    def append(self, record: Mapping[str, Any]) -> None:
        """Tek bir deneme kaydını dosyaya ekler ve anında diske yazar (flush + fsync)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec_dict = dict(record)
        key = make_record_key(rec_dict)
        serialized = json.dumps(rec_dict, ensure_ascii=False, allow_nan=False)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(serialized + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._records_by_key.setdefault(key, []).append(rec_dict)
        self._total_rows += 1

    def audit(self, expected_keys: Iterable[RecordKey]) -> dict[str, Any]:
        """Beklenen anahtar kümesine göre eksik, yinelenen ve ayrıştırma hata raporunu üretir."""
        expected_set = set(expected_keys)
        present_set = set(self._records_by_key.keys())
        missing = sorted(expected_set - present_set)
        unexpected = sorted(present_set - expected_set)

        duplicate_attempts: list[tuple[RecordKey, int]] = []
        final_status_counts: Counter[str] = Counter()
        retried_count = 0

        for key, attempts in self._records_by_key.items():
            attempt_nums = [int(a.get("attempt", 1)) for a in attempts]
            for num, cnt in Counter(attempt_nums).items():
                if cnt > 1:
                    duplicate_attempts.append((key, num))
            if len(attempts) > 1:
                retried_count += 1
            latest = max(attempts, key=lambda r: int(r.get("attempt", 1)))
            final_status_counts[str(latest.get("parse_status", "unknown"))] += 1

        n_ok = sum(v for k, v in final_status_counts.items() if k.lower() in OK_STATUSES)
        n_failed = len(present_set) - n_ok
        return {
            "path": str(self.path),
            "expected_unique": len(expected_set),
            "present_unique": len(present_set),
            "total_rows": self._total_rows,
            "missing_count": len(missing),
            "missing_sample": [list(k) for k in missing[:10]],
            "unexpected_count": len(unexpected),
            "duplicate_attempt_count": len(duplicate_attempts),
            "retried_count": retried_count,
            "ok_count": n_ok,
            "failed_count": n_failed,
            "final_status_counts": dict(final_status_counts),
        }
