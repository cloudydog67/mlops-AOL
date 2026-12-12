"""Quality Gate: memutuskan apakah model hasil training boleh lanjut ke Model Registry.

Kegunaan
    Gerbang otomatis pada pipeline CI/CD (langkah 11). Jika metrik tidak memenuhi
    ambang, program keluar dengan kode 1 sehingga GitHub Actions menandai job
    GAGAL dan model ditolak (jalur "Reject Model", langkah 12).
    Sesuai Sesi 5: "A pipeline should not blindly continue. If an important check fails,
    the release stops."

Input yang dibutuhkan
    - reports/metrics.json  (dibuat oleh src/train.py)
    - params/gate.yaml      (ambang batas)
    - reports/registry.json (opsional; berisi champion saat ini untuk cek regresi)

Output yang dihasilkan
    - reports/gate_result.json  (status PASSED/FAILED + detail tiap pengecekan)
    - Kode keluar 0 (lolos) atau 1 (gagal)

Cara pakai
    python -m src.quality_gate
    python -m src.quality_gate --metrics reports/metrics.json --params params/gate.yaml

Signifikansi / manfaat ke depan
    Mencegah model buruk (mis. recall turun setelah retraining) masuk produksi,
    dan menjadi bukti tertulis (gate_result.json) untuk audit & slide Evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def evaluate_gate(metrics: dict, params: dict, champion: dict | None = None) -> dict:
    """Fungsi murni (mudah dites): kembalikan dict hasil gate."""
    checks = []
    for key, minimum in params.get("absolute", {}).items():
        value = metrics.get(key)
        ok = value is not None and float(value) >= float(minimum)
        checks.append({"check": key, "value": value, "rule": f">= {minimum}", "passed": bool(ok)})

    reg = params.get("regression")
    if reg and champion:
        metric = reg["metric"]
        old = champion.get("metrics", {}).get(metric)
        new = metrics.get(metric)
        if old is not None and new is not None:
            floor = float(old) - float(reg["tolerance"])
            checks.append(
                {
                    "check": f"no_regression_vs_champion:{metric}",
                    "value": new,
                    "rule": f">= {floor:.4f} (champion {old:.4f} - toleransi {reg['tolerance']})",
                    "passed": bool(float(new) >= floor),
                }
            )
    passed = all(c["passed"] for c in checks) and len(checks) > 0
    return {"status": "PASSED" if passed else "FAILED", "checks": checks}


def _load_champion(registry_path: Path) -> dict | None:
    if not registry_path.exists():
        return None
    try:
        return json.loads(registry_path.read_text(encoding="utf-8")).get("champion")
    except json.JSONDecodeError:
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Quality gate untuk model stroke.")
    p.add_argument("--metrics", type=Path, default=Path("reports/metrics.json"))
    p.add_argument("--params", type=Path, default=Path("params/gate.yaml"))
    p.add_argument("--registry", type=Path, default=Path("reports/registry.json"))
    p.add_argument("--out", type=Path, default=Path("reports/gate_result.json"))
    args = p.parse_args(argv)

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    params = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    result = evaluate_gate(metrics, params, _load_champion(args.registry))
    result["model"] = metrics.get("best_model")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"QUALITY GATE: {result['status']}  (model: {result['model']})")
    for c in result["checks"]:
        mark = "OK  " if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['check']:<42} nilai={c['value']}  aturan {c['rule']}")
    return 0 if result["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
