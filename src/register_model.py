"""Model Registry (MLflow): daftarkan model lolos gate sebagai versi baru & atur alias.

Kegunaan
    Memberi setiap model nomor versi (v1, v2, ...) beserta jejak: metrik, versi dataset
    (hash DVC), commit Git, threshold. Alias `champion` = model yang dipakai produksi,
    `previous` = champion sebelumnya (untuk rollback), `challenger` = kandidat baru
    (Sesi 3: registry, versioning, promote & rollback; Sesi 5: traceability).

Input yang dibutuhkan
    artifacts/model.joblib, artifacts/preprocessor.joblib, artifacts/model_meta.json,
    reports/metrics.json, dvc.lock (untuk hash dataset). Jalankan SETELAH quality gate lolos.

Output yang dihasilkan
    - Versi baru "stroke-risk-model" di MLflow Registry (mlflow.db lokal)
    - reports/registry.json : riwayat versi (di-commit ke Git agar terlihat di repo)

Cara pakai
    python -m src.register_model --promote          # daftarkan + jadikan champion
    python -m src.register_model                    # hanya daftarkan sebagai challenger
    python -m src.register_model --promote-challenger  # jadikan challenger terbaru champion (dipakai Jenkins
                                                    # SETELAH staging lolos)
    python -m src.register_model --rollback         # kembalikan champion ke versi `previous`
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # lihat di http://127.0.0.1:5000

Signifikansi / manfaat ke depan
    Bisa menjawab "model mana yang jalan di produksi, dilatih dengan data apa,
    dan bagaimana kembali ke versi sebelumnya" - kebutuhan audit di bidang kesehatan.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.pipeline import Pipeline

import src.features  # noqa: F401

MODEL_NAME = "stroke-risk-model"


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _dataset_md5(lock_path: Path = Path("dvc.lock")) -> str:
    """Ambil md5 dataset mentah dari dvc.lock (jejak versi data)."""
    if not lock_path.exists():
        return "unknown"
    try:
        import yaml

        lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
        for dep in lock["stages"]["preprocess"]["deps"]:
            if dep["path"].endswith("healthcare-dataset-stroke-data.csv"):
                return dep["md5"]
    except Exception:
        pass
    return "unknown"


def _set_alias_safe(client, alias: str, version) -> bool:
    """Pasang alias; jika versi tidak ada di database MLflow ini (mis. registry.json berasal
    dari mesin lain), lewati dengan peringatan alih-alih menggagalkan seluruh pipeline."""
    try:
        client.set_registered_model_alias(MODEL_NAME, alias, str(version))
        return True
    except MlflowException as e:
        print(f"PERINGATAN: alias '{alias}' untuk v{version} dilewati ({e.message})")
        return False


def _load_registry_file(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"model_name": MODEL_NAME, "versions": [], "champion": None}


def register(promote: bool, tracking_uri: str, artifacts_dir: Path, reports_dir: Path) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("stroke-prediction")
    client = MlflowClient()

    meta = json.loads((artifacts_dir / "model_meta.json").read_text(encoding="utf-8"))
    metrics = json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8"))
    preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
    model = joblib.load(artifacts_dir / "model.joblib")
    full = Pipeline([("preprocessor", preprocessor), ("model", model)])

    data_md5, sha = _dataset_md5(), _git_sha()
    with mlflow.start_run(run_name=f"register-{meta['model_name']}"):
        mlflow.log_params({"model_name": meta["model_name"], "threshold": meta["decision_threshold"],
                           "dataset_md5": data_md5, "git_sha": sha})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
        info = mlflow.sklearn.log_model(
            full, name="model", registered_model_name=MODEL_NAME,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,  # pipeline memuat kelas kustom src.features
        )
        for f in (artifacts_dir / "model_meta.json", reports_dir / "metrics.json"):
            mlflow.log_artifact(str(f))

    version = int(info.registered_model_version)
    for k, v in {"dataset_md5": data_md5, "git_sha": sha, "threshold": str(meta["decision_threshold"])}.items():
        client.set_model_version_tag(MODEL_NAME, str(version), k, v)
    client.set_registered_model_alias(MODEL_NAME, "challenger", str(version))

    reg_path = reports_dir / "registry.json"
    reg = _load_registry_file(reg_path)
    entry = {
        "version": version,
        "model": meta["model_name"],
        "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_md5": data_md5,
        "git_sha": sha,
        "threshold": meta["decision_threshold"],
        "metrics": metrics,
        "alias": "challenger",
    }
    if promote:
        old = reg.get("champion")
        if old:
            _set_alias_safe(client, "previous", old["version"])
            for v in reg["versions"]:
                if v["version"] == old["version"]:
                    v["alias"] = "previous"
        client.set_registered_model_alias(MODEL_NAME, "champion", str(version))
        entry["alias"] = "champion"
        reg["champion"] = entry
    reg["versions"].append(entry)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return entry


def _alias_version(client, alias: str):
    """Nomor versi yang memegang alias di MLflow (sumber kebenaran), atau None."""
    try:
        return int(client.get_model_version_by_alias(MODEL_NAME, alias).version)
    except MlflowException:
        return None


def _entry_for(reg: dict, version: int) -> dict:
    """Entri registry.json untuk versi itu (yang terbaru); jika belum ada, entri minimal."""
    found = [v for v in reg["versions"] if v.get("version") == version]
    if found:
        return found[-1]
    entry = {"version": version, "alias": "champion"}
    reg["versions"].append(entry)
    return entry


def activate(tracking_uri: str, reports_dir: Path, version: int | None, source_alias: str | None) -> dict:
    """Jadikan `version` (atau versi yang memegang `source_alias`) sebagai champion.

    Champion lama otomatis menjadi `previous` (jadi rollback bisa dibalik). Alias di MLflow adalah
    sumber kebenaran; registry.json (dibaca API/UI) diselaraskan darinya.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    if version is None:
        version = _alias_version(client, source_alias)
        if version is None:
            raise SystemExit(f"Tidak ada versi dengan alias '{source_alias}'.")
    old = _alias_version(client, "champion")
    client.set_registered_model_alias(MODEL_NAME, "champion", str(version))
    if old is not None and old != version:
        client.set_registered_model_alias(MODEL_NAME, "previous", str(old))

    reg_path = reports_dir / "registry.json"
    reg = _load_registry_file(reg_path)
    entry = _entry_for(reg, version)
    for v in reg["versions"]:
        if v.get("alias") in ("champion", "rolled_back"):
            v["alias"] = "previous" if v.get("version") == old else "retired"
    entry["alias"] = "champion"
    if old is not None and old != version:
        _entry_for(reg, old)["alias"] = "previous"
    reg["champion"] = entry
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return entry


def promote_challenger(tracking_uri: str, reports_dir: Path) -> dict:
    """Jadikan versi challenger (alias MLflow) sebagai champion (champion lama -> previous)."""
    return activate(tracking_uri, reports_dir, None, "challenger")


def rollback(tracking_uri: str, reports_dir: Path) -> dict:
    """Champion <- versi `previous` (MLflow); champion lama menjadi `previous`, jadi bisa dibalik."""
    return activate(tracking_uri, reports_dir, None, "previous")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Registrasi model ke MLflow Model Registry.")
    p.add_argument("--promote", action="store_true", help="Jadikan champion (produksi).")
    p.add_argument("--promote-challenger", action="store_true", help="Promosikan challenger terbaru ke champion.")
    p.add_argument("--rollback", action="store_true", help="Kembalikan champion ke versi previous (bisa dibalik).")
    p.add_argument("--set-champion", type=int, metavar="N", help="Jadikan versi N sebagai champion.")
    p.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    a = p.parse_args(argv)

    if a.promote_challenger:
        c = promote_challenger(a.tracking_uri, a.reports)
        print(f"PROMOSI: champion sekarang v{c['version']}")
        return 0
    if a.set_champion is not None:
        c = activate(a.tracking_uri, a.reports, a.set_champion, None)
        print(f"CHAMPION: sekarang v{c['version']}")
        return 0
    if a.rollback:
        prev = rollback(a.tracking_uri, a.reports)
        print(f"ROLLBACK: champion sekarang v{prev['version']}")
        return 0
    e = register(a.promote, a.tracking_uri, a.artifacts, a.reports)
    print(f"Terdaftar: {MODEL_NAME} v{e['version']} (alias={e['alias']}, data={e['dataset_md5'][:8]}, git={e['git_sha']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
