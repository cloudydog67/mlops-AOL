"""Deployment lokal bertahap: build -> staging -> integration test -> promosi ke produksi / rollback.

Kegunaan
    Mengotomatiskan langkah 14-19 diagram CI/CD pada mesin lokal (tanpa cloud):
    Docker Build, Staging Deployment, Integration Testing (Deployment Gate), Production
    Deployment, atau Stop & Rollback jika gagal. Ini penerapan "controlled rollout"
    dan "rollback" dari Sesi 5.

Input yang dibutuhkan
    Docker berjalan; artifacts/ sudah ada (`dvc repro`); tests/integration; docker-compose.yml.

Output yang dihasilkan
    - Image stroke-api:candidate -> bila lolos menjadi stroke-api:current (yang lama menjadi :previous)
    - Produksi di http://localhost:8000 dan UI di http://localhost:8501
    - Bila gagal: produksi TIDAK diubah, exit code 1, pesan "ROLLBACK"

Cara pakai
    python scripts/deploy_local.py              # deploy penuh
    python scripts/deploy_local.py --rollback   # kembalikan produksi ke image :previous

Signifikansi / manfaat ke depan
    Pembaruan model menjadi aman & berulang: model buruk tidak pernah menggantikan model yang
    sehat, dan pemulihan cukup satu perintah.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request

STAGING_URL = "http://127.0.0.1:8001"


def sh(*cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd))
    return subprocess.run(cmd, check=check)


def image_exists(tag: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0


def wait_healthy(url: str, timeout: int = 60) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def promote() -> None:
    if image_exists("stroke-api:current"):
        sh("docker", "tag", "stroke-api:current", "stroke-api:previous")
    sh("docker", "tag", "stroke-api:candidate", "stroke-api:current")
    sh("docker", "compose", "up", "-d", "--force-recreate", "api", "ui")
    print("PRODUKSI diperbarui: API http://localhost:8000 | UI http://localhost:8501")


def main() -> int:
    ap = argparse.ArgumentParser(description="Deploy lokal dengan staging gate & rollback.")
    ap.add_argument("--rollback", action="store_true")
    args = ap.parse_args()

    if args.rollback:
        if not image_exists("stroke-api:previous"):
            print("Tidak ada image :previous untuk rollback.")
            return 1
        sh("docker", "tag", "stroke-api:previous", "stroke-api:current")
        sh("docker", "compose", "up", "-d", "--force-recreate", "api")
        print("ROLLBACK selesai: produksi memakai image :previous.")
        return 0

    sh("docker", "build", "-t", "stroke-api:candidate", ".")
    sh("docker", "compose", "--profile", "staging", "up", "-d", "--force-recreate", "api-staging")
    ok = wait_healthy(STAGING_URL)
    if ok:
        env_cmd = [sys.executable, "-m", "pytest", "tests/integration", "-v"]
        ok = subprocess.run(env_cmd, env={**__import__("os").environ, "API_URL": STAGING_URL}).returncode == 0
    sh("docker", "compose", "--profile", "staging", "stop", "api-staging", check=False)

    if not ok:
        print("DEPLOYMENT GATE GAGAL -> ROLLBACK: produksi tidak diubah. Perbaiki lalu ulangi.")
        return 1
    promote()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
