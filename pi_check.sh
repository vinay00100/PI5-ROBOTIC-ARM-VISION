#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYLIBS="${ROOT}/yolo26n-tools/pylibs"
export PYTHONPATH="${PYLIBS}:${ROOT}/src:${ROOT}/pi_arm_vision/src:${ROOT}/yolo26n-tools/src:${PYTHONPATH:-}"

echo "=== 1. Python & Package Check ==="
python3 - <<'PY'
import importlib
for mod in ("cv2", "numpy", "onnxruntime", "serial", "PIL", "yaml", "arm_train", "tools_det", "pi_arm_vision"):
    m = importlib.import_module(mod)
    ver = getattr(m, "__version__", "ok")
    print(f"  [OK] {mod} ({ver})")
PY

echo "=== 2. Devices & armpi-web Status ==="
ls -l /dev/video* /dev/ttyUSB* /dev/ttyAMA* 2>/dev/null || true
python3 - <<'PY'
import urllib.request
try:
    with urllib.request.urlopen("http://127.0.0.1:8080/api/status", timeout=1.0) as r:
        print("  [OK] armpi-web (8080):", r.status)
except Exception as exc:
    print("  [INFO] armpi-web (8080) not reachable:", exc)
PY

echo "=== 3. Offline Test Suites ==="
(cd "${ROOT}" && python3 -m pytest -v tests)
(cd "${ROOT}/pi_arm_vision" && python3 -m pytest -v tests)
(cd "${ROOT}/yolo26n-tools" && python3 -m pytest -v tests/test_stream.py tests/test_yolo26n_pipeline.py)
