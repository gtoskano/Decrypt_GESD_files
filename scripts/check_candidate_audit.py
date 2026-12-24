"""Fail closed except for the one documented *test-only* excluded Pillow component.
The original pip-audit JSON is retained for review. Never use this gate for releases.
"""
from pathlib import Path
import json
import sys

record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
deps = record.get("dependencies")
if not isinstance(deps, list):
    raise SystemExit("Unrecognized pip-audit output")
expected = {
    "pillow": "13.0.0", "numpy": "2.2.6", "pyinstaller": "6.16.0",
    "altgraph": "0.17.5", "pefile": "2023.2.7", "pyinstaller-hooks-contrib": "2026.11",
    "pywin32-ctypes": "0.2.3", "setuptools": "84.2.1",
}
seen = {}
for dep in deps:
    name = dep.get("name", "").lower().replace("_", "-")
    if name not in expected or dep.get("version") != expected[name] or not isinstance(dep.get("vulns"), list):
        raise SystemExit(f"Dependency audit incomplete/unexpected: {name}")
    seen[name] = dep["version"]
    for vuln in dep["vulns"]:
        ids = {vuln.get("id"), *vuln.get("aliases", [])}
        if name != "pillow" or not ({"CVE-2026-137940", "GHSA-rr9w-vmjp-9cg9"} & ids):
            raise SystemExit(f"Blocking advisory: {name}: {vuln.get('id')}")
        print("TEST-ONLY documented advisory:", vuln.get("id"), "— both vulnerable modules MUST be absent in the frozen archive and runtime.")
if seen != expected:
    raise SystemExit("Audit did not cover every pinned dependency")
print("Dependency gate passed for isolated mitigated candidate ONLY.")
