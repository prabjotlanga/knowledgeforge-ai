"""Report every advisory. Fail on new findings, available fixes or skipped packages."""
import json
import sys
from pathlib import Path

BASELINE = {
    ("chromadb", "1.5.9"): {"PYSEC-2026-311", "PYSEC-2026-3813", "PYSEC-2026-3814", "PYSEC-2026-3815"},
    ("orjson", "3.13.0"): {"PYSEC-2026-4403", "PYSEC-2026-4404", "PYSEC-2026-4405", "PYSEC-2026-4406"},
}

packages = json.loads(Path(sys.argv[1]).read_text())["dependencies"]
if not packages:
    raise SystemExit("Empty scan")
print("## Dependency audit\n")
findings = set()
updates = set()
blocked = False
for package in packages:
    if "skip_reason" in package:
        raise SystemExit("Incomplete audit")
    key = package["name"], package["version"]
    for vuln in package["vulns"]:
        issue = vuln["id"]
        fixes = vuln["fix_versions"]
        fail = issue not in BASELINE.get(key, set()) or bool(fixes)
        if fixes:
            updates.add(f"- **{key[0]} {key[1]}** · {issue} · fixed in {', '.join(fixes)}")
        blocked |= fail
        status = "Action required" if fail else "Existing, no published fix"
        findings.add(f"- {key[0]} {key[1]} · {issue} · {status}")
if updates:
    print("### Patches available\n")
    print("\n".join(sorted(updates)))
    print("\nUpdate the lockfile and rerun CI and both retrieval suites.\n")
print(f"{len(findings)} distinct findings\n")
print("\n".join(sorted(findings)))
sys.exit(int(blocked))
