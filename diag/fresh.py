"""Run each node in its own fresh pytest process; print one line per node."""
import subprocess, sys
from pathlib import Path

nodes = [line.strip() for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
rows = []
for node in nodes:
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=line", node],
                         capture_output=True, text=True)
    tail = [l for l in run.stdout.splitlines() if l.strip()][-1:] or ["(no output)"]
    first_e = next((l for l in run.stdout.splitlines() if l.startswith("E ") or ": AssertionError" in l
                    or "Error:" in l), "")
    rows.append((run.returncode, node, tail[0], first_e[:200]))
    print(f"FRESH exit={run.returncode} {node} :: {tail[0]} :: {first_e[:200]}", flush=True)
print(f"FRESH SUMMARY {sum(1 for r in rows if r[0] == 0)}/{len(rows)} passed in fresh processes")
