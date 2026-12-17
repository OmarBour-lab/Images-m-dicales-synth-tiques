"""Vérifie le statut d'un bloc Kaggle ; s'il est terminé, télécharge sa sortie dans kaggle_out/<bloc>/
puis range les résultats dans results/ et runs/ (scripts/import_kaggle_results.py).

Usage : .venv\\Scripts\\python scripts/kaggle_fetch.py <bloc>
"""
import argparse
import subprocess
import sys

from import_kaggle_results import import_results
from kaggle_push_code import KAGGLE, ROOT, load_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block")
    block = parser.parse_args().block
    cfg = load_cfg()
    kernel = f"{cfg['username']}/{cfg['kernel_prefix']}-{block.replace('_', '-')}"
    status = subprocess.run([KAGGLE, "kernels", "status", kernel], capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = (status.stdout + status.stderr).strip()
    print(text)
    if "complete" not in text.lower():
        sys.exit(0 if any(s in text.lower() for s in ("running", "queued")) else 1)
    out = ROOT / "kaggle_out" / block
    out.mkdir(parents=True, exist_ok=True)
    res = subprocess.run([KAGGLE, "kernels", "output", kernel, "-p", str(out)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(res.stdout.strip()[-2000:], res.stderr.strip(), sep="\n")
    if res.returncode != 0:
        sys.exit(res.returncode)
    import_results(out)


if __name__ == "__main__":
    main()
