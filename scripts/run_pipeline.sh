#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=== [1/4] Running pytest test suite ==="
python -m pytest -v

echo "=== [2/4] Running analysis from data/processed ==="
echo "=== [3/4] Generating figures into reports/figures ==="
python - <<EOF
import sys
from pathlib import Path

PROJECT_ROOT = Path("${PROJECT_ROOT}").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import FIGURES_DIR, PROCESSED_DIR
from src.analysis import run_full_analysis
from src.visualization import generate_all_figures

out_dir = Path(FIGURES_DIR)
out_dir.mkdir(parents=True, exist_ok=True)

results = run_full_analysis(data_dir=PROCESSED_DIR)
saved = generate_all_figures(results, figures_dir=out_dir)

print("Market concentration:", results.get("market_concentration"))
print(f"Generated {len(saved)} figures in {out_dir}:")
for name, path in saved.items():
    p = Path(path)
    size = p.stat().st_size if p.exists() else 0
    print(f"  - {name}: {p} ({size} bytes)")
EOF

echo "=== [4/4] Generating PDF report (if available) ==="
if [ -f "src/report.py" ]; then
  python - <<EOF
import sys
from pathlib import Path

PROJECT_ROOT = Path("${PROJECT_ROOT}").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import FIGURES_DIR, PROCESSED_DIR, REPORT_PDF_PATH
from src.analysis import run_full_analysis
from src.report import build_pdf_report
from src.visualization import generate_all_figures

results = run_full_analysis(data_dir=PROCESSED_DIR)
figures = generate_all_figures(results, figures_dir=FIGURES_DIR)
pdf_path = build_pdf_report(results=results, figures=figures, output_path=REPORT_PDF_PATH)
print(f"PDF report generated at: {pdf_path}")
EOF
else
  echo "Skipping PDF step: src/report.py not created yet."
fi

echo "=== Pipeline finished successfully ==="