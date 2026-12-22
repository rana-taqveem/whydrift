"""Build the final PDF, optionally refreshing analysis outputs first."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAME = "report_final"


def analysis(module, *args):
    subprocess.run([sys.executable, "-m", "whydrift." + module, *args], cwd=ROOT, check=True)


def refresh():
    for module in ("figures", "extras", "lr_sensitivity", "supplement"):
        analysis("analysis." + module)
    runs = ROOT / "results/extensions/runs"
    base, = runs.glob("s1_M3s_*")
    penalty, = runs.glob("tau_lam0.03__s1_M3s_*")
    analysis("extensions.analyse", runs)
    analysis("extensions.paired")
    analysis("extensions.figures", runs, "--penalty-base", base, "--penalty-runs", penalty)


def build():
    latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", NAME]
    for command in (latex, ["bibtex", NAME], latex, latex):
        subprocess.run(command, cwd=HERE, check=True)
    log = (HERE / (NAME + ".log")).read_text(errors="replace")
    if "undefined references" in log or "undefined citations" in log or "multiply defined" in log:
        raise RuntimeError("Check cross-references in report_final.log")
    print(HERE / (NAME + ".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Regenerate figures and tables from saved metrics")
    if parser.parse_args().refresh:
        refresh()
    build()
