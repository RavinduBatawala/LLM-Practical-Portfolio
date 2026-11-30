"""
Export every chart/image saved in a Jupyter notebook's outputs as PNG files.

Usage:
    python scripts/export_figures.py <notebook.ipynb> <output_folder>

Each image is named after the nearest markdown heading above it, e.g.
    fig_03_task-7-monitor-training.png
so the files can be linked from the lab README as evidence.
"""
import base64
import json
import re
import sys
from pathlib import Path


def slugify(text, max_len=40):
    text = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return text[:max_len].rstrip("-") or "figure"


def main(notebook_path, output_dir):
    nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    heading = "notebook"
    count = 0
    for cell in nb["cells"]:
        source = "".join(cell.get("source", []))
        if cell["cell_type"] == "markdown":
            # Remember the most recent heading (lines starting with #)
            for line in source.splitlines():
                if line.lstrip().startswith("#"):
                    heading = line.lstrip("# ").strip()
            continue

        for output in cell.get("outputs", []):
            png = output.get("data", {}).get("image/png")
            if not png:
                continue
            count += 1
            name = f"fig_{count:02d}_{slugify(heading)}.png"
            data = "".join(png) if isinstance(png, list) else png
            (out / name).write_bytes(base64.b64decode(data))
            print(f"Saved {out / name}")

    print(f"\n{count} figure(s) exported to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python scripts/export_figures.py <notebook.ipynb> <output_folder>")
    main(sys.argv[1], sys.argv[2])