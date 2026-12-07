#!/usr/bin/env python3

from __future__ import annotations
MODULE_DESCRIPTION = 'Assemble the vector panels into main and supplementary figures.'

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
import fitz
from PIL import Image

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=MODULE_DESCRIPTION)
    parser.add_argument("--panels", required=True, type=Path, help="root containing figures/ and si/")
    parser.add_argument("--output", required=True, type=Path, help="directory for the numbered figure PDFs")
    args = parser.parse_args()
    panels = args.panels.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    layouts = json.loads((ROOT / "figure_layouts.json").read_text())
    main_count = sum(item["source"] == "main.tex" for item in layouts)
    temp = tempfile.TemporaryDirectory(prefix="tides-assemble-", dir=output)
    work = Path(temp.name)
    for folder in ("figures", "si"):
        link = work / folder
        link.symlink_to(panels / folder, target_is_directory=True)
    preamble = r"""\documentclass{article}
\usepackage{a4wide}
\usepackage{graphicx}
\usepackage[percent]{overpic}
\usepackage{subcaption}
\captionsetup{labelsep=period}
\newcommand{\figurelabel}[1]{\vphantom{#1}\smash{\scalebox{1.285}{#1}}}
\DeclareCaptionFormat{largerpanel}{\figurelabel{#1#2#3}}
\renewcommand{\thesubfigure}{\alph{subfigure}}
\usepackage[active,tightpage]{preview}
\setlength\PreviewBorder{90pt}
\pdfminorversion=7
\begin{document}
"""
    bodies = []
    for number, item in enumerate(layouts, 1):
        body = item["body"]

        body = re.sub(r"\\label\{[^}]*\}", "", body)
        bodies += [r"\begin{preview}", r"\begin{minipage}{\textwidth}",
                   r"\captionsetup{type=figure}", r"\setcounter{subfigure}{0}"]
        if item["source"] == "main.tex":
            bodies.append(r"\captionsetup[subfigure]{font=footnotesize,labelfont=bf,justification=centering,singlelinecheck=false,skip=4pt}")
        if number > 1:
            bodies.append(r"\captionsetup[subfigure]{format=largerpanel}")
        bodies += [body, r"\par", r"\end{minipage}", r"\end{preview}"]
    tex = work / "assembled.tex"
    tex.write_text(preamble + "\n".join(bodies) + "\n\\end{document}\n")
    args_pdflatex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                     f"-output-directory={work}", str(tex)]
    with (work / "run.log").open("w") as log:
        subprocess.run(args_pdflatex, cwd=work, check=True, stdout=log)
    with fitz.open(work / "assembled.pdf") as doc:
        if doc.page_count != len(layouts):
            raise RuntimeError(f"Expected {len(layouts)} assembled pages; found {doc.page_count}")
        for index, page in enumerate(doc):
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csRGB)
            gray = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
            bbox = gray.point(lambda value: 255 if value < 248 else 0).getbbox()
            if bbox is None:
                raise RuntimeError(f"Empty assembled figure {index + 1}")
            clip = fitz.Rect(*(value / 2 for value in bbox)) + (-4, -4, 4, 4)
            if not page.rect.contains(clip):
                raise RuntimeError(f"Figure {index + 1} touches assembly bounds")
            with fitz.open() as one:
                # Uniformly scale wide or tall artwork to the submission page limits.
                scale = min(1.0, (179 * 72 / 25.4) / clip.width, (260 * 72 / 25.4) / clip.height)
                target = one.new_page(width=clip.width * scale, height=clip.height * scale)
                target.show_pdf_page(target.rect, doc, index, clip=clip, keep_proportion=False)
                title = f"Figure {index + 1}" if index < main_count else f"Supplementary Figure {index + 1 - main_count}"
                one.set_metadata({"title": title})
                one.save(output / f"Figure_{index + 1:02d}.pdf", garbage=4, deflate=True)
    temp.cleanup()
    print(f"Assembled {len(layouts)} individually numbered vector PDFs in {output}")


if __name__ == "__main__":
    main()
