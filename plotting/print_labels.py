"""Apply saved typography adjustments to native Matplotlib PDF text."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import fitz


NUMBER = rb"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
TEXT_MATRIX = re.compile(rb"(?<![.\w+-])((?:" + NUMBER + rb"\s+){6})cm(\s+BT\b)")
TEXT_BLOCK = re.compile(TEXT_MATRIX.pattern + rb"(.*?\bET\b)", re.S)
FONT_SIZE = re.compile(rb"(/[^\s]+\s+)(" + NUMBER + rb")(\s+Tf\b)")
DEFAULT_LAYOUT = Path(__file__).with_name("print_labels.json")


def style_panel(source: Path, destination: Path, labels: list[list[float]]) -> None:
    """Apply [width, height, dx, dy, optional font scale, optional Tz] per text block."""
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination must differ")
    with fitz.open(source) as document:
        page = document[0]
        streams = page.get_contents()
        if len(streams) != 1:
            raise ValueError(f"{source}: expected one Matplotlib content stream")
        xref = streams[0]
        content = document.xref_stream(xref)
        blocks = list(TEXT_BLOCK.finditer(content))
        if len(blocks) != len(labels):
            raise ValueError(f"{source}: found {len(blocks)} labels, layout has {len(labels)}")
        adjustments = iter(labels)

        def transform(match: re.Match[bytes]) -> bytes:
            a, b, c, d, x, y = map(float, match[1].split())
            width, height, dx, dy, *font = next(adjustments)
            matrix = (a * width, b * width, c * height, d * height, x + dx, y + dy)
            text = match[3]
            if font:
                size, horizontal_scale = font
                text = FONT_SIZE.sub(
                    lambda item: item[1] + f"{float(item[2]) * size:.12g}".encode() + item[3], text
                )
                if horizontal_scale != 100:
                    text = f" {horizontal_scale:.12g} Tz ".encode() + text
            return b" ".join(f"{value:.12g}".encode() for value in matrix) + b" cm" + match[2] + text

        document.update_stream(xref, TEXT_BLOCK.sub(transform, content), compress=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        document.save(destination, deflate=True)


def style_layout(source_root: Path, output_root: Path, layout_file: Path = DEFAULT_LAYOUT) -> None:
    """Style all relative PDF paths listed in a JSON layout."""
    layout = json.loads(layout_file.read_text())
    for relative_path, labels in layout.items():
        source = source_root / relative_path
        destination = output_root / relative_path
        style_panel(source, destination, labels)
        print(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path, help="root containing the native PDF paths in the layout")
    parser.add_argument("output_root", type=Path, help="where styled PDFs will be written")
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT, help="JSON path-to-adjustments map")
    args = parser.parse_args()
    style_layout(args.source_root, args.output_root, args.layout)


if __name__ == "__main__":
    main()
