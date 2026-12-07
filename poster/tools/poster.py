#!/usr/bin/env python3
"""Look at the poster without opening PowerPoint.

  python3 poster/tools/poster.py list [--all]          shapes by name: position, size (in), text preview
  python3 poster/tools/poster.py render [--dpi 30]     poster.pptx -> build/poster.pdf + build/poster.png
  python3 poster/tools/poster.py zoom X Y W H [--dpi 100]
                                                       a region (inches from the top left) -> build/zoom.png

Rendering uses LibreOffice, so fonts and chart layout can differ slightly from PowerPoint; check the final PDF
exported from PowerPoint before printing.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

POSTER = Path(__file__).resolve().parent.parent
PPTX = POSTER / "poster.pptx"
BUILD = POSTER / "build"


def walk(shapes, depth=0):
    for sh in shapes:
        yield sh, depth
        if sh.shape_type == 6:  # group
            yield from walk(sh.shapes, depth + 1)


def cmd_list(a):
    prs = Presentation(PPTX)
    for sh, depth in walk(prs.slides[0].shapes):
        kind = "group" if sh.shape_type == 6 else ("chart" if getattr(sh, "has_chart", False) and sh.has_chart
                                                   else ("picture" if sh.shape_type == 13 else "shape"))
        txt = ""
        if getattr(sh, "has_text_frame", False) and sh.has_text_frame:
            txt = " ".join(p.text for p in sh.text_frame.paragraphs if p.text).strip()
            if not a.all:
                txt = txt[:70] + ("…" if len(txt) > 70 else "")
        x, y, w, h = (Emu(v).inches for v in (sh.left, sh.top, sh.width, sh.height))
        print(f"{'  ' * depth}{sh.name:<28} {kind:<7} x {x:5.1f} y {y:5.1f} w {w:5.1f} h {h:5.1f}  {txt}")


def soffice():
    for exe in ("soffice", "libreoffice"):
        if subprocess.run(["which", exe], capture_output=True).returncode == 0:
            return exe
    sys.exit("LibreOffice (soffice) not found")


def to_pdf():
    BUILD.mkdir(exist_ok=True)
    subprocess.run([soffice(), "--headless", "--convert-to", "pdf", "--outdir", str(BUILD), str(PPTX)], check=True,
                   capture_output=True)
    pdf = BUILD / "poster.pdf"
    if not pdf.exists():
        sys.exit("LibreOffice produced no PDF (is a LibreOffice window open? close it and retry)")
    return pdf


def cmd_render(a):
    pdf = to_pdf()
    subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", str(a.dpi), str(pdf), str(BUILD / "poster")], check=True)
    print(BUILD / "poster.png")


def cmd_zoom(a):
    pdf = BUILD / "poster.pdf"
    if a.fresh or not pdf.exists() or pdf.stat().st_mtime < PPTX.stat().st_mtime:
        pdf = to_pdf()
    px = lambda v: str(int(round(v * a.dpi)))
    subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", str(a.dpi), "-x", px(a.x), "-y", px(a.y), "-W", px(a.w),
                    "-H", px(a.h), str(pdf), str(BUILD / "zoom")], check=True)
    print(BUILD / "zoom.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--all", action="store_true", help="full text, not a preview")
    p.set_defaults(f=cmd_list)
    p = sub.add_parser("render")
    p.add_argument("--dpi", type=int, default=30)
    p.set_defaults(f=cmd_render)
    p = sub.add_parser("zoom")
    for k in ("x", "y", "w", "h"):
        p.add_argument(k, type=float)
    p.add_argument("--dpi", type=int, default=100)
    p.add_argument("--fresh", action="store_true", help="re-export the PDF first")
    p.set_defaults(f=cmd_zoom)
    a = ap.parse_args()
    a.f(a)
