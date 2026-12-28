import io
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.common.reference import ProvenanceItem
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.picture.picture import PictureItem
from docling_core.types.doc.labels import DocItemLabel
from pikepdf import Pdf
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from tests.corpus import CONTAINER

type Box = tuple[float, float, float, float]

RED, BLUE = (220, 30, 30), (30, 60, 220)
WIDTH, HEIGHT = A4
BOTTOMLEFT = CoordOrigin.BOTTOMLEFT
ILLUSTRATION: Box = (100.0, 150.0, 500.0, 450.0)
STORY: Box = (120.0, 170.0, 480.0, 196.0)


def illustration(width: int, height: int) -> Image.Image:
    art = Image.new("RGB", (width, height), RED)
    draw = ImageDraw.Draw(art)
    draw.rectangle((width // 2, 0, width, height), fill=BLUE)
    for step in range(12):
        inset = step * min(width, height) // 30
        draw.rectangle((inset, inset, width - inset, height - inset), outline=(255, 255, 255), width=3)
    return art


def scene(width: int, height: int) -> Image.Image:
    art = Image.new("RGB", (width, height), (120, 180, 230))
    draw = ImageDraw.Draw(art)
    draw.rectangle((0, height * 0.7, width, height), fill=(90, 160, 70))
    draw.ellipse((width * 0.65, height * 0.08, width * 0.85, height * 0.28), fill=(250, 220, 60))
    draw.rectangle((width * 0.2, height * 0.45, width * 0.27, height * 0.75), fill=(110, 70, 40))
    draw.ellipse((width * 0.08, height * 0.2, width * 0.4, height * 0.52), fill=(40, 120, 50))
    draw.ellipse((width * 0.45, height * 0.6, width * 0.6, height * 0.78), fill=(150, 100, 60))
    draw.ellipse((width * 0.48, height * 0.5, width * 0.57, height * 0.62), fill=(150, 100, 60))
    return art


STORY_LINE = "Little Bear found a red balloon in the old oak tree."
CHART_VALUES = (("Jan", 12), ("Feb", 30), ("Mar", 22), ("Apr", 41))


def picture_book_pdf(path: Path) -> Path:
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer, pagesize=A4)
    page.drawImage(ImageReader(scene(1200, 1100)), 40, 160, width=WIDTH - 80, height=HEIGHT - 260)
    page.setFont("Helvetica-Bold", 22)
    page.drawString(80, HEIGHT - 150, STORY_LINE)
    page.setFont("Helvetica", 12)
    page.drawString(80, 130, "Figure 1. Little Bear under the oak tree.")
    page.drawString(80, 100, "The next morning, Little Bear walked to the river to show his friends.")
    page.showPage()
    page.setFont("Helvetica-Bold", 16)
    page.drawString(80, HEIGHT - 80, "Apples sold per month")
    left, base = 120, HEIGHT - 420
    page.line(left, base, left + 360, base)
    page.line(left, base, left, base + 300)
    for index, (month, value) in enumerate(CHART_VALUES):
        page.setFillColorRGB(0.2, 0.4, 0.8)
        page.rect(left + 30 + index * 85, base, 50, value * 6.5, fill=1, stroke=0)
        page.setFillColorRGB(0, 0, 0)
        page.setFont("Helvetica", 11)
        page.drawString(left + 40 + index * 85, base - 16, month)
        page.drawString(left + 45 + index * 85, base + value * 6.5 + 4, str(value))
    for tick in range(0, 50, 10):
        page.drawString(left - 24, base + tick * 6.5 - 4, str(tick))
    page.setFont("Helvetica", 12)
    page.drawString(80, base - 60, "Sales grew fastest in April, when the orchard opened its new stand.")
    page.showPage()
    page.save()
    path.write_bytes(buffer.getvalue())
    return path


def png(image: Image.Image, dpi: int | None = None) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **({} if dpi is None else {"dpi": (dpi, dpi)}))
    return buffer.getvalue()


def illustrated_png() -> bytes:
    page = Image.new("RGB", (round(WIDTH), round(HEIGHT)), (255, 255, 255))
    left, top, right, bottom = (round(edge) for edge in ILLUSTRATION)
    page.paste(illustration(right - left, bottom - top), (left, top))
    return png(page)


def illustrated_pdf(path: Path, *, rotate: int = 0, pages: int = 1) -> Path:
    left, top, right, bottom = ILLUSTRATION
    art = ImageReader(illustration(800, 600))
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer, pagesize=A4)
    for _ in range(pages):
        page.drawImage(art, left, HEIGHT - bottom, width=right - left, height=bottom - top)
        page.setFont("Helvetica-Bold", 18)
        page.drawString(STORY[0], HEIGHT - STORY[3] + 6, "Little Bear found a red balloon.")
        page.showPage()
    page.save()
    with Pdf.open(io.BytesIO(buffer.getvalue())) as pdf:
        for each in pdf.pages:
            each.Rotate = rotate
        pdf.save(path)
    return path


def full_bleed_pdf(path: Path) -> Box:
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer, pagesize=A4)
    page.drawImage(ImageReader(illustration(840, 1188)), 0, 0, width=WIDTH, height=HEIGHT)
    page.setFillColorRGB(1, 1, 1)
    page.rect(40, 30, WIDTH - 80, 40, fill=1, stroke=0)
    page.setFillColorRGB(0, 0, 0)
    page.setFont("Helvetica", 16)
    page.drawString(60, 44, "The next morning, Little Bear walked to the river.")
    page.showPage()
    page.save()
    path.write_bytes(buffer.getvalue())
    return (40.0, HEIGHT - 70.0, WIDTH - 40.0, HEIGHT - 30.0)


_LINE = "The quick brown fox jumps over the lazy dog, again and again."


def text_scan_png(path: Path, *, dpi: int = 200) -> list[Box]:
    scan = Image.new("RGB", (round(WIDTH / 72 * dpi), round(HEIGHT / 72 * dpi)), (250, 248, 240))
    draw = ImageDraw.Draw(scan)
    font = ImageFont.load_default(size=dpi // 5)
    points = 72 / dpi
    boxes: list[Box] = []
    for line in range(24):
        origin = (dpi, dpi + line * dpi // 3)
        left, top, right, bottom = draw.textbbox(origin, _LINE, font=font)
        draw.text(origin, _LINE, fill=0, font=font)
        boxes.append((left * points - 2, top * points - 2, right * points + 2, bottom * points + 2))
    scan.save(path, dpi=(dpi, dpi))
    return boxes


type Item = tuple[str, Box, str]


def parsed_pages(*pages: Sequence[Item]) -> str:
    document = DoclingDocument(name="figures")
    picture: PictureItem | None = None
    for number, items in enumerate(pages, start=1):
        document.add_page(page_no=number, size=Size(width=WIDTH, height=HEIGHT))
        for kind, box, text in items:
            left, top, right, bottom = box
            bounds = BoundingBox(l=left, t=HEIGHT - top, r=right, b=HEIGHT - bottom, coord_origin=BOTTOMLEFT)
            prov = ProvenanceItem(page_no=number, bbox=bounds, charspan=(0, len(text)))
            if kind == "picture":
                picture = document.add_picture(prov=prov)
                if text:
                    caption = document.add_text(
                        label=DocItemLabel.CAPTION, text=text, parent=picture, prov=prov
                    )
                    picture.captions.append(caption.get_ref())
            elif kind == "furniture":
                document.add_picture(prov=prov, content_layer=ContentLayer.FURNITURE)
            elif kind == "inside":
                document.add_text(label=DocItemLabel.TEXT, text=text, parent=picture, prov=prov)
            else:
                document.add_text(label=DocItemLabel.TEXT, text=text, prov=prov)
    return document.model_dump_json()


def parsed_native(*items: tuple[str, str]) -> str:
    document = DoclingDocument(name="figures")
    for kind, text in items:
        if kind == "picture":
            picture = document.add_picture()
            if text:
                caption = document.add_text(label=DocItemLabel.CAPTION, text=text, parent=picture)
                picture.captions.append(caption.get_ref())
        else:
            document.add_text(label=DocItemLabel.TEXT, text=text)
    return document.model_dump_json()


def scanned_text_pdf(path: Path, *, rotate: int = 0) -> Path:
    scan = path.with_suffix(".png")
    text_scan_png(scan)
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer, pagesize=A4)
    page.drawImage(str(scan), 0, 0, width=WIDTH, height=HEIGHT)
    page.showPage()
    page.save()
    with Pdf.open(io.BytesIO(buffer.getvalue())) as pdf:
        pdf.pages[0].Rotate = rotate
        pdf.save(path)
    return path


def epub(path: Path, pages: Sequence[str], images: Mapping[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        archive.writestr("META-INF/container.xml", CONTAINER)
        items = "".join(
            f'<item id="p{number}" href="text/page{number}.xhtml" media-type="application/xhtml+xml"/>'
            for number in range(len(pages))
        ) + "".join(
            f'<item id="i{number}" href="{name}" media-type="image/png"/>'
            for number, name in enumerate(images)
        )
        spine = "".join(f'<itemref idref="p{number}"/>' for number in range(len(pages)))
        archive.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            f"<metadata/><manifest>{items}</manifest><spine>{spine}</spine></package>",
        )
        for number, body in enumerate(pages):
            archive.writestr(
                f"OEBPS/text/page{number}.xhtml",
                '<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml">'
                f"<head><title>p{number}</title></head><body>{body}</body></html>",
            )
        for name, data in images.items():
            archive.writestr(f"OEBPS/{name}", data)
    return path


def rewritten(book: Path, path: Path, member: str, change: Callable[[bytes], bytes | None]) -> Path:
    with zipfile.ZipFile(book) as source, zipfile.ZipFile(path, "w") as target:
        for info in source.infolist():
            data = source.read(info)
            kept = change(data) if info.filename == member else data
            if kept is not None:
                target.writestr(info, kept)
    return path
