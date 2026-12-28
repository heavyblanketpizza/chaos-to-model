import io
from collections.abc import Callable, Mapping, Sequence
from typing import cast

from pikepdf import Array, Dictionary, Encryption, Name, ObjectStreamMode, Pdf, Stream
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas

HANGUL_FONT = "HYSMyeongJo-Medium"
OWNER_PASSWORD = "owner-secret"  # noqa: S105
_PACKET_ID = "W5M0MpCehiHzreSzNTczkc9d"
_PDFAID = (
    '<rdf:Description rdf:about="" xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/" '
    'pdfaid:part="1" pdfaid:conformance="B"/>'
)


def xmp_packet(descriptions: str) -> str:
    return (
        f'<?xpacket begin="﻿" id="{_PACKET_ID}"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        f'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">{descriptions}</rdf:RDF>'
        '</x:xmpmeta><?xpacket end="w"?>'
    )


def make_pdf(  # noqa: PLR0913
    pages: Sequence[str],
    *,
    info: Mapping[str, str] | None = None,
    xmp: str | None = None,
    xref_stream: bool = False,
    encrypt_owner: bool = False,
    signed: bool = False,
    pdfa: bool = False,
    image_xmp: str | None = None,
) -> bytes:
    with Pdf.open(io.BytesIO(_draw(pages))) as pdf:
        _set_info(pdf, info or {})
        if (packet := _packet(xmp, pdfa=pdfa)) is not None:
            pdf.Root.Metadata = _metadata_stream(pdf, packet)
        if signed:
            pdf.Root.AcroForm = pdf.make_indirect(Dictionary(Fields=Array(), SigFlags=3))
        if image_xmp is not None:
            _add_image(pdf, _packet(image_xmp, pdfa=False) or "")
        out = io.BytesIO()
        pdf.save(
            out,
            compress_streams=False,
            fix_metadata_version=False,
            static_id=True,
            linearize=image_xmp is not None,
            object_stream_mode=ObjectStreamMode.generate if xref_stream else ObjectStreamMode.disable,
            encryption=Encryption(owner=OWNER_PASSWORD, user="") if encrypt_owner else False,
        )
        return out.getvalue()


def turned_pdf(line: str) -> bytes:
    buffer = io.BytesIO()
    document = canvas.Canvas(buffer, pagesize=A4, invariant=1)
    document.setFont("Helvetica", 12)
    document.translate(100, 72)
    document.rotate(90)
    document.drawString(0, 0, line)
    document.showPage()
    document.save()
    with Pdf.open(io.BytesIO(buffer.getvalue())) as pdf:
        pdf.pages[0].Rotate = 90
        out = io.BytesIO()
        pdf.save(out, compress_streams=False, static_id=True)
        return out.getvalue()


def _draw(pages: Sequence[str]) -> bytes:
    if HANGUL_FONT not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(UnicodeCIDFont(HANGUL_FONT))
    buffer = io.BytesIO()
    document = canvas.Canvas(buffer, pagesize=A4, invariant=1)
    for page in pages:
        for index, line in enumerate(page.splitlines()):
            document.setFont("Helvetica" if line.isascii() else HANGUL_FONT, 12)
            document.drawString(72, 780 - 18 * index, line)
        document.showPage()
    document.save()
    return buffer.getvalue()


def _set_info(pdf: Pdf, info: Mapping[str, str]) -> None:
    del pdf.trailer["/Info"]
    if info:
        pdf.trailer.Info = pdf.make_indirect(Dictionary({f"/{key}": value for key, value in info.items()}))


def _packet(xmp: str | None, *, pdfa: bool) -> str | None:
    if xmp is None:
        return xmp_packet(_PDFAID) if pdfa else None
    packet = xmp if xmp.startswith(("<?xpacket", "<x:xmpmeta")) else xmp_packet(xmp)
    if not pdfa:
        return packet
    if "</rdf:RDF>" not in packet:
        raise ValueError("pdfa needs an XMP packet with an rdf:RDF element to add pdfaid to")
    return packet.replace("</rdf:RDF>", f"{_PDFAID}</rdf:RDF>", 1)


def _metadata_stream(pdf: Pdf, packet: str) -> Stream:
    make_stream = cast("Callable[[bytes], Stream]", pdf.make_stream)
    stream = make_stream(packet.encode())
    stream.Type = Name.Metadata
    stream.Subtype = Name.XML
    return stream


def _add_image(pdf: Pdf, packet: str) -> None:
    make_stream = cast("Callable[[bytes], Stream]", pdf.make_stream)
    image = make_stream(b"\xff\xff\xff")
    image.Type = Name.XObject
    image.Subtype = Name.Image
    image.Width = image.Height = 1
    image.ColorSpace = Name.DeviceRGB
    image.BitsPerComponent = 8
    image.Metadata = _metadata_stream(pdf, packet)
    pdf.pages[0].Resources.XObject = Dictionary(Im0=image)
