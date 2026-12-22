"""Έλεγχος αρχείου και μετατροπή σε εικόνες έτοιμες για το μοντέλο.

Γιατί μετατρέπουμε και τα PDF σε εικόνες αντί να τα στέλνουμε ως έχουν:
- Οι λογαριασμοί είναι συχνά σαρώσεις χωρίς κείμενο, άρα το μοντέλο θα
  «διάβαζε» ούτως ή άλλως εικόνα.
- Ελέγχουμε εμείς ανάλυση και πλήθος σελίδων, άρα το κόστος είναι προβλέψιμο
  (ένα PDF 6 σελίδων δεν γίνεται 6πλάσιο κόστος).
- Ίδια ροή για PDF, JPG, PNG, και δεν δενόμαστε σε πάροχο που δέχεται PDF.
"""
from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass

from PIL import Image, ImageOps

from . import config

# Προστασία από «βόμβες» αποσυμπίεσης (πολύ μεγάλες διαστάσεις σε μικρό αρχείο).
Image.MAX_IMAGE_PIXELS = 80_000_000

PATCH = 28  # 1 visual token = 28x28 px


class FileRejected(ValueError):
    """Το αρχείο δεν είναι αποδεκτό. Το μήνυμα εμφανίζεται στον χρήστη."""


@dataclass
class PreparedImage:
    data: bytes
    media_type: str
    width: int
    height: int
    page: int

    @property
    def estimated_tokens(self) -> int:
        return estimate_image_tokens(self.width, self.height)

    def b64(self) -> str:
        return base64.standard_b64encode(self.data).decode("ascii")


def sniff_type(data: bytes) -> str:
    """Τύπος αρχείου από τα πρώτα bytes, όχι από την κατάληξη ή το Content-Type."""
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    raise FileRejected("Δεκτά αρχεία: PDF, JPG ή PNG.")


def estimate_image_tokens(width: int, height: int) -> int:
    return math.ceil(width / PATCH) * math.ceil(height / PATCH)


def fit_to_budget(img: Image.Image, max_tokens: int, max_long_edge: int) -> Image.Image:
    """Μικραίνει την εικόνα ώστε να χωρά στο όριο tokens και pixels του μοντέλου."""
    w, h = img.size
    scale = min(1.0, max_long_edge / max(w, h))
    # Αρχική εκτίμηση από το εμβαδόν, μετά μικρές διορθώσεις για τη στρογγυλοποίηση.
    area_scale = math.sqrt(max_tokens * PATCH * PATCH / (w * h))
    scale = min(scale, area_scale)
    while scale < 1.0 or estimate_image_tokens(w, h) > max_tokens:
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        if estimate_image_tokens(nw, nh) <= max_tokens and max(nw, nh) <= max_long_edge:
            return img.resize((nw, nh), Image.Resampling.LANCZOS)
        scale *= 0.98
    return img


def _encode(img: Image.Image, page: int) -> PreparedImage:
    img = fit_to_budget(img, config.MAX_IMAGE_TOKENS, config.MAX_LONG_EDGE_PX)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=config.JPEG_QUALITY)
    return PreparedImage(buf.getvalue(), "image/jpeg", img.width, img.height, page)


def _render_pdf(data: bytes) -> list[Image.Image]:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise FileRejected("Το PDF δεν ανοίγει (κατεστραμμένο ή με κωδικό).") from exc
    try:
        n = len(pdf)
        if n == 0:
            raise FileRejected("Το PDF δεν έχει σελίδες.")
        if n > config.MAX_PDF_PAGES_ACCEPTED:
            raise FileRejected(f"Το PDF έχει {n} σελίδες. Ένας λογαριασμός ρεύματος έχει λίγες.")
        pages = []
        for i in range(min(n, config.PAGES_TO_SEND)):
            page = pdf[i]
            w_pt, h_pt = page.get_size()
            # Απόδοση κοντά στο τελικό μέγεθος (περίπου 200 dpi για Α4), όχι μεγαλύτερη.
            scale = min(config.MAX_LONG_EDGE_PX / max(w_pt, h_pt), 200 / 72)
            pages.append(page.render(scale=scale).to_pil().convert("RGB"))
        return pages
    finally:
        pdf.close()


def _open_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Image.DecompressionBombError as exc:
        raise FileRejected("Η εικόνα είναι υπερβολικά μεγάλη.") from exc
    except Exception as exc:  # noqa: BLE001 - κάθε σφάλμα αποκωδικοποίησης = άκυρο αρχείο
        raise FileRejected("Η εικόνα δεν διαβάζεται.") from exc
    # Φωτογραφίες κινητού: η σωστή φορά είναι στο EXIF, όχι στα pixels.
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def prepare(data: bytes) -> list[PreparedImage]:
    """Από τα bytes του αρχείου σε λίστα εικόνων (μία ανά σελίδα) για το μοντέλο."""
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise FileRejected(f"Το αρχείο ξεπερνά τα {config.MAX_UPLOAD_MB:g} MB.")
    if not data:
        raise FileRejected("Το αρχείο είναι κενό.")
    kind = sniff_type(data)
    images = _render_pdf(data) if kind == "pdf" else [_open_image(data)]
    return [_encode(img, page=i + 1) for i, img in enumerate(images)]
