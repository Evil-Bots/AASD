"""Generates the binary test materials (PDF scans, screenshots, lecture) in this folder.

Text materials (*.txt) are edited by hand. Run after changing the texts below:
    python data/make_test_data.py
"""
from pathlib import Path

import pymupdf

DATA = Path(__file__).resolve().parent
A4 = pymupdf.paper_rect("a4")

# Font with Polish characters: Linux (DejaVu), Windows / macOS (Arial)
_FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
]
FONT, FONT_BOLD = next(((r, b) for r, b in _FONT_CANDIDATES if Path(r).exists() and Path(b).exists()), (None, None))
if FONT is None:
    raise SystemExit("No TTF font with Polish characters found - add its path to _FONT_CANDIDATES.")


# ---------------------------------------------------------------- helpers
def text_page(doc: pymupdf.Document, text: str, size: float = 11) -> None:
    page = doc.new_page(width=A4.width, height=A4.height)
    page.insert_font(fontname="f", fontfile=FONT)
    overflow = page.insert_textbox(
        pymupdf.Rect(56, 56, A4.width - 56, A4.height - 56), text, fontname="f", fontsize=size, lineheight=1.35
    )
    if overflow < 0:
        raise ValueError(f"Text does not fit on one page: {text[:40]!r}...")


def save_text_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        text_page(doc, text)
    doc.subset_fonts()
    doc.save(path, garbage=4, deflate=True)


def save_scan_pdf(path: Path, text: str) -> None:
    """Renders the text to a grayscale image and saves it as a PDF page without a text layer."""
    src = pymupdf.open()
    text_page(src, text, 12)
    pix = src[0].get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
    scan = pymupdf.open()
    page = scan.new_page(width=A4.width, height=A4.height)
    page.insert_image(page.rect, pixmap=pix)
    scan.save(path, deflate=True)


def save_chat_png(path: Path, title: str, messages: list[tuple[str, str]]) -> None:
    """Group chat screenshot; every second author is shown on the right."""
    width, box_w = 720, 470
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=1600)
    page.insert_font(fontname="f", fontfile=FONT)
    page.insert_font(fontname="fb", fontfile=FONT_BOLD)
    page.draw_rect(page.rect, color=None, fill=(0.96, 0.96, 0.97))
    page.draw_rect(pymupdf.Rect(0, 0, width, 64), color=None, fill=(0.0, 0.45, 0.85))
    page.insert_text((24, 40), title, fontname="fb", fontsize=17, color=(1, 1, 1))

    authors = list(dict.fromkeys(a for a, _ in messages))
    y = 90
    for author, text in messages:
        right = authors.index(author) % 2 == 1
        probe = pymupdf.open().new_page(width=box_w, height=600)
        probe.insert_font(fontname="f", fontfile=FONT)
        height = 600 - probe.insert_textbox(pymupdf.Rect(0, 0, box_w - 28, 600), text, fontname="f", fontsize=13, lineheight=1.3) + 34
        x0 = width - box_w - 24 if right else 24
        fill = (0.82, 0.91, 1.0) if right else (1, 1, 1)
        page.draw_rect(pymupdf.Rect(x0, y, x0 + box_w, y + height), color=(0.85, 0.85, 0.88), fill=fill, radius=0.08)
        page.insert_text((x0 + 14, y + 20), author, fontname="fb", fontsize=11, color=(0.3, 0.3, 0.45))
        page.insert_textbox(
            pymupdf.Rect(x0 + 14, y + 26, x0 + box_w - 14, y + height), text, fontname="f", fontsize=13, lineheight=1.3
        )
        y += height + 18
    page.get_pixmap(dpi=144, clip=pymupdf.Rect(0, 0, width, y + 6)).save(path)


# ---------------------------------------------------------------- ekstrakcja/ (EXTRACTOR: formats)
SCAN = """Egzamin – Systemy Wieloagentowe i sieci, termin I

Zadanie 1 (2 pkt)
Który z poniższych protokołów działa w warstwie aplikacji?
A) TCP
B) IP
C) HTTP
D) Ethernet
Odp: C

Zadanie 2 (3 pkt)
Wyjaśnij, czym jest ontologia w komunikacji agentów.
Odp: Ontologia to wspólny dla agentów słownik pojęć i relacji, który pozwala im jednakowo interpretować treść komunikatów.

Zadanie 3 [2p]
Agent odbiera 6 komunikatów na minutę. Ile komunikatów odbierze w ciągu godziny?
Odp: 360
"""

CHAT = [
    ("Kasia", "Ktoś pamięta pytania z zeszłorocznego kolosa? Było: „Na jakim porcie domyślnie działa HTTPS?” – chyba 443"),
    ("Tomek", "Tak, 443. I jeszcze: „Co oznacza skrót ACL w FIPA-ACL?” – Agent Communication Language"),
    ("Kasia", "A z sieci było: „Który protokół domyślnie używa portu 22?” – SSH"),
    ("Tomek", "zgadza się :)"),
]

TWO_PAGES = [
    """Kolokwium poprawkowe – Systemy Wieloagentowe

Zad. 1 (2 pkt)
Która metoda agenta w SPADE jest wywoływana przy jego uruchomieniu i służy do dodania zachowań?
A) run()
B) setup()
C) start_behaviour()
D) on_start()
Odp: B

Zad. 2 [1 pkt]
Wymień trzy cechy agenta inteligentnego.




Zad. 3 [Max: 4 punkty]
Robot porusza się ruchem jednostajnym i pokonuje 150 m w czasie 30 s. Oblicz jego prędkość.""",
    """Odp: 5 m/s

Zad. 4 (0,5 pkt)
Co oznacza skrót XMPP?
Odp: Extensible Messaging and Presence Protocol
""",
]

# ---------------------------------------------------------------- deduplikacja/ (same questions as 4_rozne_formaty_notatki.txt)
CHAT_DEDUP = [
    ("Ola", "Pytanie z konsultacji: „Czym różni się komunikat inform od komunikatu request w FIPA-ACL?”"),
    ("Bartek", "Inform przekazuje informację, którą nadawca uważa za prawdziwą, a request jest prośbą o wykonanie akcji przez odbiorcę."),
    ("Ola", "I drugie: „Ile warstw ma model OSI?” – odp. 7"),
]

# ---------------------------------------------------------------- wyklady/ (trustedSources for VERIFIER)
LECTURE = [
    """Wykład 4: Platforma SPADE

SPADE (Smart Python Agent Development Environment) to platforma do tworzenia systemów wieloagentowych w Pythonie. Agenci komunikują się za pomocą protokołu XMPP, który działa na protokole TCP. Serwer XMPP domyślnie przyjmuje połączenia klientów na porcie 5222.

Zachowania (Behaviour) w SPADE:
OneShotBehaviour – metoda run() jest wykonywana dokładnie jeden raz.
CyclicBehaviour – metoda run() jest wykonywana w nieskończonej pętli, aż do zatrzymania zachowania lub agenta.
PeriodicBehaviour – metoda run() jest wykonywana cyklicznie co zadany okres.
TimeoutBehaviour – metoda run() jest wykonywana jednorazowo w zadanym momencie.
FSMBehaviour – zachowanie implementujące automat stanów skończonych; stany są osobnymi zachowaniami, a przejścia definiuje się między nimi.
""",
    """Wykład 5: Komunikacja agentów – FIPA-ACL

Komunikat FIPA-ACL zawiera m.in. pola :performative, :sender, :receiver, :content, :language, :ontology i :protocol. Pole :performative określa typ aktu komunikacyjnego.

Wybrane performatywy:
request – prośba o wykonanie akcji.
agree – zgoda na wykonanie żądanej akcji.
refuse – odmowa wykonania żądanej akcji.
inform – przekazanie informacji lub wyniku akcji.
failure – informacja, że akcja nie powiodła się.
cfp (call for proposals) – zaproszenie do składania ofert w protokole Contract Net.
""",
]


if __name__ == "__main__":
    save_scan_pdf(DATA / "ekstrakcja" / "skan.pdf", SCAN)
    save_chat_png(DATA / "ekstrakcja" / "czat.png", "AASD 2026 – grupa ćwiczeniowa", CHAT)
    save_text_pdf(DATA / "ekstrakcja" / "dwie_strony.pdf", TWO_PAGES)
    save_chat_png(DATA / "deduplikacja" / "4_rozne_formaty_zrzut.png", "Konsultacje – notatki", CHAT_DEDUP)
    save_text_pdf(DATA / "wyklady" / "wyklad_spade_fipa.pdf", LECTURE)
    print("Generated test materials in", DATA)
