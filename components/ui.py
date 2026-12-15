"""Small HTML helpers shared by every card, panel and badge.

All user-visible strings pass through `esc()` before they reach the DOM: titles
and overviews come from a CSV, but escaping is cheap and keeps the markup
honest.
"""

from __future__ import annotations

import hashlib
import html
import re


# Duotone poster palettes: (deep field, second field, ink for the title).
# Curated rather than random so a grid reads as one designed collection.
_POSTER_PALETTES = [
    ("#141B33", "#080B16", "#F2E8D5"),   # midnight navy / cream
    ("#2A1B12", "#120B06", "#F6DFC0"),   # burnt umber / sand
    ("#10221F", "#070F0E", "#D9F0E4"),   # deep teal / mint
    ("#26122A", "#100713", "#F0D9F5"),   # plum / lilac
    ("#2B1016", "#140609", "#F8D9D9"),   # oxblood / blush
    ("#1A1A22", "#0A0A0E", "#EDEDF2"),   # graphite / white
]


def esc(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def initials(title: str, limit: int = 2) -> str:
    """Two-character monogram: initials for multi-word titles, first letters otherwise."""
    cleaned = re.sub(r"[^\w\s]", " ", str(title))
    words = [w for w in cleaned.replace("_", " ").split() if w]
    if not words:
        return "?"
    if len(words) == 1:
        return words[0][:2].upper()
    return "".join(w[0].upper() for w in words[:limit]) or "?"


def _palette(seed: object) -> tuple[str, str, str]:
    digest = hashlib.md5(str(seed).encode("utf-8")).hexdigest()
    return _POSTER_PALETTES[int(digest[:8], 16) % len(_POSTER_PALETTES)]


def _title_size(title: str) -> str:
    """Scale the poster title so long names still sit inside the frame."""
    n = len(title)
    if n <= 12:
        return "1.62rem"
    if n <= 18:
        return "1.42rem"
    if n <= 26:
        return "1.18rem"
    if n <= 36:
        return "1.00rem"
    if n <= 50:
        return "0.86rem"
    return "0.74rem"


def _motif(seed: object) -> str:
    """Deterministic generative cover art, drawn as inline SVG.

    Six motifs, picked by hash of the movie id: an abstract mark that makes each
    poster a designed object instead of an empty gradient. Geometry only — no
    fabricated imagery of the film itself.
    """
    digest = hashlib.md5(f"motif-{seed}".encode("utf-8")).hexdigest()
    variant = int(digest[:2], 16) % 6
    shift = int(digest[2:6], 16) % 40
    ink = "rgba(255,255,255,0.14)"
    ink2 = "rgba(255,255,255,0.07)"

    if variant == 0:  # concentric arcs
        circles = "".join(
            f'<circle cx="{150 - i * 3}" cy="{78 - i * 4}" r="{22 + i * 20}" '
            f'fill="none" stroke="{ink}" stroke-width="1.1"/>'
            for i in range(5)
        )
        art = circles
    elif variant == 1:  # diagonal stripes
        lines = "".join(
            f'<line x1="{-40 + i * 26}" y1="200" x2="{60 + i * 26}" y2="0" '
            f'stroke="{ink if i % 2 else ink2}" stroke-width="{2.2 if i % 2 else 1}"/>'
            for i in range(9)
        )
        art = lines
    elif variant == 2:  # dot matrix
        dots = "".join(
            f'<circle cx="{28 + c * 24}" cy="{40 + r * 24}" r="2.4" fill="{ink}"/>'
            for r in range(6)
            for c in range(7)
        )
        art = dots
    elif variant == 3:  # rising sun
        art = (
            f'<circle cx="100" cy="120" r="62" fill="{ink2}"/>'
            f'<circle cx="100" cy="120" r="44" fill="none" stroke="{ink}" stroke-width="1.2"/>'
            f'<line x1="0" y1="120" x2="200" y2="120" stroke="{ink}" stroke-width="0.8"/>'
            f'<line x1="100" y1="30" x2="100" y2="210" stroke="{ink}" stroke-width="0.8"/>'
        )
    elif variant == 4:  # vertical bars
        bars = "".join(
            f'<rect x="{18 + i * 21}" y="{150 - ((shift + i * 37) % 110)}" width="9" '
            f'height="{(shift + i * 37) % 110 + 20}" fill="{ink if i % 2 else ink2}"/>'
            for i in range(8)
        )
        art = bars
    else:  # offset frame + triangle
        art = (
            f'<rect x="26" y="34" width="148" height="150" fill="none" '
            f'stroke="{ink}" stroke-width="1"/>'
            f'<polygon points="100,54 168,168 32,168" fill="{ink2}" stroke="{ink}" '
            f'stroke-width="1"/>'
        )

    return (
        '<svg class="poster-art" viewBox="0 0 200 300" preserveAspectRatio="xMidYMid slice" '
        'aria-hidden="true" focusable="false">'
        f"{art}</svg>"
    )


def poster(
    movie_id: object,
    title: str,
    primary_genre: str = "",
    uri: str | None = None,
    *,
    large: bool = False,
    kicker: str = "",
) -> str:
    """Poster markup.

    `uri` is a real poster (a `data:` URI from the local cache, or a TMDB URL);
    it is shown with a title scrim. Without one, a typographic poster is composed
    from the title, a duotone palette and film grain — a designed object rather
    than a grey rectangle with initials.
    """
    classes = "poster poster-lg" if large else "poster"
    if uri:
        # The artwork already sets the title typographically; a second copy over
        # it just looks like a bug.
        return (
            f'<div class="{classes}">'
            f'<img src="{esc(uri)}" alt="Poster for {esc(title)}" loading="lazy" />'
            f"</div>"
        )

    field, shadow, ink = _palette(movie_id)
    label = kicker or primary_genre or ""
    return (
        f'<div class="{classes} poster-typo" '
        f'style="--p1:{field};--p2:{shadow};--ink:{ink}" '
        f'role="img" aria-label="Poster for {esc(title)}">'
        f"{_motif(movie_id)}"
        f'<span class="poster-grain"></span>'
        f'<span class="poster-frame"></span>'
        f'<span class="poster-scrim poster-scrim-typo"></span>'
        f'<span class="poster-kicker">{esc(label.upper())}</span>'
        f'<span class="poster-title" style="--fs:{_title_size(title)}">{esc(title)}</span>'
        f"</div>"
    )


# One hue per genre: colour carries information instead of decoration, and a
# grid reads as varied rather than monochrome.
GENRE_HUES: dict[str, str] = {
    "Action": "#FF7A45", "Adventure": "#2DD4A7", "Animation": "#38BDF8",
    "Comedy": "#FACC15", "Crime": "#94A3B8", "Documentary": "#14B8A6",
    "Drama": "#A78BFA", "Family": "#F472B6", "Fantasy": "#818CF8",
    "History": "#D97706", "Horror": "#EF4444", "Music": "#EC4899",
    "Mystery": "#6366F1", "Romance": "#FB7185", "Science Fiction": "#22D3EE",
    "TV Movie": "#64748B", "Thriller": "#F43F5E", "War": "#A8A29E",
    "Western": "#EAB308",
}


def genre_chip(name: str) -> str:
    """A genre pill tinted with that genre's hue."""
    hue = GENRE_HUES.get(str(name), "#8B93A7")
    return (
        f'<span class="chip chip-genre" style="--h:{hue}">'
        f'<i class="chip-dot"></i>{esc(name)}</span>'
    )


def rating_badge(rating: float | None, votes: float | None = None) -> str:
    """IMDb-style score pill for the corner of a poster."""
    if rating is None or (isinstance(rating, float) and pd_isna(rating)):
        return ""
    label = f"{float(rating):.1f}"
    title = f"{label} / 10" + (f" · {int(votes):,} votes" if votes and not pd_isna(votes) else "")
    return f'<span class="rating-badge" title="{esc(title)}">★ {label}</span>'


def pd_isna(value) -> bool:
    try:
        return bool(value != value)  # NaN is the only value not equal to itself
    except Exception:
        return False


def chip(text: str, variant: str = "") -> str:
    cls = "chip" + (f" chip-{variant}" if variant else "")
    return f'<span class="{cls}">{esc(text)}</span>'


def score_pill(score: float) -> str:
    return f'<span class="score-pill">{score:.0%} match</span>'


def kpi(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{esc(sub)}</div>' if sub else ""
    return (
        f'<div class="kpi"><div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{esc(value)}</div>{sub_html}</div>'
    )


def empty_state(title: str, message: str) -> str:
    return f'<div class="empty"><strong>{esc(title)}</strong>{esc(message)}</div>'


def section_head(title: str, note: str = "") -> str:
    note_html = f'<span class="section-note">{esc(note)}</span>' if note else ""
    return (
        f'<div class="section-head"><h3 class="section-title">{esc(title)}</h3>'
        f"{note_html}</div>"
    )


def page_head(eyebrow: str, title: str, subtitle: str = "") -> str:
    sub = f'<div class="page-sub">{esc(subtitle)}</div>' if subtitle else ""
    return (
        f'<div class="eyebrow">{esc(eyebrow)}</div>'
        f'<div class="page-title">{esc(title)}</div>{sub}'
    )
