"""Reader profiles and presets (design §4.7, R3).

A profile = feature flags + display settings. Presets are starting points; combining presets takes
the union of flags and, for numeric settings, the larger value (R3.2). The reader can then
override any single setting (R3.3). These defaults are a hypothesis to check with readers.
"""

from __future__ import annotations

from typing import Any

from nueoro.models import PresetName, Profile

SYSTEM_SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
ATKINSON = f'"Atkinson Hyperlegible", Verdana, {SYSTEM_SANS}'

# Verdana and Arial are among the fonts Rello & Baeza-Yates (2013) found easier for dyslexic
# readers. Atkinson Hyperlegible was designed for low vision: a plain sans-serif, but not tested
# for dyslexia.
FONTS = {
    "system": SYSTEM_SANS,
    "atkinson": ATKINSON,
    "verdana": f"Verdana, {SYSTEM_SANS}",
    "arial": f"Arial, Helvetica, {SYSTEM_SANS}",
}

# Feature flags. chunk_size 0 means the chunked view is off.
BASE_FEATURES: dict[str, bool | int] = {
    "simplified": True,
    "figurative_inline": False,
    "implicit_inline": False,
    "preview": False,
    "key_points": True,
    "glossary_open": False,
    "steps": True,
    "chunk_size": 0,
    "focus_mode": False,
    "reading_ruler": False,
    "low_sensory": False,
    "tts": True,
    "tts_prominent": False,
}

BASE_DISPLAY: dict[str, str | float] = {
    "font": "system",
    "font_size": 1.0,  # rem
    "letter_spacing": 0.0,  # em
    "word_spacing": 0.0,  # em
    "line_height": 1.6,
    "measure": 70,  # ch (max line length)
    "bg": "default",  # default | cream | peach | grey | blue
}

PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "autism": {
        "features": {
            "figurative_inline": True,
            "implicit_inline": True,
            "preview": True,
            "glossary_open": True,
            "low_sensory": True,
        },
        "display": {},
    },
    "adhd": {
        "features": {"preview": True, "chunk_size": 3, "focus_mode": True},
        "display": {"measure": 65},
    },
    # Evidence notes for these values: design.md §4.7.
    "dyslexia": {
        "features": {"reading_ruler": True, "tts_prominent": True},
        "display": {
            "font": "atkinson",
            "font_size": 1.2,  # larger text helped (Rello et al. 2016)
            "letter_spacing": 0.12,  # extra letter spacing helped (Zorzi et al. 2012)
            "word_spacing": 0.15,
            "line_height": 1.8,
            "measure": 60,
            "bg": "cream",
        },
    },
}

# For max line length a *smaller* value is the more supportive setting, so merging takes the min.
_TAKE_MIN = {"measure"}


def _merge_display(values: list[dict[str, Any]]) -> dict[str, Any]:
    out = dict(BASE_DISPLAY)
    for key in BASE_DISPLAY:
        vals = [v[key] for v in values if key in v]
        if not vals:
            continue
        if isinstance(BASE_DISPLAY[key], int | float):
            out[key] = min(vals) if key in _TAKE_MIN else max(vals)
        else:
            out[key] = vals[-1]  # strings (font, background): a preset that sets one wins
    return out


def build_profile(
    presets: list[PresetName],
    features: dict[str, bool | int] | None = None,
    display: dict[str, str | float] | None = None,
) -> Profile:
    feats = dict(BASE_FEATURES)
    for p in presets:
        for k, v in PRESETS[p]["features"].items():
            if isinstance(v, bool):
                feats[k] = feats[k] or v
            else:
                feats[k] = max(feats[k], v)
    disp = _merge_display([PRESETS[p]["display"] for p in presets])
    for k, v in (features or {}).items():
        if k in feats:
            feats[k] = v
    for k, v in (display or {}).items():
        if k in disp:
            disp[k] = v
    return Profile(presets=list(presets), features=feats, display=disp)


DEFAULT_PROFILE = build_profile(["autism"])

BACKGROUNDS = {
    "default": ("#ffffff", "#1a1a1a"),
    # Warm tints first: Rello & Bigham (2017) found warm backgrounds easier than cool ones.
    "cream": ("#fbf6e9", "#1f1b16"),
    "peach": ("#fef3e8", "#1f1b16"),
    "grey": ("#efefef", "#1a1a1a"),
    "blue": ("#eaf2fb", "#14202e"),
    "muted": ("#f5f3ee", "#262626"),  # low-sensory theme on the default background
}


def css_variables(profile: Profile) -> dict[str, str]:
    d = profile.display
    bg_name = str(d["bg"])
    if bg_name == "default" and profile.features.get("low_sensory"):
        bg_name = "muted"
    bg, fg = BACKGROUNDS.get(bg_name, BACKGROUNDS["default"])
    return {
        "--font": FONTS.get(str(d["font"]), SYSTEM_SANS),
        "--size": f"{float(d['font_size'])}rem",
        "--letter-spacing": f"{float(d['letter_spacing'])}em",
        "--word-spacing": f"{float(d['word_spacing'])}em",
        "--line-height": str(float(d["line_height"])),
        "--measure": f"{int(float(d['measure']))}ch",
        "--bg": bg,
        "--fg": fg,
    }


def body_classes(profile: Profile) -> list[str]:
    f = profile.features
    flags = {
        "f-simplified": f["simplified"],
        "f-figurative": f["figurative_inline"],
        "f-implicit": f["implicit_inline"],
        "f-preview": f["preview"],
        "f-keypoints": f["key_points"],
        "f-steps": f["steps"],
        "f-chunked": f["chunk_size"] > 0,
        "f-focus": f["focus_mode"],
        "f-ruler": f["reading_ruler"],
        "theme-low-sensory": f["low_sensory"],
        "f-tts": f["tts"],
        "f-tts-prominent": f["tts_prominent"],
        "f-glossary-open": f["glossary_open"],
    }
    return [c for c, on in flags.items() if on]
