from dataclasses import fields

import pytest

from themes import build_palette, get_theme, theme_names


def _lum(hex_color: str) -> int:
    """Perceptual-ish brightness: weighted RGB sum, higher = brighter."""
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_theme_names_include_tokyo_family_and_common_themes():
    names = theme_names()
    for expected in (
        "dgx-dark",
        "dgx-aeon",
        "tokyo-night",
        "tokyo-night-storm",
        "tokyo-night-light",
        "nord",
        "gruvbox",
        "dracula",
        "monokai",
        "catppuccin-mocha",
        "textual-dark",
    ):
        assert expected in names


def test_palette_carries_the_tiling_roles():
    """The option-F tiling palette: chrome + identity hues incl. blue/cyan."""
    names = {f.name for f in fields(build_palette(get_theme("dgx-aeon")))}
    assert names == {
        "bg",
        "fg",
        "dim",
        "accent",
        "ok",
        "warn",
        "blue",
        "cyan",
        "track",
        "panel",
        "panel_hi",
        "quiet",
    }


def test_blue_and_cyan_roles_are_pinned_on_customs():
    """GPU-blue and focus-cyan render the design hues under the AEON/tokyo themes."""
    aeon = build_palette(get_theme("dgx-aeon"))
    assert aeon.blue.upper() == "#4AA3FF"
    assert aeon.cyan.upper() == "#57D4F0"
    tokyo = build_palette(get_theme("tokyo-night"))
    assert tokyo.blue.upper() == "#7AA2F7"
    assert tokyo.cyan.upper() == "#7DCFFF"


def test_aeon_default_carries_the_spec_hexes_exactly():
    """dgx-aeon is the CLI Design System palette verbatim (spec §1.1)."""
    palette = build_palette(get_theme("dgx-aeon"))
    expected = {
        "bg": "#0B0E14",
        "fg": "#C8D0DA",
        "dim": "#6B7484",
        "accent": "#7C5CFF",
        "ok": "#3FD07F",
        "warn": "#E8863B",
    }
    for role, hex_value in expected.items():
        assert palette.__getattribute__(role).upper() == hex_value.upper(), role


def test_dark_theme_palette_has_bright_text():
    palette = build_palette(get_theme("tokyo-night-storm"))
    assert _lum(palette.fg) > _lum(palette.dim)


def test_light_theme_palette_has_dark_text():
    theme = get_theme("tokyo-night-light")
    assert theme is not None
    assert not theme.dark
    palette = build_palette(theme)
    assert _lum(palette.fg) < _lum("#e1e2e7")  # dark text on light background


def test_ansi_themes_produce_concrete_hex_palette():
    for name in ("ansi-dark", "ansi-light"):
        palette = build_palette(get_theme(name))
        for field in ("bg", "fg", "dim", "accent", "ok", "warn"):
            assert getattr(palette, field).startswith("#"), f"{name}.{field} not hex"


def test_light_theme_deemphasized_text_stays_darker_than_panel():
    palette = build_palette(get_theme("tokyo-night-light"))
    assert _lum(palette.dim) < _lum("#c4c8da")  # readable against the panel


def test_dark_theme_chrome_is_dimmer_than_text():
    palette = build_palette(get_theme("dgx-dark"))
    assert _lum(palette.fg) > _lum(palette.dim)


def test_roles_are_distinct_in_the_default_theme():
    """Six values that aren't aliases of each other on the default theme."""
    palette = build_palette(get_theme("dgx-aeon"))
    roles = (
        palette.bg,
        palette.fg,
        palette.dim,
        palette.accent,
        palette.ok,
        palette.warn,
    )
    assert len(set(roles)) == 6


def test_model_color_resolves_named_and_raw_hex():
    from themes import MODEL_COLORS, SERIES_HUES, normalize_model_color

    # the named set is exactly the identity ramp: a typo or two names on
    # one hue would render two locks identically while the picker shows
    # them as distinct
    assert set(MODEL_COLORS.values()) == set(SERIES_HUES)
    for name, hex in MODEL_COLORS.items():
        assert normalize_model_color(name) == hex.lower()
        assert normalize_model_color(name.upper()) == hex.lower()
    assert normalize_model_color("#8A7CFF") == "#8a7cff"
    assert normalize_model_color(" #8a7cff ") == "#8a7cff"


def test_model_color_rejects_unknown_and_malformed():
    from themes import normalize_model_color

    for bad in ("chartreuse", "#abc", "#1234567", "123", "true", ""):
        with pytest.raises(ValueError):
            normalize_model_color(bad)


def test_model_color_quiet_collapses_to_fg():
    from themes import build_palette, get_theme, model_color

    pal = build_palette(get_theme("dgx-aeon"), quiet=True)
    assert model_color("violet", pal) == pal.fg
    assert model_color("#8A7CFF", pal) == pal.fg


def test_model_color_darkens_on_light_backgrounds():
    from themes import build_palette, get_theme, model_color

    pal = build_palette(get_theme("tokyo-night-light"))
    locked = model_color("violet", pal)
    plain = "#8a7cff"
    assert locked != plain
    assert len(locked) == 7
    # same rule as series_hue: blended 0.32 toward #14161F
    from textual.color import Color

    expected = Color.parse("#8a7cff").blend(Color.parse("#14161F"), 0.32).hex
    assert locked == expected


def test_model_color_keeps_exact_hex_on_dark_backgrounds():
    from themes import build_palette, get_theme, model_color

    pal = build_palette(get_theme("tokyo-night"))
    assert model_color("#8A7CFF", pal) == "#8a7cff"
    assert model_color("teal", pal) == "#2bb5a8"
