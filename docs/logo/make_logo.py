"""GetGaia logo: a co-moving group of stars (gold, with parallel motion trails)
picked out of the field (grey) inside the dashed object/field boundary.

The banners of this folder (getgaia_banner_*.svg, getgaia_social_preview.png) have their texts converted to outlines
(Inter). Since December 2026 the name reads "GetGaia" with a superscript 2: in those files the digit is the outline of
the 2 of the former "2.0", moved by (-18, -58) px."""
import numpy as np, subprocess, sys, pathlib

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "A"
N_MEM, N_FIELD, SIG, MINSEP = (15, 20, (24.0, 13.0), 11.5) if VARIANT == "A" else (8, 12, (22.0, 12.0), 17.0)
OUT = pathlib.Path("src" + VARIANT)
rng = np.random.default_rng(SEED)
C = np.array([128.0, 128.0])
R_BOUND = 90.0
ang = np.deg2rad(35.0)
MOTION = np.array([np.cos(ang), -np.sin(ang)])      # members move to the upper right

# --- members: elliptical Gaussian cloud, minimum separation, sizes fall off outwards
members = []
rot = np.deg2rad(28.0)
Rm = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
tries = 0
while len(members) < N_MEM and tries < 5000:
    tries += 1
    p = Rm @ (rng.normal(size=2) * np.array(SIG))
    if np.hypot(*p) > 58: continue
    if any(np.hypot(*(p - q)) < MINSEP for q, _ in members): continue
    r = np.clip((8.6 if VARIANT == "A" else 11.0) - 0.085 * np.hypot(*p) + rng.normal(0, 0.6), 3.6 if VARIANT == "A" else 5.0, 9.0 if VARIANT == "A" else 11.5)
    members.append((p, r))
members.sort(key=lambda m: m[1])          # small first, big on top

# --- field stars: uniform, away from the cloud, a few inside the boundary
field = []
tries = 0
while len(field) < N_FIELD and tries < 5000:
    tries += 1
    p = rng.uniform(-112, 112, size=2)
    d = np.hypot(*p)
    if d < 62: continue
    if any(np.hypot(*(p - q)) < 16 for q, _ in field): continue
    if any(np.hypot(*(p - q)) < 16 for q, _ in members): continue
    field.append((p, rng.uniform(2.3, 3.8)))

def mark(theme, background=False):
    gold, core = ("#FFC24B", "#FFE4A6") if theme == "dark" else ("#F2A93B", "#FFE4A6")
    if theme == "dark":
        grey, grey_op, ring, ring_op = "#A9BDDA", 0.60, "#6FA0E0", 0.85
    else:
        grey, grey_op, ring, ring_op = "#6E7F99", 0.62, "#3B6FB5", 0.80
    out = []
    if background:
        out.append('<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
                   '<stop offset="0" stop-color="#143566"/><stop offset="1" stop-color="#07152E"/></linearGradient></defs>')
        out.append('<rect x="0" y="0" width="256" height="256" rx="56" fill="url(#bg)"/>')
    out.append(f'<circle cx="128" cy="128" r="{R_BOUND}" fill="none" stroke="{ring}" stroke-opacity="{ring_op}" '
               f'stroke-width="3.2" stroke-dasharray="7.5 9.5" stroke-linecap="round"/>')
    for p, r in field:
        x, y = C + p
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{grey}" fill-opacity="{grey_op}"/>')
    # trails behind the members (drawn first)
    for p, r in members:
        x, y = C + p
        L = 3.4 * r
        x2, y2 = C + p - MOTION * L
        out.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{gold}" '
                   f'stroke-opacity="0.36" stroke-width="{1.05*r:.1f}" stroke-linecap="round"/>')
    for p, r in members:
        x, y = C + p
        if theme == "dark":
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{1.9*r:.1f}" fill="{gold}" fill-opacity="0.10"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{gold}"/>')
        if r > 7.2:
            out.append(f'<circle cx="{x-0.25*r:.1f}" cy="{y-0.25*r:.1f}" r="{0.32*r:.1f}" fill="{core}" fill-opacity="0.9"/>')
    return "\n".join(out)

def svg(w, h, body, extra=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{extra}\n{body}\n</svg>\n')

def banner(theme, width=1200, height=300, background=False):
    text = "#F4F7FB" if theme == "dark" else "#0F2447"
    muted = "#B7C4D8" if theme == "dark" else "#4A5A73"
    gold = "#FFC24B" if theme == "dark" else "#E0A227"
    s = 260 / 256
    parts = []
    if background:
        parts.append(f'<rect width="{width}" height="{height}" fill="#0A1E3C"/>')
    parts.append(f'<g transform="translate(24,{(height-260)/2:.1f}) scale({s:.4f})">{mark(theme)}</g>')
    parts.append(f'<text x="322" y="{height/2+22:.0f}" font-family="Inter, Inter Display, sans-serif" font-weight="700" '
                 f'font-size="150" letter-spacing="-5" fill="{text}">GetGaia'
                 # the 2 of the major version as a superscript ("GetGaia to the power of two"), valid for every 2.x:
                 # the same digit that was the 2 of "2.0", raised by 58 px and 18 px closer to the name
                 f'<tspan dx="4" dy="-58" font-size="78" font-weight="600" fill="{gold}" letter-spacing="-1">2</tspan></text>')
    parts.append(f'<text x="330" y="{height/2+82:.0f}" font-family="Inter, sans-serif" font-weight="400" font-size="37" '
                 f'fill="{muted}">Membership and systemic motions with Gaia</text>')
    return svg(width, height, "\n".join(parts))

here = pathlib.Path(".")
OUT.mkdir(exist_ok=True)
(OUT / "icon.svg").write_text(svg(256, 256, mark("dark", background=True)))
(OUT / "mark_light.svg").write_text(svg(256, 256, mark("light")))
(OUT / "mark_dark.svg").write_text(svg(256, 256, mark("dark")))
(OUT / "banner_light.svg").write_text(banner("light"))
(OUT / "banner_dark.svg").write_text(banner("dark"))
# social preview 1280x640 (dark, with background)
sp = banner("dark", width=1280, height=640, background=True)
(OUT / "social_preview.svg").write_text(sp.replace('translate(24,190.0)', 'translate(90,190.0)')
                                              .replace('x="322"', 'x="390"').replace('x="330"', 'x="398"'))
print("members", len(members), "field", len(field))
