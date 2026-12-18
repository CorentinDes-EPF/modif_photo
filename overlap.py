#!/usr/bin/env python3
"""Effet multicolore par "overlap" (débordement) des valeurs de pixels.

Principe : pour les pixels dont la luminosité est dans une plage choisie,
chaque canal R, G, B est multiplié par un gain différent puis ramené dans
[0, 255] par modulo. Les valeurs "débordent" et repartent de 0, ce qui crée
des bandes de couleurs psychédéliques qui suivent les dégradés de l'image.

Modes :
  wrap     : c' = (c * gain_canal + décalage_canal) % 256      (défaut)
  rainbow  : la teinte est déterminée par la luminosité, répétée N fois
             (arc-en-ciel qui suit les zones claires/sombres)

Exemples :
  python overlap.py ~/Pictures/Photo_17_12_2026
  python overlap.py ~/Pictures/Photo_17_12_2026 --min 120 --max 255 --gains 3 5 7
  python overlap.py photo.jpg --mode rainbow --cycles 4 --strength 0.7
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Luminosité perçue (0-255) d'une image RGB float."""
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def build_mask(lum: np.ndarray, vmin: float, vmax: float, feather: float) -> np.ndarray:
    """Masque 0..1 des pixels dont la luminosité est dans [vmin, vmax].

    `feather` adoucit les bords de la plage (en niveaux de luminosité) pour
    éviter une transition trop brutale entre zones modifiées et intactes.
    """
    if feather <= 0:
        return ((lum >= vmin) & (lum <= vmax)).astype(np.float32)
    low = np.clip((lum - (vmin - feather)) / feather, 0, 1)
    high = np.clip(((vmax + feather) - lum) / feather, 0, 1)
    return np.minimum(low, high).astype(np.float32)


def effect_wrap(rgb: np.ndarray, gains, offsets) -> np.ndarray:
    gains = np.asarray(gains, dtype=np.float32)
    offsets = np.asarray(offsets, dtype=np.float32)
    return np.mod(rgb * gains + offsets, 256.0)


def effect_rainbow(rgb: np.ndarray, lum: np.ndarray, cycles: float, phase: float) -> np.ndarray:
    hue = np.mod(lum / 255.0 * cycles + phase, 1.0)
    # HSV -> RGB vectorisé, saturation 1, valeur = luminosité d'origine (min 0.35)
    v = np.clip(lum / 255.0, 0.35, 1.0)
    h6 = hue * 6.0
    k = lambda n: np.mod(n + h6, 6.0)
    f = lambda n: v - v * np.clip(np.minimum(k(n), 4.0 - k(n)), 0, 1)
    return np.stack([f(5), f(3), f(1)], axis=-1) * 255.0


def process(img: Image.Image, args) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    if args.rotate:
        img = img.rotate(-args.rotate, expand=True)  # PIL tourne dans le sens antihoraire
    rgb = np.asarray(img, dtype=np.float32)
    lum = luminance(rgb)

    if args.mode == "wrap":
        fx = effect_wrap(rgb, args.gains, args.offsets)
    else:
        fx = effect_rainbow(rgb, lum, args.cycles, args.phase)

    mask = build_mask(lum, args.min, args.max, args.feather)
    if args.blur > 0:
        m = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(args.blur))
        mask = np.asarray(m, dtype=np.float32) / 255.0
    mask = (mask * args.strength)[..., None]

    out = rgb * (1.0 - mask) + fx * mask
    out *= np.asarray(args.color, dtype=np.float32)  # multiplicateur par canal, 1 = inchangé
    out = np.clip(out, 0, 255)
    if args.edges:
        src = img if args.edge_source == "orig" else Image.fromarray(out.astype(np.uint8))
        a = edge_mask(src, args)[..., None] * args.edge_opacity
        out = out * (1.0 - a) + np.asarray(args.edge_color, dtype=np.float32) * a
    out = np.clip(out, 0, 255).astype(np.uint8)
    if args.keep_color or args.keep_hue is not None:
        out = keep_color(out, args)
    if args.saturation:  # écart au gris de même luminosité × (1 + S/100)
        f = out.astype(np.float64)  # double précision, comme le navigateur
        g = luminance(f)[..., None]
        out = np.clip(np.rint(g + (f - g) * (1 + args.saturation / 100)), 0, 255).astype(np.uint8)
    if args.brightness or args.contrast:
        out = brightness_contrast_lut(args.brightness, args.contrast)[out]
    img = Image.fromarray(out)
    if args.crop:  # en dernier : on découpe le résultat complet, comme l'éditeur
        x, y, w, h = args.crop
        W, H = img.size
        img = img.crop((round(x * W), round(y * H), round((x + w) * W), round((y + h) * H)))
    if args.symmetry != "none" or args.swirl or args.bulge or args.wave_amplitude:
        img = Image.fromarray(geo_warp(np.asarray(img), args))  # en dernier, sur l'image recadrée
    return img


def fold(v, a, b):
    """Replie v dans [a, b] comme un accordéon (même formule que l'éditeur)."""
    w = b - a
    if w <= 0:
        return np.full_like(v, a, dtype=np.float64)
    t = v - a - 2 * w * np.floor((v - a) / (2 * w))
    return a + np.where(t > w, 2 * w - t, t)


def geo_warp(src: np.ndarray, args) -> np.ndarray:
    """Symétrie puis loupe, tourbillon et vagues : pour chaque pixel du résultat,
    on calcule où lire sa couleur (interpolation bilinéaire, bords prolongés).
    Même calcul que l'éditeur interactif."""
    H, W = src.shape[:2]
    m = min(W, H)
    cx, cy = args.center[0] / 100 * W, args.center[1] / 100 * H
    px, py = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    sym = args.symmetry
    # miroirs : repli en accordéon dans la partie copiée (pas de traînées si l'axe est décentré)
    if sym in ("lr", "quad"):
        px = np.where(px > cx, fold(px, 0, cx), px)
    if sym == "rl":
        px = np.where(px < cx, fold(px, cx, W), px)
    if sym in ("tb", "quad"):
        py = np.where(py > cy, fold(py, 0, cy), py)
    if sym == "bt":
        py = np.where(py < cy, fold(py, cy, H), py)
    if sym == "kaleido":
        seg, rot = 2 * np.pi / args.kaleido_segments, args.kaleido_rotation * np.pi / 180
        X, Y = px - cx, py - cy
        r = np.sqrt(X * X + Y * Y)
        th = np.arctan2(Y, X) - rot
        t = th - seg * np.floor(th / seg)
        t = np.where(t > seg / 2, seg - t, t)
        px, py = cx + r * np.cos(t + rot), cy + r * np.sin(t + rot)
    if args.bulge or args.swirl:
        R = args.radius / 100 * m / 2
        X, Y = px - cx, py - cy
        r = np.sqrt(X * X + Y * Y)
        inside = (r < R) & (r > 0)
        rs = np.where(inside, r, 1)
        if args.bulge:
            k = np.where(inside, np.power(rs / R, 2 ** (args.bulge / 50)) * R / rs, 1)
            X, Y = X * k, Y * k
        if args.swirl:
            a = np.where(inside, args.swirl * np.pi / 180 * (1 - rs / R) * (1 - rs / R), 0)
            ca, sa = np.cos(a), np.sin(a)
            X, Y = X * ca - Y * sa, X * sa + Y * ca
        px, py = np.where(inside, cx + X, px), np.where(inside, cy + Y, py)
    if args.wave_amplitude:
        amp, L = args.wave_amplitude / 100 * m, args.wave_length / 100 * m
        qx, qy = px, py
        if args.wave_direction != "v":
            px = qx + amp * np.sin(2 * np.pi * qy / L)
        if args.wave_direction != "h":
            py = qy + amp * np.sin(2 * np.pi * qx / L)
    px, py = fold(px, 0, W), fold(py, 0, H)  # hors de l'image : lu en miroir du bord
    sx, sy = np.clip(px - 0.5, 0, W - 1), np.clip(py - 0.5, 0, H - 1)
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    x1, y1 = np.minimum(W - 1, x0 + 1), np.minimum(H - 1, y0 + 1)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    s = src.astype(np.float64)
    top = s[y0, x0] + (s[y0, x1] - s[y0, x0]) * fx
    bot = s[y1, x0] + (s[y1, x1] - s[y1, x0]) * fx
    return np.clip(np.rint(top + (bot - top) * fy), 0, 255).astype(np.uint8)


KEEP_HUES = {"red": 0, "green": 110, "blue": 210}  # teintes naturelles (feuillage, ciel)


def keep_color(out: np.ndarray, args) -> np.ndarray:
    """« Color splash » : les pixels proches de la teinte choisie gardent leur
    couleur, les autres perdent `keep_amount` % de leur saturation. Même calcul
    que l'éditeur interactif."""
    f = out.astype(np.float64)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx, mn = f.max(axis=-1), f.min(axis=-1)
    c = mx - mn
    cs = np.where(c == 0, 1, c)
    h = np.where(mx == r, 60 * np.mod((g - b) / cs + 6, 6),
         np.where(mx == g, 60 * ((b - r) / cs + 2), 60 * ((r - g) / cs + 4)))
    center = args.keep_hue if args.keep_hue is not None else KEEP_HUES[args.keep_color]
    dd = np.abs(h - center) % 360
    dd = np.where(dd > 180, 360 - dd, dd)
    tol, soft = args.keep_tolerance, args.keep_softness
    if soft > 0:
        w = np.clip(1 - (dd - tol) / soft, 0, 1)
    else:
        w = (dd <= tol).astype(np.float64)
    w = np.where(c == 0, 0, w)
    k = (1 - args.keep_amount / 100 * (1 - w))[..., None]
    gray = luminance(f)[..., None]
    return np.clip(np.rint(gray + (f - gray) * k), 0, 255).astype(np.uint8)


def brightness_contrast_lut(brightness: float, contrast: float) -> np.ndarray:
    """Table 0..255 : contraste autour du gris moyen (128), puis luminosité ajoutée
    (les deux de -100 à +100, 0 = inchangé). Même formule que l'éditeur."""
    off = brightness * 1.28          # ±100 -> ±128
    f = 1 + contrast / 100           # +100 = écart au gris doublé, -100 = gris uniforme
    v = np.arange(256, dtype=np.float64)
    # arrondi au plus proche comme Math.round du navigateur (0,5 vers le haut)
    return np.clip(np.floor(f * (v - 128) + 128 + off + 0.5), 0, 255).astype(np.uint8)


# ---- contours : même calcul que l'éditeur interactif ----------------------------
PREVIEW_MAX = 1400  # la détection se fait à la résolution de l'aperçu de l'éditeur


def box_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Flou gaussien approché par 3 passes de flou-boîte (bords répétés)."""
    r = max(1, round(np.sqrt(12 * sigma * sigma / 3 + 1) / 2))
    for _ in range(3):
        for axis in (1, 0):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
            hi = np.take(c, np.arange(2 * r + 1, c.shape[axis]), axis=axis)
            lo = np.take(c, np.arange(0, c.shape[axis] - 2 * r - 1), axis=axis)
            a = ((hi - lo) / (2 * r + 1)).astype(np.float32)
    return a


def edge_mask(src: Image.Image, args) -> np.ndarray:
    """Opacité du trait (0..1) à la taille de `src` : gradient de Sobel de la
    luminosité lissée, seuillé avec une rampe douce, épaissi puis agrandi."""
    W, H = src.size
    s = min(1.0, PREVIEW_MAX / max(W, H))
    w, h = max(1, round(W * s)), max(1, round(H * s))
    small = np.asarray(src.resize((w, h), Image.BICUBIC) if s < 1 else src, dtype=np.float32)
    L = luminance(small)
    if args.edge_smooth > 0.3:
        L = box_blur(L, args.edge_smooth)
    gx = np.zeros_like(L); gy = np.zeros_like(L)
    gx[1:-1, 1:-1] = (L[:-2, 2:] + 2 * L[1:-1, 2:] + L[2:, 2:]) - (L[:-2, :-2] + 2 * L[1:-1, :-2] + L[2:, :-2])
    gy[1:-1, 1:-1] = (L[2:, :-2] + 2 * L[2:, 1:-1] + L[2:, 2:]) - (L[:-2, :-2] + 2 * L[:-2, 1:-1] + L[:-2, 2:])
    g = np.sqrt(gx * gx + gy * gy) / 4
    if args.edge_softness > 0:
        a = np.clip((g - (args.edge_threshold - args.edge_softness / 2)) / args.edge_softness, 0, 1)
    else:
        a = (g >= args.edge_threshold).astype(np.float32)
    a[0, :] = a[-1, :] = 0; a[:, 0] = a[:, -1] = 0
    r = int(args.edge_width // 2)
    for axis in (1, 0):  # épaississement : maximum sur un carré de rayon r
        if r > 0:
            pad = [(0, 0), (0, 0)]; pad[axis] = (r, r)
            p = np.pad(a, pad, mode="edge")
            n = a.shape[axis]
            a = np.max([np.take(p, np.arange(k, k + n), axis=axis) for k in range(2 * r + 1)], axis=0)
    if (w, h) != (W, H):
        m = Image.fromarray((a * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        k = min(3.0, W / w)
        a = np.clip((np.asarray(m, dtype=np.float32) / 255 - 0.5) * k + 0.5, 0, 1)
    return a.astype(np.float32)


def collect(inputs):
    files = []
    for p in map(Path, inputs):
        p = p.expanduser()
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTENSIONS)
        elif p.suffix.lower() in EXTENSIONS:
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="images ou dossiers d'images")
    ap.add_argument("-o", "--output", default="output", help="dossier de sortie (défaut: ./output)")
    ap.add_argument("--mode", choices=["wrap", "rainbow"], default="wrap")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                    help="rotation dans le sens horaire, appliquée avant le recadrage")
    ap.add_argument("--crop", type=float, nargs=4, metavar=("X", "Y", "L", "H"),
                    help="recadrage en fractions 0..1 de l'image (après rotation) : "
                         "coin haut-gauche X Y, largeur L, hauteur H")
    ap.add_argument("--min", type=float, default=0, help="luminosité minimale affectée (0-255)")
    ap.add_argument("--max", type=float, default=255, help="luminosité maximale affectée (0-255)")
    ap.add_argument("--feather", type=float, default=15, help="adoucissement des bords de la plage")
    ap.add_argument("--blur", type=float, default=0, help="flou du masque en pixels")
    ap.add_argument("--strength", type=float, default=1.0, help="intensité 0..1 du mélange")
    ap.add_argument("--gains", type=float, nargs=3, default=[2, 3, 4], metavar=("R", "G", "B"),
                    help="[wrap] multiplicateur par canal (plus grand = plus de bandes)")
    ap.add_argument("--offsets", type=float, nargs=3, default=[0, 85, 170], metavar=("R", "G", "B"),
                    help="[wrap] décalage par canal")
    ap.add_argument("--cycles", type=float, default=3, help="[rainbow] nombre d'arcs-en-ciel sur 0..255")
    ap.add_argument("--phase", type=float, default=0, help="[rainbow] décalage de teinte 0..1")
    ap.add_argument("--color", type=float, nargs=3, default=[1, 1, 1], metavar=("R", "G", "B"),
                    help="multiplicateur de chaque couleur (0 = supprimée, 1 = normal, 2 = doublée)")
    ap.add_argument("--brightness", type=float, default=0, help="luminosité -100..100 (0 = inchangée)")
    ap.add_argument("--contrast", type=float, default=0, help="contraste -100..100 (0 = inchangé)")
    ap.add_argument("--saturation", type=float, default=0, help="saturation -100..100 (-100 = noir et blanc, 0 = inchangée)")
    ap.add_argument("--keep-color", choices=["red", "green", "blue"],
                    help="garde les zones de cette couleur, le reste passe en noir et blanc "
                         "(rouge 0°, vert 110°, bleu 210°)")
    ap.add_argument("--keep-hue", type=float, help="teinte gardée en degrés 0..360 (remplace --keep-color)")
    ap.add_argument("--keep-amount", type=float, default=100, help="désaturation du reste en %% (0..100)")
    ap.add_argument("--keep-tolerance", type=float, default=30, help="tolérance de teinte en degrés")
    ap.add_argument("--keep-softness", type=float, default=20, help="transition de teinte en degrés")
    ap.add_argument("--edges", action="store_true", help="trace un trait aux zones de contraste")
    ap.add_argument("--edge-threshold", type=float, default=12, help="seuil de contraste (bas = plus de traits)")
    ap.add_argument("--edge-smooth", type=float, default=1.5, help="lissage avant détection (ignore les petits détails)")
    ap.add_argument("--edge-width", type=float, default=2, help="épaisseur du trait")
    ap.add_argument("--edge-softness", type=float, default=6, help="douceur du trait")
    ap.add_argument("--edge-opacity", type=float, default=1, help="opacité du trait 0..1")
    ap.add_argument("--edge-color", type=float, nargs=3, default=[0, 0, 0], metavar=("R", "G", "B"),
                    help="couleur du trait (défaut : noir)")
    ap.add_argument("--edge-source", choices=["orig", "result"], default="orig",
                    help="détecter sur la photo d'origine ou sur le résultat avec l'effet")
    ap.add_argument("--symmetry", choices=["none", "lr", "rl", "tb", "bt", "quad", "kaleido"], default="none",
                    help="miroir (lr = gauche copiée à droite, rl, tb = haut copié en bas, bt), 4 quarts ou kaléidoscope")
    ap.add_argument("--kaleido-segments", type=int, default=6, help="[kaleido] nombre de segments")
    ap.add_argument("--kaleido-rotation", type=float, default=0, help="[kaleido] rotation en degrés")
    ap.add_argument("--swirl", type=float, default=0, help="tourbillon en degrés (0 = aucun)")
    ap.add_argument("--bulge", type=float, default=0, help="loupe (+) ou pincement (-), -100..100")
    ap.add_argument("--radius", type=float, default=60, help="rayon du tourbillon et de la loupe en %% du petit côté")
    ap.add_argument("--wave-amplitude", type=float, default=0, help="amplitude des vagues en %% du petit côté")
    ap.add_argument("--wave-length", type=float, default=20, help="longueur d'onde des vagues en %% du petit côté")
    ap.add_argument("--wave-direction", choices=["h", "v", "both"], default="h", help="vagues horizontales, verticales ou les deux")
    ap.add_argument("--center", type=float, nargs=2, default=[50, 50], metavar=("X", "Y"),
                    help="centre des miroirs, du kaléidoscope, du tourbillon et de la loupe, en %%")
    ap.add_argument("--quality", type=int, default=95, help="qualité JPEG")
    args = ap.parse_args()

    files = collect(args.inputs)
    if not files:
        ap.error("aucune image trouvée")

    out_dir = Path(args.output).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, f in enumerate(files, 1):
        with Image.open(f) as img:
            res = process(img, args)
        dest = out_dir / f"{f.stem}_{args.mode}{f.suffix.lower()}"
        if dest.resolve() == f.resolve():
            raise SystemExit(f"refus d'écraser l'original : {f}")
        res.save(dest, quality=args.quality)
        print(f"[{i}/{len(files)}] {f.name} -> {dest}")


if __name__ == "__main__":
    main()
