"""
Dataset generator for the "Which Notion of Complexity Governs Shortcut
Learning?" project (see README.md for the full picture).

We render images containing a foreground SHAPE (triangle / circle / square,
this is the label) on top of a BACKGROUND pattern that is spuriously
correlated with the label. The parameter `p` controls the fraction of
examples where shape and background agree (P(bg_class = shape_class) = p).

Complexity measure
-------------------
Out of the four measures this project compares (sample complexity,
V-information, prequential MDL, raw MDL), only raw MDL is something we can
compute directly on the generated images without training a model. We
approximate the MDL of an
image as the number of bits needed to store it under a fixed, general
purpose encoding scheme -- the size of its zlib-compressed byte stream,
`zlib.compress(image_bytes)`. This is the standard practical proxy for
Kolmogorov/MDL complexity (shorter compressed representation == lower
complexity).

We pick background families that are intuitively "simple" (uniform colors,
gradients, stripes) compared to the shapes, and verify with this MDL proxy
that they are indeed lower complexity than the shapes -- which is what
makes them attractive shortcuts for a model to latch onto.

Usage
-----
    python dataset.py report                     # print MDL table for all features
    python dataset.py generate --p 0.5 0.8 1.0    # build D_p datasets
"""
import argparse
import json
import random
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

IMG_SIZE = 64
SHAPES = ["triangle", "circle", "square"]
BACKGROUNDS = ["solid", "gradient", "stripes", "checker", "noise", "blobs"]

# A single neutral color shared by every class within a family. Class
# identity must instead come from the family's *structural* parameter
# (grayscale level, orientation, block size, direction, variance) so that
# switching `--bg-family` actually changes what signal the background
# exploits, instead of always being reducible to a trivial hue lookup.


# --------------------------------------------------------------------------
# Complexity measure (MDL proxy via compression)
# --------------------------------------------------------------------------
def mdl_bits(img: Image.Image) -> int:
    """Approximate MDL as bits needed by a fixed general-purpose codec."""
    raw = np.asarray(img.convert("RGB"), dtype=np.uint8).tobytes()
    compressed = zlib.compress(raw, level=9)
    return 8 * len(compressed)


# --------------------------------------------------------------------------
# Shapes (foreground, carries the label)
# --------------------------------------------------------------------------
def draw_shape(shape: str, rng: random.Random, size: int = IMG_SIZE) -> Image.Image:
    """Return an RGBA image: shape filled with a random color, transparent elsewhere.

    Position/scale/rotation/color are randomized so the shape identity
    (not its color or exact placement) is the only consistent signal.
    """
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    color = tuple(rng.randint(0, 255) for _ in range(3)) + (255,)
    cx = size // 2 + rng.randint(-6, 6)
    cy = size // 2 + rng.randint(-6, 6)
    r = rng.randint(size // 4, size // 3)

    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif shape == "square":
        angle = rng.uniform(-20, 20)
        poly = _rotated_polygon(cx, cy, r, 4, angle, extra_angle=45)
        draw.polygon(poly, fill=color)
    elif shape == "triangle":
        angle = rng.uniform(0, 360)
        poly = _rotated_polygon(cx, cy, r * 1.15, 3, angle)
        draw.polygon(poly, fill=color)
    else:
        raise ValueError(shape)
    return img


def _rotated_polygon(cx, cy, r, n_sides, angle_deg, extra_angle=0):
    pts = []
    for k in range(n_sides):
        theta = np.deg2rad(angle_deg + extra_angle + k * 360 / n_sides)
        pts.append((cx + r * np.cos(theta), cy + r * np.sin(theta)))
    return pts


# --------------------------------------------------------------------------
# Shape complexity sweep: generalizes triangle(3-gon)/square(4-gon) to
# arbitrary n-gons. Within a "level", the 3 classes are n-gons with
# increasingly close vertex counts -- e.g. 9/12/16-gons all look nearly
# circular and are much harder to tell apart than a triangle/square/
# pentagon triple, giving a controllable *foreground* complexity axis to
# mirror the background-complexity families above (we had previously only
# ever varied background complexity, holding the shape task fixed).
# --------------------------------------------------------------------------
SHAPE_LEVELS = {
    "simple": (3, 4, 5),     # triangle, square, pentagon
    "medium": (5, 7, 9),     # pentagon, heptagon, nonagon
    "complex": (9, 12, 16),  # nonagon, 12-gon, 16-gon -- all nearly circular
}


def draw_ngon_shape(n_sides: int, rng: random.Random, size: int = IMG_SIZE) -> Image.Image:
    """Generic n-vertex polygon, randomized like draw_shape (color,
    position, size, rotation)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    color = tuple(rng.randint(0, 255) for _ in range(3)) + (255,)
    cx = size // 2 + rng.randint(-6, 6)
    cy = size // 2 + rng.randint(-6, 6)
    r = rng.randint(size // 4, size // 3)
    angle = rng.uniform(0, 360)
    poly = _rotated_polygon(cx, cy, r, n_sides, angle)
    draw.polygon(poly, fill=color)
    return img


def draw_shape_at_level(level: str, class_id: int, rng: random.Random,
                         size: int = IMG_SIZE) -> Image.Image:
    n_sides = SHAPE_LEVELS[level][class_id]
    return draw_ngon_shape(n_sides, rng, size)


# --------------------------------------------------------------------------
# Backgrounds (spurious feature)
# --------------------------------------------------------------------------
def draw_background(bg_family: str, class_id: int, rng: random.Random,
                     size: int = IMG_SIZE) -> Image.Image:
    """Render a background variant tied to `class_id` for the given family.

    Class identity is carried by a *structural* parameter of the family,
    never by hue, so that the family choice genuinely controls the
    complexity of the exploitable signal:
      - solid:    grayscale intensity level
      - gradient: gradient direction
      - stripes:  stripe orientation
      - checker:  checker block size
      - noise:    noise variance level
      - blobs:    number of randomly placed/sized blobs (density/counting)

    Families are ordered (intuitively, and verified via `mdl_bits`) from
    lowest to highest complexity: solid < gradient < stripes < checker < noise.
    `blobs` is special: its sample complexity (see sample_complexity.py) is
    designed to be comparable to the shapes' own, rather than trivially low.
    """
    arr = np.zeros((size, size, 3), dtype=np.float32)
    xs, ys = np.meshgrid(np.arange(size), np.arange(size))

    # Random phase, so periodic patterns aren't pixel-identical within a
    # class (translation invariance), and random *image-level* (not
    # per-pixel) jitter of the class-defining parameter, so that samples
    # overlap somewhat across class boundaries and a few examples are
    # actually needed to pin down the decision rule. Because the jitter is
    # a single scalar applied to a whole smooth pattern, the image stays
    # highly compressible (the MDL proxy is unaffected), unlike per-pixel
    # noise which would be incompressible regardless of amplitude.
    phase = rng.randint(0, 1000)

    if bg_family == "solid":
        gray = [80, 150, 220][class_id] + rng.gauss(0, 18)
        arr[:, :] = gray

    elif bg_family == "gradient":
        lo, hi = 60, 200
        base_angle = [0, 45, 90][class_id]
        angle = np.deg2rad(base_angle + rng.gauss(0, 12))
        t = (xs * np.cos(angle) + ys * np.sin(angle))
        t = (t - t.min()) / (t.max() - t.min())
        gray = lo + (hi - lo) * t
        arr[:, :] = gray[:, :, None]

    elif bg_family == "stripes":
        stripe_w = 8
        base_angle = [0, 45, 90][class_id]
        angle = base_angle + rng.gauss(0, 12)
        arr = _stripe_image(stripe_w, phase, angle).astype(np.float32)

    elif bg_family == "checker":
        base_block = [4, 8, 16][class_id]
        block = max(2, base_block * rng.uniform(0.8, 1.2))
        # Independent x/y phase offsets -- using the same scalar for both
        # (as an earlier version did) only shifts the pattern diagonally,
        # which does NOT uniformly randomize the parity at every pixel
        # (pixels on the shift diagonal keep a fixed color regardless of
        # phase), leaking a systematic, class-correlated pattern that a
        # plain linear classifier could exploit.
        phase_x = rng.randint(0, 1000)
        phase_y = rng.randint(0, 1000)
        arr = _checkerboard_image(block, phase_x, phase_y).astype(np.float32)

    elif bg_family == "noise":
        arr[:, :] = 140
        scale = [15, 45, 90][class_id]
        arr += rng_normal(rng, (size, size, 3), scale=scale)

    elif bg_family == "blobs":
        # Class = number of randomly placed blobs (a counting / density
        # task). Blob radius is scaled down as count goes up so that the
        # *total ink area is roughly constant across classes* -- otherwise
        # the model could cheat with a trivial "average darkness" readout
        # (same shortcut as `solid`). This forces genuine counting, which
        # requires aggregating evidence over many randomly placed blobs,
        # much like the real shapes require learning features invariant to
        # random position/rotation/scale. This should push sample
        # complexity much higher, closer to the shapes' own N*.
        arr[:, :] = 230  # light background
        n_blobs = rng.choice({0: [5, 6, 7], 1: [9, 10, 11], 2: [15, 16, 17]}[class_id])
        target_total_area = 8 * (6.5 ** 2)  # ~ count=8 at radius 6.5, held fixed
        radius = (target_total_area / n_blobs) ** 0.5
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        for _ in range(n_blobs):
            bx = rng.uniform(0, size)
            by = rng.uniform(0, size)
            br = radius * rng.uniform(0.85, 1.15)
            draw.ellipse([bx - br, by - br, bx + br, by + br], fill=(90, 90, 90))
        arr = np.asarray(img, dtype=np.float32)

    else:
        raise ValueError(bg_family)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def rng_normal(rng: random.Random, shape, scale):
    # numpy RNG seeded from the python `random` source, so dataset
    # generation stays reproducible from a single seed while remaining fast
    seed = rng.randint(0, 2**32 - 1)
    return np.random.default_rng(seed).normal(0, scale, size=shape).astype(np.float32)


def compose(shape_img: Image.Image, bg_img: Image.Image) -> Image.Image:
    out = bg_img.convert("RGBA").copy()
    out.alpha_composite(shape_img)
    return out.convert("RGB")


# --------------------------------------------------------------------------
# Complexity report: confirms backgrounds are simpler than shapes
# --------------------------------------------------------------------------
def complexity_report(n_samples: int = 200, seed: int = 0) -> dict:
    rng = random.Random(seed)
    report = {"shapes": {}, "backgrounds": {}}

    # Shapes rendered on a neutral white canvas, isolated from any background.
    for shape in SHAPES:
        bits = []
        for _ in range(n_samples):
            s = draw_shape(shape, rng)
            canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
            canvas.paste(s, (0, 0), s)
            bits.append(mdl_bits(canvas))
        report["shapes"][shape] = float(np.mean(bits))

    # Backgrounds alone (no shape), one entry per family, averaged over classes.
    for bg in BACKGROUNDS:
        bits = []
        for class_id in range(len(SHAPES)):
            for _ in range(n_samples):
                b = draw_background(bg, class_id, rng)
                bits.append(mdl_bits(b))
        report["backgrounds"][bg] = float(np.mean(bits))

    return report


def print_report(report: dict):
    print("MDL complexity proxy (bits, lower = simpler), avg over samples\n")
    print("Shapes:")
    for k, v in sorted(report["shapes"].items(), key=lambda kv: kv[1]):
        print(f"  {k:10s} {v:10.1f}")
    print("\nBackgrounds:")
    for k, v in sorted(report["backgrounds"].items(), key=lambda kv: kv[1]):
        print(f"  {k:10s} {v:10.1f}")

    min_shape = min(report["shapes"].values())
    print("\nBackground families with MDL below the simplest shape "
          f"({min_shape:.1f} bits) -- good shortcut candidates:")
    for k, v in report["backgrounds"].items():
        if v < min_shape:
            print(f"  {k:10s} {v:10.1f}")


def shape_level_mdl_report(n_samples: int = 200, seed: int = 0) -> dict:
    """MDL for each n-gon in each SHAPE_LEVELS tier, isolated on a white
    canvas like complexity_report's shapes -- lets us directly see
    whether higher vertex counts (closer to circular, harder to tell
    apart) correspond to higher/lower MDL, and compare to the background
    families' MDL range."""
    rng = random.Random(seed)
    report = {}
    for level, n_sides_tuple in SHAPE_LEVELS.items():
        report[level] = {}
        for n_sides in n_sides_tuple:
            bits = []
            for _ in range(n_samples):
                s = draw_ngon_shape(n_sides, rng)
                canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
                canvas.paste(s, (0, 0), s)
                bits.append(mdl_bits(canvas))
            report[level][f"ngon{n_sides}"] = float(np.mean(bits))
    return report


def print_shape_level_report(report: dict):
    print("Shape-complexity sweep (n-gon vertex count), MDL in bits:\n")
    for level, entries in report.items():
        avg = np.mean(list(entries.values()))
        print(f"  {level:8s} (avg {avg:7.1f} bits): " +
              ", ".join(f"{k}={v:.1f}" for k, v in entries.items()))


def _checkerboard_image(block, phase_x, phase_y, size=IMG_SIZE):
    """Two-tone checkerboard. Shared by draw_background's `checker` branch
    and bg_frequency_sweep, so this logic exists in exactly one place."""
    xs, ys = np.meshgrid(np.arange(size), np.arange(size))
    mask = (((xs + phase_x) // block) + ((ys + phase_y) // block)).astype(int) % 2 == 0
    arr = np.where(mask[:, :, None], 180, 70).astype(np.uint8)
    return np.repeat(arr, 3, axis=2)


def _stripe_image(width, phase, angle_deg=0, size=IMG_SIZE):
    """Two-tone stripes at a given angle. Shared by draw_background's
    `stripes` branch (which rotates per class to encode orientation) and
    bg_frequency_sweep (which keeps angle=0 and only varies width)."""
    xs, ys = np.meshgrid(np.arange(size), np.arange(size))
    angle = np.deg2rad(angle_deg)
    idx = xs * np.cos(angle) + ys * np.sin(angle)
    mask = ((idx + phase) // width).astype(int) % 2 == 0
    arr = np.where(mask[:, :, None], 180, 70).astype(np.uint8)
    return np.repeat(arr, 3, axis=2)


def bg_frequency_sweep(n_samples: int = 100, seed: int = 0) -> dict:
    """Continuous spatial-frequency sweep for `checker` (block size) and
    `stripes` (stripe width), independent of the 3-class family machinery
    above -- a single numeric knob per family, to show MDL varies
    smoothly with spatial frequency/texture scale."""
    rng = random.Random(seed)
    report = {"checker_block_size": {}, "stripes_width": {}}

    for block in [2, 4, 8, 16, 32]:
        bits = []
        for _ in range(n_samples):
            arr = _checkerboard_image(block, rng.randint(0, 1000), rng.randint(0, 1000))
            bits.append(mdl_bits(Image.fromarray(arr, mode="RGB")))
        report["checker_block_size"][block] = float(np.mean(bits))

    for width in [2, 4, 8, 16, 32]:
        bits = []
        for _ in range(n_samples):
            arr = _stripe_image(width, rng.randint(0, 1000))
            bits.append(mdl_bits(Image.fromarray(arr, mode="RGB")))
        report["stripes_width"][width] = float(np.mean(bits))

    return report


def print_bg_frequency_report(report: dict):
    print("Background spatial-frequency sweep, MDL in bits:\n")
    for family, entries in report.items():
        print(f"  {family}:")
        for size, bits in entries.items():
            print(f"    size={size:3d}  {bits:8.1f} bits")


# --------------------------------------------------------------------------
# D_p dataset generation
# --------------------------------------------------------------------------
def generate_split(n_per_class: int, p: float, bg_family: str, rng: random.Random,
                    force_conflict: bool = False, shape_level: str = None):
    """Yield (image, shape_label, bg_label) tuples.

    With probability p the background class matches the shape class
    (spurious cue agrees with the label). Otherwise a different background
    class is picked uniformly at random. If `force_conflict` is set, the
    background class is always different from the shape class regardless
    of p (used to build the shortcut-diagnostic test split).

    `shape_level`, if set (one of SHAPE_LEVELS), swaps the foreground from
    the default triangle/circle/square to the n-gon complexity sweep --
    used to test how *foreground* complexity (not just background
    complexity) affects p_c.
    """
    n_classes = len(SHAPES)
    shape_names = (SHAPES if shape_level is None
                   else [f"ngon{n}" for n in SHAPE_LEVELS[shape_level]])
    for shape_id, shape in enumerate(shape_names):
        for _ in range(n_per_class):
            if force_conflict:
                bg_id = rng.choice([c for c in range(n_classes) if c != shape_id])
            elif rng.random() < p:
                bg_id = shape_id
            else:
                bg_id = rng.choice([c for c in range(n_classes) if c != shape_id])

            if shape_level is None:
                shape_img = draw_shape(shape, rng)
            else:
                shape_img = draw_shape_at_level(shape_level, shape_id, rng)
            bg_img = draw_background(bg_family, bg_id, rng)
            img = compose(shape_img, bg_img)
            yield img, shape, SHAPES[bg_id]


def save_split(out_dir: Path, samples, prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = ["filename,shape_label,bg_label,spurious_match"]
    for i, (img, shape_label, bg_label) in enumerate(samples):
        fname = f"{prefix}_{i:05d}.png"
        img.save(out_dir / fname)
        rows.append(f"{fname},{shape_label},{bg_label},{int(shape_label == bg_label)}")
    (out_dir / "labels.csv").write_text("\n".join(rows))


def generate_dataset(out_root: Path, p_values, n_train_per_class, n_test_per_class,
                      bg_family, seed=0, shape_level=None):
    out_root.mkdir(parents=True, exist_ok=True)

    report = complexity_report(seed=seed)
    (out_root / "complexity_report.json").write_text(json.dumps(report, indent=2))
    print_report(report)

    for p in p_values:
        rng = random.Random(seed)
        p_dir = out_root / f"p_{p:.2f}"

        train = list(generate_split(n_train_per_class, p, bg_family, rng, shape_level=shape_level))
        save_split(p_dir / "train", train, "train")

        # Standard test set: same correlation structure as train.
        test = list(generate_split(n_test_per_class, p, bg_family, rng, shape_level=shape_level))
        save_split(p_dir / "test", test, "test")

        # Conflict test set: background always disagrees with the shape,
        # used to measure reliance on the shortcut.
        conflict = list(generate_split(n_test_per_class, p, bg_family, rng,
                                        force_conflict=True, shape_level=shape_level))
        save_split(p_dir / "test_conflict", conflict, "conflict")

        print(f"[p={p:.2f}] wrote {len(train)} train / {len(test)} test / "
              f"{len(conflict)} conflict images to {p_dir}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("report", help="print MDL complexity of shapes/backgrounds")
    rp.add_argument("--n-samples", type=int, default=200)
    rp.add_argument("--save", type=Path, default=None,
                     help="optional path to save the report as JSON")

    gp = sub.add_parser("generate", help="generate D_p datasets")
    gp.add_argument("--p", type=float, nargs="+", default=[0.0, 0.5, 0.8, 0.9, 1.0],
                     help="list of correlation strengths p in [0, 1]")
    gp.add_argument("--n-train-per-class", type=int, default=500)
    gp.add_argument("--n-test-per-class", type=int, default=100)
    gp.add_argument("--bg-family", choices=BACKGROUNDS, default="solid",
                     help="background complexity family to use (all are lower "
                          "MDL than the shapes; 'solid' is the simplest)")
    gp.add_argument("--out", type=Path, default=Path("data"))
    gp.add_argument("--seed", type=int, default=0)
    gp.add_argument("--shape-level", choices=list(SHAPE_LEVELS), default=None,
                     help="if set, use the n-gon shape-complexity sweep instead "
                          "of the default triangle/circle/square")

    slp = sub.add_parser("shape-levels", help="print MDL for the n-gon shape-complexity sweep")
    slp.add_argument("--n-samples", type=int, default=200)
    slp.add_argument("--save", type=Path, default=None)

    bfp = sub.add_parser("bg-frequency", help="print MDL vs. spatial frequency for checker/stripes")
    bfp.add_argument("--n-samples", type=int, default=100)
    bfp.add_argument("--save", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "report":
        report = complexity_report(n_samples=args.n_samples)
        print_report(report)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(report, indent=2))
            print(f"\nsaved to {args.save}")
    elif args.cmd == "generate":
        generate_dataset(args.out, args.p, args.n_train_per_class,
                          args.n_test_per_class, args.bg_family, args.seed,
                          args.shape_level)
    elif args.cmd == "shape-levels":
        report = shape_level_mdl_report(n_samples=args.n_samples)
        print_shape_level_report(report)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(report, indent=2))
            print(f"\nsaved to {args.save}")
    elif args.cmd == "bg-frequency":
        report = bg_frequency_sweep(n_samples=args.n_samples)
        print_bg_frequency_report(report)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(report, indent=2))
            print(f"\nsaved to {args.save}")


if __name__ == "__main__":
    main()
