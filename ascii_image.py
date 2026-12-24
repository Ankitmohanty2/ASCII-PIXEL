import argparse
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pygame


ASCII_CHARS = " .:-=+*#%@"
SUPPORTED_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Display an image as coloured ASCII characters."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Path to the image (default: the first source image in the project)",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=260,
        help="Number of ASCII characters across (default: 260)",
    )
    parser.add_argument(
        "--bg",
        choices=("black", "white"),
        default="black",
        help="Background color for rendering (default: black)",
    )
    parser.add_argument(
        "--bw",
        action="store_true",
        help="Render in high-contrast black and white",
    )
    parser.add_argument(
        "--cell-tint",
        type=float,
        default=None,
        help="Subtle background tint per character cell on black bg (0.0-1.0, default: 0.30)",
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Keep outer white border padding instead of cropping it",
    )
    parser.add_argument(
        "--save",
        metavar="OUTPUT",
        help="Save the rendered ASCII image to a file",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Render and save without opening a preview window",
    )
    parser.add_argument(
        "--shake",
        action="store_true",
        help="Animate the rendered ASCII image with a looping shake effect",
    )
    parser.add_argument(
        "--shake-strength",
        type=float,
        default=10.0,
        help="Shake amplitude in pixels (default: 10)",
    )
    return parser.parse_args()


def detect_outer_white_mask(image, gray_thresh=240, sat_thresh=20):
    """Detect neutral white background regions connected to the image border."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    candidate = ((gray >= gray_thresh) & (sat <= sat_thresh)).astype(np.uint8)

    _, labels = cv2.connectedComponents(candidate)
    border_labels = set(
        np.unique(
            np.concatenate(
                [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
            )
        )
    )
    border_labels.discard(0)
    if not border_labels:
        return np.zeros(image.shape[:2], dtype=bool)

    mask = np.isin(labels, list(border_labels))
    # Suppress thin light-gray anti-aliased halos bordering the white background
    dilated = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    halo = dilated & (gray >= 200) & (sat <= 25)
    return mask | halo


def enhance_gray(gray, valid_mask=None):
    """Enhance local contrast and edge sharpness so eyes, sclera, lashes, and glints stay crisp."""
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray)
    gray = cv2.addWeighted(gray, 0.55, clahe_img, 0.45, 0)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    gray = cv2.addWeighted(gray, 2.0, blur, -1.0, 0)

    sample = gray[valid_mask] if (valid_mask is not None and np.any(valid_mask)) else gray
    lo, hi = np.percentile(sample, (1.5, 99.0))
    if hi > lo + 10:
        gray = np.clip((gray.astype(np.float32) - lo) / (hi - lo) * 255.0, 0, 255)
    else:
        gray = gray.astype(np.float32)
    return np.clip(gray, 0, 255).astype(np.uint8)


def build_ascii_surface(
    image,
    columns,
    bg="black",
    cell_tint=None,
    crop_bg=True,
    bw=False,
):
    if cell_tint is None:
        cell_tint = 0.0 if (bw or bg == "white") else 0.30

    src = image
    mask = detect_outer_white_mask(src)
    if crop_bg and np.any(~mask) and np.any(mask):
        ys, xs = np.where(~mask)
        pad = 6
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(src.shape[0], int(ys.max()) + 1 + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(src.shape[1], int(xs.max()) + 1 + pad)
        src = src[y0:y1, x0:x1]
        mask = mask[y0:y1, x0:x1]

    height, width = src.shape[:2]

    font_size = 8 if columns >= 320 else 10
    line_scale = 0.80 if font_size <= 8 else 0.85
    font = pygame.font.SysFont(
        "Consolas,Courier New,DejaVu Sans Mono", font_size, bold=True
    )
    cell_width = font.size("A")[0]
    cell_height = max(1, int(round(font.get_linesize() * line_scale)))
    rows = max(1, int(round(columns * height / width * cell_width / cell_height)))
    y_offset = (cell_height - font.get_linesize()) // 2

    if bw:
        gray_full = enhance_gray(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY), ~mask)
        small_gray = cv2.resize(
            gray_full, (columns, rows), interpolation=cv2.INTER_AREA
        )
        gray = small_gray.astype(np.float32) / 255.0
        rgb = None
    else:
        small = cv2.resize(src, (columns, rows), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    if np.any(mask):
        small_mask = (
            cv2.resize(
                mask.astype(np.float32),
                (columns, rows),
                interpolation=cv2.INTER_AREA,
            )
            > 0.35
        )
    else:
        small_mask = np.zeros((rows, columns), dtype=bool)

    if bg == "white":
        bg_color = (255, 255, 255)
        fg_bw = (0, 0, 0)
        ramp = ASCII_CHARS[::-1]
        tone = np.power(np.clip(gray, 0.0, 1.0), 0.95)
        color_rgb = np.clip(rgb, 0, 255) if rgb is not None else None
    else:
        bg_color = (0, 0, 0)
        fg_bw = (255, 255, 255)
        ramp = ASCII_CHARS
        tone = np.power(np.clip(gray, 0.0, 1.0), 0.92 if bw else 0.78)
        color_rgb = (
            np.clip(np.power(rgb / 255.0, 0.80) * 255.0, 0, 255)
            if rgb is not None
            else None
        )

    surface = pygame.Surface((columns * cell_width, rows * cell_height))
    surface.fill(bg_color)

    max_index = len(ramp) - 1
    if bw:
        glyphs = [font.render(c, True, fg_bw) if c != " " else None for c in ramp]
        blits = []
        for y in range(rows):
            py = y * cell_height + y_offset
            for x in range(columns):
                if small_mask[y, x]:
                    continue
                glyph = glyphs[int(tone[y, x] * max_index)]
                if glyph is not None:
                    blits.append((glyph, (x * cell_width, py)))
        surface.blits(blits)
        return surface

    for y in range(rows):
        for x in range(columns):
            if small_mask[y, x]:
                continue
            r, g, b = color_rgb[y, x]
            ri, gi, bi = int(r), int(g), int(b)
            px = x * cell_width
            py = y * cell_height
            if bg == "black" and cell_tint > 0:
                pygame.draw.rect(
                    surface,
                    (int(ri * cell_tint), int(gi * cell_tint), int(bi * cell_tint)),
                    (px, py, cell_width, cell_height),
                )
            char = ramp[int(tone[y, x] * max_index)]
            if char != " ":
                text = font.render(char, True, (ri, gi, bi))
                surface.blit(text, (px, py + y_offset))

    return surface


def find_default_image(exclude_path=None):
    exclude = Path(exclude_path).resolve() if exclude_path else None
    matches = []
    for pattern in SUPPORTED_EXTENSIONS:
        for path in sorted(Path(".").glob(pattern)):
            if exclude and path.resolve() == exclude:
                continue
            matches.append(path)

    source_matches = [
        path for path in matches if not path.stem.lower().endswith("-ascii")
    ]
    chosen = source_matches or matches
    return str(chosen[0]) if chosen else None


def compute_shake_offset(phase, strength):
    """Compute a smooth, seamlessly looping shake offset + subtle pulse factor."""
    dx = (
        math.sin(phase * 2.0) * 0.50
        + math.sin(phase * 5.0 + 0.8) * 0.35
        + math.cos(phase * 9.0 + 1.7) * 0.20
    ) * strength
    dy = (
        math.cos(phase * 3.0 + 0.4) * 0.40
        + math.sin(phase * 7.0 + 1.2) * 0.25
        + math.sin(phase * 11.0) * 0.15
    ) * (strength * 0.65)
    # Periodic micro-burst intensity for an organic tremor feel
    burst = 0.65 + 0.35 * (0.5 + 0.5 * math.sin(phase * 2.0 - math.pi / 2))
    return int(round(dx * burst)), int(round(dy * burst)), burst


def render_shake_frame(target, base_surface, bg_color, phase, strength, ghost_surface=None):
    """Draw a single shaken frame with a subtle opposite-direction echo/ghost layer."""
    target.fill(bg_color)
    dx, dy, burst = compute_shake_offset(phase, strength)

    if ghost_surface is not None and (abs(dx) >= 2 or abs(dy) >= 2):
        # Soft trailing echo offset opposite the shake direction
        ghost_alpha = int(min(115, max(45, 55 + burst * 50)))
        ghost_surface.set_alpha(ghost_alpha)
        target.blit(ghost_surface, (-int(dx * 0.65), -int(dy * 0.65)))

    target.blit(base_surface, (dx, dy))
    return target


def save_shake_gif(base_surface, output_path, bg_color, strength, frames=30, fps=25):
    """Save a seamlessly looping animated GIF with the shake effect."""
    from PIL import Image

    w, h = base_surface.get_size()
    # Keep GIF crisp while avoiding huge files
    max_gif_w = 1280
    if w > max_gif_w:
        scale = max_gif_w / w
        gif_size = (max_gif_w, max(1, int(round(h * scale))))
        src = pygame.transform.smoothscale(base_surface, gif_size)
        eff_strength = max(2.0, strength * scale)
    else:
        gif_size = (w, h)
        src = base_surface
        eff_strength = strength

    canvas = pygame.Surface(gif_size)
    ghost = src.copy()
    pil_frames = []

    for i in range(frames):
        phase = (i / frames) * math.tau
        render_shake_frame(canvas, src, bg_color, phase, eff_strength, ghost)
        raw = pygame.image.tobytes(canvas, "RGB")
        img = Image.frombytes("RGB", gif_size, raw)
        # Adaptive/grayscale quantization keeps crisp ASCII text and small file size
        pil_frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=32))

    duration_ms = max(20, int(round(1000 / fps)))
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )


def main():
    args = parse_args()
    if args.columns < 1:
        print("Error: --columns must be at least 1")
        return 1
    if args.cell_tint is not None and not (0.0 <= args.cell_tint <= 1.0):
        print("Error: --cell-tint must be between 0.0 and 1.0")
        return 1
    if args.shake_strength < 0:
        print("Error: --shake-strength must be >= 0")
        return 1

    image_path = args.image or find_default_image(args.save)
    if image_path is None:
        print("Error: No image found. Pass an image path as an argument.")
        return 1

    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Cannot open image '{image_path}'")
        return 1

    if args.no_display:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    pygame.init()
    if args.no_display:
        pygame.display.set_mode((1, 1))

    surface = build_ascii_surface(
        image,
        args.columns,
        bg=args.bg,
        cell_tint=args.cell_tint,
        crop_bg=not args.no_crop,
        bw=args.bw,
    )
    bg_color = (255, 255, 255) if args.bg == "white" else (0, 0, 0)

    if args.save:
        save_ext = Path(args.save).suffix.lower()
        try:
            if save_ext == ".gif":
                strength = args.shake_strength if args.shake else 10.0
                save_shake_gif(surface, args.save, bg_color, strength)
            else:
                pygame.image.save(surface, args.save)
            print(f"Saved ASCII image to '{args.save}'")
        except (pygame.error, OSError, ImportError) as exc:
            print(f"Error: Could not save '{args.save}': {exc}")
            pygame.quit()
            return 1

    if args.no_display:
        pygame.quit()
        return 0

    # Fit preview window to the screen while keeping the saved image full-res
    surf_w, surf_h = surface.get_size()
    display_info = pygame.display.Info()
    max_w = max(320, int(display_info.current_w * 0.9))
    max_h = max(240, int(display_info.current_h * 0.85))
    scale = min(1.0, max_w / surf_w, max_h / surf_h)
    win_size = (max(1, int(surf_w * scale)), max(1, int(surf_h * scale)))

    screen = pygame.display.set_mode(win_size)
    title = "ASCII Image (Space: Pause, Esc: Quit)" if args.shake else "ASCII Image"
    pygame.display.set_caption(title)
    display_surface = (
        pygame.transform.smoothscale(surface, win_size) if scale < 1.0 else surface
    )
    ghost_surface = display_surface.copy() if args.shake else None
    eff_strength = args.shake_strength * scale

    if not args.shake:
        screen.blit(display_surface, (0, 0))
        pygame.display.flip()

    running = True
    paused = False
    frame_idx = 0
    loop_frames = 30
    clock = pygame.time.Clock()
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif args.shake and event.key == pygame.K_SPACE:
                    paused = not paused

        if args.shake and not paused:
            phase = (frame_idx / loop_frames) * math.tau
            render_shake_frame(
                screen, display_surface, bg_color, phase, eff_strength, ghost_surface
            )
            pygame.display.flip()
            frame_idx = (frame_idx + 1) % loop_frames

        clock.tick(25 if args.shake else 30)

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
