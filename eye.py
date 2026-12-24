import argparse
import sys

import cv2
import numpy as np
import pygame


VIDEO_PATH = "eyes.mp4"
DEFAULT_COLS = 260
ASCII_CHARS = " .:-=+*#%@"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Play a video as smooth black-and-white ASCII art."
    )
    parser.add_argument(
        "video",
        nargs="?",
        default=VIDEO_PATH,
        help=f"Path to the video file (default: {VIDEO_PATH})",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=DEFAULT_COLS,
        help=f"Number of ASCII characters across (default: {DEFAULT_COLS})",
    )
    parser.add_argument(
        "--bg",
        choices=("black", "white"),
        default="black",
        help="Background color (default: black)",
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Keep letterbox bars instead of auto-cropping them",
    )
    return parser.parse_args()


def detect_outer_white_mask(gray, gray_thresh=238):
    """Detect outer white background connected to the frame border."""
    candidate = (gray >= gray_thresh).astype(np.uint8)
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
        return np.zeros(gray.shape[:2], dtype=bool)
    mask = np.isin(labels, list(border_labels))
    dilated = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return mask | (dilated & (gray >= 205))


def detect_letterbox_crop(cap, samples=16, black_thresh=12, white_thresh=235):
    """Find the active region across sampled frames, supporting black or white bars."""
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        return None, False

    indices = np.linspace(
        0, max(0, total_frames - 1), min(samples, total_frames), dtype=int
    )
    max_gray = None
    min_gray = None
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        max_gray = gray if max_gray is None else np.maximum(max_gray, gray)
        min_gray = gray if min_gray is None else np.minimum(min_gray, gray)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if max_gray is None or min_gray is None:
        return None, False

    h, w = max_gray.shape[:2]
    edge_samples = np.concatenate([
        min_gray[0, :], min_gray[-1, :], min_gray[:, 0], min_gray[:, -1]
    ])
    is_white_border = float(np.median(edge_samples)) >= white_thresh

    if is_white_border:
        # Keep rows/cols that contain real non-white content (even thin floral tips)
        active = min_gray < white_thresh
        ys = np.where(active.sum(axis=1) > max(2, int(w * 0.005)))[0]
        xs = np.where(active.sum(axis=0) > max(2, int(h * 0.005)))[0]
    else:
        ys = np.where(max_gray.mean(axis=1) > black_thresh)[0]
        xs = np.where(max_gray.mean(axis=0) > black_thresh)[0]

    if ys.size == 0 or xs.size == 0:
        return None, is_white_border

    pad = 4 if is_white_border else 0
    y0 = max(0, int(ys[0]) - pad)
    y1 = min(h, int(ys[-1]) + 1 + pad)
    x0 = max(0, int(xs[0]) - pad)
    x1 = min(w, int(xs[-1]) + 1 + pad)
    return (y0, y1, x0, x1), is_white_border


def enhance_gray(gray, clahe, valid_mask=None):
    """Boost local contrast and edge sharpness so eyes, sclera, lashes, and glints stay crisp."""
    clahe_img = clahe.apply(gray)
    gray = cv2.addWeighted(gray, 0.55, clahe_img, 0.45, 0)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    gray = cv2.addWeighted(gray, 1.9, blur, -0.9, 0)

    sample = gray[valid_mask] if (valid_mask is not None and np.any(valid_mask)) else gray
    lo, hi = np.percentile(sample, (1.5, 99.0))
    if hi > lo + 10:
        gray = np.clip((gray.astype(np.float32) - lo) / (hi - lo) * 255.0, 0, 255)
    else:
        gray = gray.astype(np.float32)
    # Slightly darker midtones so skin shades smoothly while eye whites & catchlights pop
    return np.clip(np.power(gray / 255.0, 1.08) * 255.0, 0, 255).astype(np.uint8)


def main():
    args = parse_args()
    if args.columns < 1:
        print("Error: --columns must be at least 1")
        return 1

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: Cannot open video '{args.video}'!")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    crop, is_white_border = (
        (None, False) if args.no_crop else detect_letterbox_crop(cap)
    )
    ok, frame = cap.read()
    if not ok:
        print("No frames found!")
        cap.release()
        return 1

    if crop is not None:
        y0, y1, x0, x1 = crop
        frame = frame[y0:y1, x0:x1]

    h, w = frame.shape[:2]

    pygame.init()
    font = pygame.font.SysFont("Consolas,Courier New,DejaVu Sans Mono", 10, bold=True)
    cell_w = font.size("A")[0]
    cell_h = max(1, int(round(font.get_linesize() * 0.85)))
    y_offset = (cell_h - font.get_linesize()) // 2
    rows = max(1, int(round(args.columns * h / w * cell_w / cell_h)))

    surf_w = args.columns * cell_w
    surf_h = rows * cell_h

    # Pre-render glyphs once for smooth 30+ FPS batch blitting
    white_bg = args.bg == "white"
    fg_color = (0, 0, 0) if white_bg else (255, 255, 255)
    bg_color = (255, 255, 255) if white_bg else (0, 0, 0)
    ramp = ASCII_CHARS[::-1] if white_bg else ASCII_CHARS
    glyphs = [font.render(ch, True, fg_color) if ch != " " else None for ch in ramp]
    max_index = len(ramp) - 1

    # Fit window to the monitor while keeping the render wide and crisp
    info = pygame.display.Info()
    max_w = max(320, int(info.current_w * 0.92))
    max_h = max(240, int(info.current_h * 0.85))
    scale = min(1.0, max_w / surf_w, max_h / surf_h)
    win_size = (max(1, int(surf_w * scale)), max(1, int(surf_h * scale)))

    screen = pygame.display.set_mode(win_size)
    pygame.display.set_caption("ASCII Video Player (Space: Pause, R: Restart, Esc: Quit)")
    canvas = pygame.Surface((surf_w, surf_h)) if scale < 1.0 else screen

    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    clock = pygame.time.Clock()
    row_ys = [y * cell_h + y_offset for y in range(rows)]
    col_xs = [x * cell_w for x in range(args.columns)]

    paused = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                    if ok and crop is not None:
                        frame = frame[y0:y1, x0:x1]

        if not paused:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bg_mask = detect_outer_white_mask(gray) if is_white_border else None
            valid_mask = (~bg_mask) if bg_mask is not None else None
            enhanced = enhance_gray(gray, clahe, valid_mask)
            if bg_mask is not None:
                enhanced[bg_mask] = 255 if white_bg else 0

            small = cv2.resize(enhanced, (args.columns, rows), interpolation=cv2.INTER_AREA)
            indices = (small.astype(np.int32) * max_index) // 255

            canvas.fill(bg_color)
            blits = [
                (glyphs[idx], (col_xs[x], py))
                for py, row in zip(row_ys, indices)
                for x, idx in enumerate(row)
                if glyphs[idx] is not None
            ]
            canvas.blits(blits)

            if scale < 1.0:
                pygame.transform.smoothscale(canvas, win_size, screen)
            pygame.display.flip()

            ok, next_frame = cap.read()
            if not ok:
                # Loop seamlessly back to frame 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, next_frame = cap.read()
            if ok:
                frame = next_frame[y0:y1, x0:x1] if crop is not None else next_frame

        clock.tick(fps)

    cap.release()
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
