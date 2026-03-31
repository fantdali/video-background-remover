"""Real-time video background remover using MediaPipe Selfie Segmentation"""

import enum
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import cv2
import mediapipe as mp
import numpy as np
import typer

MODEL_URLS = {
    0: (
        "selfie_segmenter.tflite",
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    ),
    1: (
        "selfie_segmenter_landscape.tflite",
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_segmenter_landscape/float16/latest/"
        "selfie_segmenter_landscape.tflite",
    ),
}
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODE_CYCLE = ["blur", "color", "image"]

app = typer.Typer(add_completion=False)


class Mode(str, enum.Enum):
    color = "color"
    image = "image"
    blur = "blur"


# Helpers


def open_video_source(source: str, width: int, height: int) -> cv2.VideoCapture:
    try:
        src: int | str = int(source)
    except ValueError:
        src = source
        if not Path(src).exists():
            raise FileNotFoundError(f"Video file not found: {src}")

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def ensure_model(model_selection: int) -> str:
    MODEL_DIR.mkdir(exist_ok=True)
    name, url = MODEL_URLS[model_selection]
    path = MODEL_DIR / name
    if not path.exists():
        print(f"Downloading model to {path} ...")
        urllib.request.urlretrieve(url, str(path))  # noqa: S310
        print(f"Downloaded ({path.stat().st_size} bytes)")
    return str(path)


def create_segmenter(model_path: str) -> mp.tasks.vision.ImageSegmenter:
    opts = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        output_confidence_masks=True,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    return mp.tasks.vision.ImageSegmenter.create_from_options(opts)


def parse_bg_color(raw: str) -> tuple[int, int, int]:
    try:
        r, g, b = (int(x.strip()) for x in raw.split(","))
        return (b, g, r)  # BGR for OpenCV
    except (ValueError, TypeError):
        print(f"Invalid --bg-color format: {raw}. Using green.")
        return (0, 255, 0)


def load_bg_image(path: str | None, mode: str) -> tuple[str, np.ndarray | None]:
    if mode != "image":
        return mode, None
    if path is None:
        print(
            "Warning: --mode=image but no --bg-image specified. Falling back to blur."
        )
        return "blur", None
    img = cv2.imread(path)
    if img is None:
        print(f"Warning: Cannot load image {path}. Falling back to blur.")
        return "blur", None
    return mode, img


def build_background(
    mode: str,
    frame: np.ndarray,
    bg_color: tuple[int, int, int],
    bg_image: np.ndarray | None,
    blur_strength: int,
) -> np.ndarray:
    h, w = frame.shape[:2]
    if mode == "color":
        return np.full((h, w, 3), bg_color, dtype=np.uint8)
    if mode == "image" and bg_image is not None:
        return cv2.resize(bg_image, (w, h))
    ksize = blur_strength if blur_strength % 2 == 1 else blur_strength + 1
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)


def segment_frame(
    segmenter: mp.tasks.vision.ImageSegmenter,
    frame: np.ndarray,
    timestamp_ms: int,
    threshold: float,
    prev_mask: np.ndarray | None,
) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = segmenter.segment_for_video(mp_image, timestamp_ms)
    raw = result.confidence_masks[0].numpy_view().squeeze()

    mask = np.where(raw > threshold, raw, 0.0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    if prev_mask is not None and prev_mask.shape == mask.shape:
        mask = cv2.addWeighted(mask, 0.6, prev_mask, 0.4, 0.0)
    return mask


def composite(frame: np.ndarray, bg: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[:, :, np.newaxis]
    return (frame * m + bg * (1.0 - m)).astype(np.uint8)


# FPS tracker


@dataclass
class FPSTracker:
    _times: list[float] = field(default_factory=list)
    total_frames: int = 0
    total_time: float = 0.0

    def tick(self, elapsed: float) -> float:
        self._times.append(elapsed)
        if len(self._times) > 30:
            self._times.pop(0)
        self.total_frames += 1
        self.total_time += elapsed
        avg = sum(self._times) / len(self._times)
        return 1.0 / avg if avg > 0 else 0.0

    def summary(self, width: int, height: int) -> None:
        if self.total_frames == 0:
            return
        avg_fps = self.total_frames / self.total_time if self.total_time > 0 else 0
        avg_lat = (self.total_time / self.total_frames) * 1000
        print(f"\n--- Performance Summary ---")
        print(f"Resolution: {width}x{height}")
        print(f"Total frames processed: {self.total_frames}")
        print(f"Average FPS processing: {avg_fps:.1f}")
        print(f"Average latency per frame: {avg_lat:.1f} ms")


# Display / key handling


def draw_fps(frame: np.ndarray, fps: float) -> None:
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        2,
    )


@dataclass
class State:
    mode: str
    threshold: float
    bg_image: np.ndarray | None

    def handle_key(self, key: int) -> bool:
        """Process keypress. Returns True if should quit."""
        if key == ord("q"):
            return True
        if key == ord("m"):
            idx = MODE_CYCLE.index(self.mode)
            self.mode = MODE_CYCLE[(idx + 1) % len(MODE_CYCLE)]
            if self.mode == "image" and self.bg_image is None:
                self.mode = MODE_CYCLE[(idx + 2) % len(MODE_CYCLE)]
            print(f"Switched to mode: {self.mode}")
        elif key in (ord("+"), ord("=")):
            self.threshold = min(1.0, self.threshold + 0.05)
            print(f"Threshold: {self.threshold:.2f}")
        elif key == ord("-"):
            self.threshold = max(0.0, self.threshold - 0.05)
            print(f"Threshold: {self.threshold:.2f}")
        return False


# Main


@app.command()
def main(
    input: Annotated[
        str, typer.Option(help="Camera index or path to video file")
    ] = "0",
    width: Annotated[int, typer.Option(help="Capture width")] = 640,
    height: Annotated[int, typer.Option(help="Capture height")] = 480,
    mode: Annotated[Mode, typer.Option(help="Background mode")] = Mode.blur,
    bg_color: Annotated[
        str, typer.Option(help="Background color as R,G,B")
    ] = "0,255,0",
    bg_image: Annotated[
        str | None, typer.Option(help="Path to background image")
    ] = None,
    blur_strength: Annotated[int, typer.Option(help="Blur kernel size (odd)")] = 21,
    threshold: Annotated[float, typer.Option(help="Mask threshold 0..1")] = 0.5,
    model: Annotated[int, typer.Option(help="0=general, 1=landscape")] = 0,
    no_display: Annotated[
        bool, typer.Option("--no-display", help="Headless mode")
    ] = False,
    output: Annotated[
        str | None, typer.Option(help="Save processed video to file")
    ] = None,
) -> None:
    """Real-time video background removal using MediaPipe Selfie Segmentation"""
    bg_color_bgr = parse_bg_color(bg_color)
    current_mode, bg_img = load_bg_image(bg_image, mode.value)

    cap = open_video_source(input, width, height)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video source opened: {actual_w}x{actual_h}")
    print(f"Mode: {current_mode} | Model: {'landscape' if model == 1 else 'general'}")
    print(f"Threshold: {threshold}")
    print("Press 'q' to quit, 'm' to cycle modes, '+'/'-' to adjust threshold\n")

    segmenter = create_segmenter(ensure_model(model))
    tracker = FPSTracker()
    state = State(mode=current_mode, threshold=threshold, bg_image=bg_img)
    timestamp_ms = 0
    prev_mask: np.ndarray | None = None

    is_file = not input.isdigit()
    source_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0
    frame_delay = 1.0 / source_fps if source_fps > 0 else 0

    writer = None
    if output:
        out_fps = source_fps if source_fps > 0 else 30.0
        writer = cv2.VideoWriter(
            output,
            cv2.VideoWriter_fourcc(*"avc1"),
            out_fps,
            (actual_w, actual_h),
        )
        print(f"Saving output to: {output}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()

            timestamp_ms += 33
            mask = segment_frame(
                segmenter, frame, timestamp_ms, state.threshold, prev_mask
            )
            prev_mask = mask.copy()

            bg = build_background(
                state.mode, frame, bg_color_bgr, state.bg_image, blur_strength
            )
            out = composite(frame, bg, mask)

            if writer is not None:
                writer.write(out)

            elapsed = time.perf_counter() - t0
            fps = tracker.tick(elapsed)

            if not no_display:
                draw_fps(out, fps)
                cv2.imshow("Background Remover", out)
                wait_ms = (
                    max(1, int((frame_delay - elapsed) * 1000))
                    if frame_delay > 0
                    else 1
                )
                key = cv2.waitKey(wait_ms) & 0xFF
                if state.handle_key(key):
                    break
            else:
                if tracker.total_frames % 30 == 0:
                    print(f"Frame {tracker.total_frames}: FPS={fps:.1f}")
                if tracker.total_frames >= 300:
                    break
    finally:
        segmenter.close()
        cap.release()
        if writer is not None:
            writer.release()
            print(f"Saved {tracker.total_frames} frames to {output}")
        if not no_display:
            cv2.destroyAllWindows()

    tracker.summary(actual_w, actual_h)


if __name__ == "__main__":
    app()
