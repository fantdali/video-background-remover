# Background Removal in Real Time

An application for removing and replacing the background of a video stream in real time on CPU using MediaPipe Selfie Segmentation.

## Selected Solution

**[MediaPipe Selfie Segmentation](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter)**

## Architecture Description

MediaPipe Selfie Segmentation is based on a **MobileNetV3-based encoder-decoder CNN architecture**.

## Running

### Local (with uv, any platform)

```bash
# Install dependencies
uv sync

# Show available options
uv main.py --help

# Run with webcam
uv main.py

# Replace background with a color
uv main.py --mode color --bg-color "0,128,255"

# Replace background with an image
uv main.py --mode image --bg-image background.jpg

# Run with a video file
uv main.py --input ./video/original.mp4

# Headless mode (benchmark without window)
uv main.py --no-display

# Save result to a video file
uv run main.py --input ./video/original.mp4 --output ./video/processed.mp4

# Add audio from the original video to the result
ffmpeg -i ./video/processed.mp4 -i ./video/original.mp4 -c:v copy -c:a aac -map 0:v:0 -map 1:a:0 ./video/result.mp4
```

### Docker (Linux only)

```bash
# Build image
docker compose build

# Run with GUI (Linux with X11, uses /dev/video0 for webcam)
xhost +local:docker
docker compose run webcam

# Headless benchmark
docker compose up benchmark
```

### Shortcuts

- **q** — quit
- **m** — switch background mode (blur - color - image - …)
- **+ / -** — adjust segmentation threshold

## Results

- **Resolution**: 640×480
- **FPS**: 130 FPS on webcam video
- **Device**: Apple M4 Pro
- **Quality**: Smooth segmentation boundaries, minimal mask flickering between frames

## Demo

- [Original](./video/goat_original.mp4)
- [Processed](./video/goat_result.mp4)
