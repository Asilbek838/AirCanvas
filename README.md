# AirCanvas

Draw in the air using a webcam, thumb, and index finger pinch.

## Features
- Live webcam feed
- Pinch to draw
- Release to stop drawing
- Multiple colors
- Clear canvas with `c`
- Quit with `q`

## Tech Stack
- Python
- OpenCV
- MediaPipe Hands
- NumPy

## Controls
- Pinch thumb + index finger: draw
- `1`, `2`, `3`, `4` : change color
- `c`: clear canvas
- `q`: quit

## Notes
- Good lighting improves hand detection.
- If drawing flickers, increase `PINCH_THRESHOLD`.
- Strokes are stored on a persistent canvas so they do not disappear when the hand moves away.
