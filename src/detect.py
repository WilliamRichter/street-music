from pathlib import Path

import cv2
import random
import pygame
from ultralytics import YOLO


# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_VIDEO = PROJECT_ROOT / "input" / "sample.mov"
OUTPUT_VIDEO = PROJECT_ROOT / "output" / "tracked.mp4"
SOUND_FILE = PROJECT_ROOT / "assets" / "sound.wav"
PIANO_DIR = PROJECT_ROOT / "assets" / "piano"

pygame.mixer.init()

piano_notes = [
    pygame.mixer.Sound(str(PIANO_DIR / "piano_c.wav")),
    pygame.mixer.Sound(str(PIANO_DIR / "piano_d.wav")),
    pygame.mixer.Sound(str(PIANO_DIR / "piano_e.wav")),
    pygame.mixer.Sound(str(PIANO_DIR / "piano_f.wav")),
    pygame.mixer.Sound(str(PIANO_DIR / "piano_g.wav")),
    pygame.mixer.Sound(str(PIANO_DIR / "piano_a.wav")),
    pygame.mixer.Sound(str(PIANO_DIR / "piano_b.wav")),
]

OUTPUT_VIDEO.parent.mkdir(exist_ok=True)


# Load pretrained YOLO model
model = YOLO("yolo11s.pt")


# Open input video
cap = cv2.VideoCapture(str(INPUT_VIDEO))


if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {INPUT_VIDEO}")


# Read video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Trigger line in middle of video
LINE_X = width // 2

print(f"Video: {width}x{height} @ {fps:.2f} FPS")


#fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# writer = cv2.VideoWriter(
#     str(OUTPUT_VIDEO),
#     fourcc,
#     fps,
#     (width, height),
# )

previous_x = {}

pygame.mixer.init()
crossing_sound = pygame.mixer.Sound(str(SOUND_FILE))
# Process video

while True:
    success, frame = cap.read()

    if not success:
        break

    # Detect + track objects.
    # persist=True keeps track IDs between frames.
    results = model.track(
        frame,
        persist=True,
        conf=0.20,
        classes=[1],
        verbose=False,
    )

    boxes = results[0].boxes

    if boxes.id is not None:
        track_ids = boxes.id.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()

        for track_id, (x1, y1, x2, y2) in zip(track_ids, coordinates):
            center_x = (x1 + x2) / 2

            if track_id in previous_x:
                old_x = previous_x[track_id]


                if old_x > LINE_X >= center_x:
                    note = random.choice(piano_notes)
                    note.play()

            previous_x[track_id] = center_x

    # YOLO creates an annotated version of the frame
    annotated_frame = results[0].plot()

    # Draw line ON the annotated frame
    cv2.line(
        annotated_frame,
        (LINE_X, 0),
        (LINE_X, height),
        (0, 0, 255),
        5,
    )

    # Display the SAME frame
    cv2.imshow("Street Music", annotated_frame)


    cv2.imshow("Street Music", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()

print(f"Finished. Output saved to: {OUTPUT_VIDEO}")