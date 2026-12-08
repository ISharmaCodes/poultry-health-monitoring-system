from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.track(
    source="test_birds.mp4",
    tracker="bytetrack.yaml",
    persist=True,
    stream=True,
    save=True,
    conf=0.25
)

for frame_number, result in enumerate(results):

    if result.boxes is None:
        continue

    if result.boxes.id is None:
        continue

    for box, track_id, confidence, class_id in zip(
        result.boxes.xyxy.cpu().tolist(),
        result.boxes.id.int().cpu().tolist(),
        result.boxes.conf.cpu().tolist(),
        result.boxes.cls.int().cpu().tolist()
    ):

        class_name = result.names[class_id]

        if class_name == "bird":
            print(
                f"Frame {frame_number + 1} | "
                f"Bird ID: {track_id} | "
                f"Confidence: {confidence:.2f} | "
                f"BBox: {box}"
            )

print("Tracking complete.")