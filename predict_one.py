from ultralytics import YOLO

model = YOLO(r"E:\yolo8_tt100k\runs\detect\train5\weights\best.pt")

model.predict(
    source=r"E:\yolo8_tt100k\dataes\images\val",
    save=True,
    conf=0.25
)
