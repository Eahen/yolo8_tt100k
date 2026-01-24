from ultralytics import YOLO

if __name__ == "__main__":

    model = YOLO("yolov8n.pt")

    model.train(
        data="my_data.yaml",
        epochs=30,     # 控制在 1–2 小时内
        imgsz=640,
        batch=16,
        workers=4
    )
