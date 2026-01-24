import gradio as gr
from ultralytics import YOLO
import pandas as pd
import cv2
import tempfile
import os

MODEL_PATH = r"E:\yolo8_tt100k\runs\detect\train5\weights\best.pt"
model = YOLO(MODEL_PATH)


def detect(image, conf):
    results = model.predict(
        source=image,
        conf=conf,
        imgsz=640,
        verbose=False
    )

    r = results[0]

    annotated_img = r.plot()

    records = []
    if r.boxes is not None:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            confidence = float(box.conf[0])
            records.append({
                "类别": cls_name,
                "置信度": round(confidence, 3)
            })

    df = pd.DataFrame(records)

    # 保存图片用于下载
    tmp_dir = tempfile.mkdtemp()
    save_path = os.path.join(tmp_dir, "result.jpg")
    cv2.imwrite(save_path, annotated_img[:, :, ::-1])  # RGB -> BGR

    return annotated_img, df, save_path


demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="numpy", label="上传图片"),
        gr.Slider(
            minimum=0.05,
            maximum=0.9,
            value=0.25,
            step=0.05,
            label="置信度阈值 (Confidence)"
        )
    ],
    outputs=[
        gr.Image(type="numpy", label="检测结果（已画框）"),
        gr.Dataframe(label="检测结果列表（类别 & 置信度）"),
        gr.File(label="下载检测结果图片")
    ],
    title="🚦 Traffic Sign Detection System (YOLOv8)",
    description=(
        "基于 YOLOv8 的交通标志目标检测系统。\n\n"
        "功能：\n"
        "- 上传图片自动检测交通标志\n"
        "- 支持调整置信度阈值\n"
        "- 展示检测类别与置信度\n"
        "- 支持下载检测结果图片\n"
    )
)

if __name__ == "__main__":
    demo.launch()
