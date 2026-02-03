
from ultralytics import YOLO

model = YOLO(r"/root/autodl-tmp/yolov8-1/ultralytics/cfg/models/v8/yolov8n-EMA-CARAFE-layer.yaml")

results = model.train(data=r"/root/autodl-tmp/yolov8-1/ludou/ludou.yaml", imgsz=640,cache=True,epochs=300, batch=16, device=0, optimizer="Adamax", workers=12)
metrics=model.val()