from ultralytics import YOLO
import os

model = YOLO('yolov8n.pt')

script_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(script_dir, '../resources/yolov8x.onnx')

model.export(format='onnx', opset=12) 

print(f"Model exported to: {output_path}")