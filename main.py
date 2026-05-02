import cv2
import numpy as np
import os
import time  


CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
COOLDOWN_SECONDS = 5  # Set how many seconds to wait between alerts
last_alert_time = 0   # Keeps track of the last time we spoke

3
with open("/Users/ali05/Desktop/projects/cpp/obj_det_python/scripts/coco.txt", "r") as f:
    classes = [line.strip() for line in f.readlines()]

net = cv2.dnn.readNetFromONNX("/Users/ali05/Desktop/projects/cpp/obj_det_python/scripts/yolov8n.onnx")
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret: break

    # YOLOv8 Pre-processing
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (640, 640), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward() 
    
    # Process output tensor
    output = np.transpose(np.squeeze(outputs))
    rows = output.shape[0]
    boxes, confidences, class_ids = [], [], []

    x_factor = frame.shape[1] / 640
    y_factor = frame.shape[0] / 640

    for i in range(rows):
        classes_scores = output[i][4:]
        max_score = np.amax(classes_scores)
        
        if max_score >= CONFIDENCE_THRESHOLD:
            class_id = np.argmax(classes_scores)
            class_ids.append(class_id)
            confidences.append(max_score)
            
            x, y, w, h = output[i][0], output[i][1], output[i][2], output[i][3]
            left = int((x - 0.5 * w) * x_factor)
            top = int((y - 0.5 * h) * y_factor)
            width = int(w * x_factor)
            height = int(h * y_factor)
            boxes.append([left, top, width, height])

    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONFIDENCE_THRESHOLD, NMS_THRESHOLD)

    # Detection Loop
    for i in indices:
        box = boxes[i]
        name = classes[class_ids[i]]
        
        # Visuals
        cv2.rectangle(frame, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), (0, 255, 255), 2)
        cv2.putText(frame, f"{name} {int(confidences[i]*100)}%", (box[0], box[1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        

        current_time = time.time()
        if name == "person" and (current_time - last_alert_time) > COOLDOWN_SECONDS:
            print("Alert: Person detected!")
            os.system(f"say 'I see a {name}' &") 
            last_alert_time = current_time

    cv2.imshow("OpenCV YOLOv8 Mac", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()