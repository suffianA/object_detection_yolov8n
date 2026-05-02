# YOLOv8 Object Detection with Python

A Python implementation for object detection using YOLOv8. This repository contains the core logic for running inference and scripts to export models to different formats.

## **Project Structure**

*   **`main.py`**: Running object detection inference.
*   **`scripts/`**:
    *   **`export_model.py`**: Utility script to convert PyTorch (.pt) models to ONNX formatting.
    *   **`coco.txt`**: Contains the class names for the COCO dataset used by the model.

---

## **Setup & Installation**

1.  **Clone the repository**:
    ```bash
    git clone [https://github.com/your-username/obj_det_python.git](https://github.com/your-username/obj_det_python.git)
    cd obj_det_python
    ```

2.  **Create a virtual environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install ultralytics opencv-python
    ```

---

## **Usage**

### **Exporting the Model**
To convert the default YOLOv8 weights to ONNX format, run:
```bash
python scripts/export_model.py
