from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="data.yaml",     # ✅ PATH BENAR
        epochs=50,
        imgsz=640,
        batch=8,
        device="cpu",
        name="train2"
    )

if __name__ == "__main__":
    main()
