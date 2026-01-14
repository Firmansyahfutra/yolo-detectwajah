from ultralytics import YOLO
import cv2

# 1. Load model hasil training
model = YOLO("runs/detect/train3/weights/best.pt")

# 2. Buka webcam (0 = webcam default)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Webcam tidak bisa dibuka")
    exit()

print("✅ Webcam aktif, tekan 'q' untuk keluar")

# 3. Loop realtime
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Gagal membaca frame")
        break

    # 4. Deteksi
    results = model.predict(
        source=frame,
        conf=0.5,      # threshold confidence
        imgsz=640,
        device="cpu"   # karena tidak pakai CUDA
    )

    # 5. Gambar bounding box
    annotated_frame = results[0].plot()

    # 6. Tampilkan
    cv2.imshow("YOLOv8 Webcam Detection", annotated_frame)

    # 7. Keluar dengan tombol q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 8. Cleanup
cap.release()
cv2.destroyAllWindows()
