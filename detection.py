import cv2 as cv
import easyocr
import numpy as np

video_path = "data/plate_test.mp4"   # sửa nếu cần
cap = cv.VideoCapture(video_path)

reader = easyocr.Reader(['en'], gpu=False)

frame_count = 0

def crop_plate(img, x, y, w, h, pad=10):
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(img.shape[1], x + w + pad)
    y2 = min(img.shape[0], y + h + pad)
    return img[y1:y2, x1:x2]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    orig = frame.copy()

    # Tiền xử lý mạnh hơn
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    gray = cv.equalizeHist(gray)                    # tăng contrast
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    
    # Threshold
    _, binary = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

    # Morphology
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (4, 4))
    closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)
        aspect_ratio = w / float(h)
        area_ratio = (w * h) / (frame.shape[0] * frame.shape[1])

        # Điều kiện nới lỏng hơn cho video này
        if (1.8 < aspect_ratio < 6.0) and (0.0005 < area_ratio < 0.012) and h > 30:
            
            # Vẽ khung xanh
            cv.rectangle(orig, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # OCR thường xuyên hơn + debug
            if frame_count % 3 == 0:
                plate = crop_plate(frame, x, y, w, h)
                gray_plate = cv.cvtColor(plate, cv.COLOR_BGR2GRAY)
                gray_plate = cv.resize(gray_plate, None, fx=2.0, fy=2.0, interpolation=cv.INTER_CUBIC)
                
                # Thêm sharpen
                kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                gray_plate = cv.filter2D(gray_plate, -1, kernel)

                _, plate_bin = cv.threshold(gray_plate, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

                results = reader.readtext(plate_bin, allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ', detail=1)

                for (bbox, text, conf) in results:
                    if conf > 0.35:        # hạ ngưỡng để dễ detect hơn
                        text = text.strip().upper().replace(" ", "")
                        print(f"Frame {frame_count} | Plate: {text} | Conf: {conf:.3f}")
                        cv.putText(orig, text, (x, y-15), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    cv.imshow("License Plate Detection", orig)

    key = cv.waitKey(1) & 0xFF
    if key == 27:      # ESC để thoát
        break
    elif key == ord('p'):   # P để pause
        cv.waitKey(0)

cap.release()
cv.destroyAllWindows()