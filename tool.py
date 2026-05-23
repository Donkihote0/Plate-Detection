from ultralytics import YOLO
import os
import easyocr
import cv2
import numpy as np
from PIL import Image
import time
import re

DEBUG_DIR = "preprocess_image" # thư mục lưu trữ ảnh qua các bước xử lý
os.makedirs(DEBUG_DIR, exist_ok=True)

# Load Yolo
model_path = 'models/yolo/best.pt'
license_plate_detector = YOLO(model_path)

# Nhận diện biển số xe
def detect_license_plate(img_bgr, conf_thres=0.5):
    results = license_plate_detector.predict(img_bgr, conf=conf_thres, verbose=False)
    bboxes = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            bboxes.append((x1, y1, x2, y2))

    return bboxes

# cắt biển
def crop_license_plate(img_bgr, bbox):
    x1, y1, x2, y2 = bbox
    cropped = img_bgr[y1:y2, x1:x2]
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.imwrite(os.path.join(DEBUG_DIR, '_0_plate_detective.jpg'), img_bgr)
    try:
        cv2.imwrite(os.path.join(DEBUG_DIR, "crop.jpg"), cropped)
    except Exception as e:
        print(f"Lỗi: {e}")
    return cropped

# Clean bbox về dạng tuple int (phòng lỗi)
def clean_bbox(bbox):
    if isinstance(bbox, str):
        bbox = bbox.replace(",", " ").split()
        bbox = list(map(float, bbox))

    if isinstance(bbox, np.ndarray):
        bbox = bbox.tolist()

    if isinstance(bbox, list):
        bbox = [int(float(x)) for x in bbox]

    return tuple(bbox)

# Tiền xử lý ảnh
def preprocess_variants(img, resize_h=320):
    """danh sách các bước tiền xử lý"""
    h, w = img.shape[:2]
    new_w = int(w * (resize_h / h))
    img = cv2.resize(img, (new_w, resize_h))
    try:
        cv2.imwrite(os.path.join(DEBUG_DIR, '_1_resize.jpg'), img)
    except Exception:
        pass
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    try:
        cv2.imwrite(os.path.join(DEBUG_DIR, '_2_gray.jpg'), gray)
    except Exception:
        pass
    variants = []
    # Variant 1: Original grayscale
    variants.append(("gray_only", gray.copy()))
    # Variant 2: CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_gray = clahe.apply(gray)
    variants.append(("clahe", clahe_gray.copy()))
    try:
        cv2.imwrite(os.path.join(DEBUG_DIR, '_3_clahe.jpg'), clahe_gray)
    except Exception:
        pass
    # Variant 3: CLAHE + normalize
    clahe_norm = cv2.normalize(clahe_gray, None, 0, 255, cv2.NORM_MINMAX)
    variants.append(("clahe_norm", clahe_norm))
    try:
        cv2.imwrite(os.path.join(DEBUG_DIR, '_4_norm.jpg'), clahe_norm)
    except Exception:
        pass
    # Variant 4: Adaptive threshold
    thr = cv2.adaptiveThreshold(clahe_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
    variants.append(("adaptive_thresh", thr))
    try:
        cv2.imwrite(os.path.join(DEBUG_DIR, '_5_thresh.jpg'), thr)
    except Exception:
        pass
    # Variant 5: Invert
    inv_gray = cv2.bitwise_not(gray)
    clahe_inv = clahe.apply(inv_gray)
    variants.append(("invert_clahe", clahe_inv))
    return variants

def preprocess_image(img, resize_h=320):
    """Tiền xử lý mặc định"""
    h, w = img.shape[:2]
    new_w = int(w * (resize_h / h))
    img = cv2.resize(img, (new_w, resize_h))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return gray

# OCR
reader = easyocr.Reader(['en'], gpu=True)

def recognize_license_plate_ocr(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Không đọc được ảnh:", image_path)
        return []

    results = license_plate_detector(img)
    detected_texts = []

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            cropped = img[y1:y2, x1:x2]

            if cropped.size == 0:
                continue

            pil_img = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))

            ocr_results = reader.readtext(np.array(pil_img))

            plate_text = ""
            for (bbox, text, prob) in ocr_results:
                if prob > 0.5:
                    plate_text += text.replace(" ", "").upper()

            if plate_text:
                detected_texts.append({
                    "bbox": [x1, y1, x2, y2],
                    "text": plate_text,
                    "confidence": prob
                })

    return detected_texts


VALID_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-."

def clean_plate_text(text):
    text = text.upper()
    return "".join([c for c in text if c in VALID_CHARS])

def correct_ocr_errors(text):
    """Sửa 1 số ký tự dễ bị nhầm sang nhau"""
    mapping = {'O': '0', 'I': '1', 'S': '5', 'Z': '2', "T": "1", "L": "4"}
    corrected = ""
    index = 0
    for ch in text.upper():
        if ch in mapping and index > 3:
            corrected += mapping[ch]
        else:
            corrected += ch
        index = index + 1
    return corrected

def is_valid_vietnamese_plate(text):
    """
    Kiểm tra form biển VN:
    - NN-TTNNN.NN (2 digits - 2 letters + 3 digits . 2 digits)
    - NN-TNNNN.NN (2 digits - 1 letter + 4 digits . 2 digits)  
    - NNT-NNN.NN (2 digits + 1 letter - 3 digits . 2 digits)
    với N = digit, T = letter
    """
    import re
    
    text = text.upper().strip()
    
    # Pattern 1: NN-TTNNN.NN
    if re.match(r'^\d{2}-[A-Z]{2}\d{3}\.\d{2}$', text):
        return True
    
    # Pattern 2: NN-TNNNN.NN
    if re.match(r'^\d{2}-[A-Z]\d{4}\.\d{2}$', text):
        return True
    
    # Pattern 3: NNT-NNN.NN
    if re.match(r'^\d{2}[A-Z]-\d{3}\.\d{2}$', text):
        return True
    
    return False

def normalize_plate_text(text):
    """
    Chuẩn hóa biển theo 3 dạng sau
    - NN-TTNNN.NN (2 digits - 2 letters + 3 digits . 2 digits)
    - NN-TNNNN.NN (2 digits - 1 letter + 4 digits . 2 digits)
    - NNT-NNN.NN (2 digits + 1 letter - 3 digits . 2 digits)
    """
    import re
    
    text = text.upper().strip()
    
    if is_valid_vietnamese_plate(text):
        return text
    
    # loại bỏ các dấu thừa
    cleaned = ''.join(c for c in text if c.isalnum() or c in '-.')
    
    if len(cleaned) < 8:
        return text 
    
    raw = ''.join(c for c in cleaned if c.isalnum())
    
    if len(raw) < 8:
        return text
    
    leading_digits = 0
    for c in raw:
        if c.isdigit():
            leading_digits += 1
        else:
            break
    
    if leading_digits >= 2:
        first_2_digits = raw[:2]
        rest = raw[2:]

        letters_in_rest = ''.join(c for c in rest if c.isalpha())
        digits_in_rest = ''.join(c for c in rest if c.isdigit())
        
        if len(letters_in_rest) >= 2 and len(digits_in_rest) >= 5:
            normalized = f"{first_2_digits}-{letters_in_rest[:2]}{digits_in_rest[:3]}.{digits_in_rest[3:5]}"
            if is_valid_vietnamese_plate(normalized):
                return normalized

        if len(letters_in_rest) >= 1 and len(digits_in_rest) >= 6:
            normalized = f"{first_2_digits}-{letters_in_rest[0]}{digits_in_rest[:4]}.{digits_in_rest[4:6]}"
            if is_valid_vietnamese_plate(normalized):
                return normalized

        if len(letters_in_rest) >= 1 and len(digits_in_rest) >= 5:
            normalized = f"{first_2_digits}{letters_in_rest[0]}-{digits_in_rest[:3]}.{digits_in_rest[3:5]}"
            if is_valid_vietnamese_plate(normalized):
                return normalized
    
    return text

def ocr_text_easy(img):
    if img is None:
        return ""

    result = reader.readtext(img)
    text = ""

    for (bbox, t, conf) in result:
        if conf > 0.5:      # ngưỡng tin cậy
            text += t.upper().replace(" ", "")

    return clean_plate_text(text)

def is_spam_text(text):
    """Kiểm tra có phải chuỗi spam không"""
    if len(text) < 4:
        return False
    max_repeat = 1
    current_repeat = 1
    for i in range(1, len(text)):
        if text[i] == text[i-1]:
            current_repeat += 1
            max_repeat = max(max_repeat, current_repeat)
        else:
            current_repeat = 1
    return max_repeat > 3

def calculate_ocr_score(text):
    if not text or is_spam_text(text):
        return -100  # nếu đoạn text bị hiểu là spam thì sẽ -100đ
    
    # kiểm tra định dạng VN
    if is_valid_vietnamese_plate(text):
        return 100  # nếu đúng thì được 100đ
    
    has_letter = any(c.isalpha() for c in text)
    has_digit = any(c.isdigit() for c in text)
    
    score = 0
    # đánh giá ký tự số và chữ
    if has_letter and has_digit:
        score += 10
    elif has_letter or has_digit:
        score -= 5
    else:
        return -100
    
    # Kiểm tra độ dài chuỗi
    if 6 <= len(text) <= 15:
        score += 5
    else:
        score -= 2
    
    # Kiểm tra xem có thừa các dấu . và - hay không
    special_count = sum(1 for c in text if c in '-.')
    if special_count > 3:
        score -= 3
    
    return score

def hybrid_ocr(img, debug=False):
    variants = preprocess_variants(img)

    best_text = ""
    best_score = -1000 # điểm đánh giá quá trình nhận diện

    for var_name, var_img in variants:
        easy_text = ocr_text_easy(var_img)
        easy_corrected = correct_ocr_errors(easy_text)

        if debug:
            print(f"[{var_name}] EasyOCR: {easy_text} -> {easy_corrected}")

        # Tính điểm và so sánh ký tự nhận diện được ở các bước
        score = calculate_ocr_score(easy_corrected)
        if debug:
            print(f" Score: {score}")
        if score > best_score:
            best_score = score
            best_text = easy_corrected

    # CHuẩn hóa lại kết quả cuối
    normalized_text = normalize_plate_text(best_text)
    if debug and normalized_text != best_text:
        print(f"  [Normalized] {best_text} -> {normalized_text}")
    
    return normalized_text

# đánh giá
def levenshtein(a, b):
    m, n = len(a), len(b)
    dp = [[0]*(n+1) for _ in range(m+1)]

    for i in range(m+1):
        dp[i][0] = i
    for j in range(n+1):
        dp[0][j] = j

    for i in range(1, m+1):
        for j in range(1, n+1):
            cost = 0 if a[i-1] == b[j-1] else 1
            dp[i][j] = min(dp[i-1][j] + 1,
                           dp[i][j-1] + 1,
                           dp[i-1][j-1] + cost)
    return dp[m][n]

def CER(pred, gt):
    return levenshtein(pred, gt) / max(1, len(gt))

def WER(pred, gt):
    return levenshtein(pred.split(), gt.split()) / max(1, len(gt.split()))

def accuracy(pred, gt):
    return 1.0 if pred == gt else 0.0

# full pineline
def full_pipeline_yolo_ocr(img_bgr, gt_text=None, debug=False):

    # YOLO
    bboxes = detect_license_plate(img_bgr)
    if len(bboxes) == 0:
        return None

    # làm sạch bbox
    bbox = clean_bbox(bboxes[0])

    # cắt biển
    plate_img = crop_license_plate(img_bgr, bbox)

    # tiền xử lí và nhận diện
    if debug:
        print("[DEBUG] Preprocessing variants...")
    h, w = plate_img.shape[:2]
    new_w = int(w * (320.0 / h))
    resized = cv2.resize(plate_img, (new_w, 320))
    text = hybrid_ocr(resized, debug=debug)
    processed = preprocess_image(plate_img)

    # Hiển thị kết quả
    annotated = img_bgr.copy() if img_bgr is not None else None
    annotation_path = None
    try:
        if annotated is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = text if text else ""
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.9
            thickness = 5
            (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

            tx = x1
            ty = y1 - 10 if y1 - 10 > text_h + 4 else y1 + text_h + 10
            xText = 10
            yText = 20

            cv2.rectangle(annotated, (tx - 2, ty - text_h - 4), (tx + text_w + 4, ty + 4), (0, 255, 0), -1)
            cv2.putText(annotated, label, (tx + 2, ty), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
            cv2.putText(annotated, label, (xText, yText), font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)

            timestr = int(time.time() * 1000)
            annotation_path = os.path.join(DEBUG_DIR, f"final.jpg")
            try:
                cv2.imwrite(annotation_path, annotated)
            except Exception as e:
                print(f"Lỗi: {e}")
    except Exception as e:
        print(f"Lỗi: {e}")

    # Nếu có text thực tế thì trả về thêm các chỉ số đánh giá
    if gt_text:
        return {
            "predict": text,
            "plate_img": plate_img,
            "gt": gt_text,
            "processed": processed,
            "accuracy": accuracy(text, gt_text),
            "cer": CER(text, gt_text),
            "wer": WER(text, gt_text),
            "bbox": bbox,
            "annotated": annotated,
            "annotation_path": annotation_path,
        }

    return {
        "predict": text,
        "bbox": bbox,
        "plate_img": plate_img,
        "processed": processed,
        "annotated": annotated,
        "annotation_path": annotation_path,
    }
