import cv2
from tool import (full_pipeline_yolo_ocr)

IMG_PATH = "data/data/test/raw/anh1.jpg"      # đường dẫn ảnh test
GT_TEXT = "29-BH189.54"            # biển số thực tế

def main():
    # Load ảnh
    img = cv2.imread(IMG_PATH)
    if img is None:
        print("Không thể đọc ảnh:", IMG_PATH)
        return

    print("Load ảnh OK")

    # chạy pineline nhận diện
    result = full_pipeline_yolo_ocr(img, gt_text=GT_TEXT, debug=True)

    if "error" in result:
        print("Lỗi:", result["error"])
        return

    # In kết quả
    print("\n===== KẾT QUẢ NHẬN DIỆN =====")
    print("Biển số dự đoán:", result["predict"])
    print("BBox:", result["bbox"])

    if GT_TEXT:
        print("Ground truth:", result["gt"])
        print(f"Accuracy: {result['accuracy']*100:.2f}%")
        print(f"CER: {result['cer']:.4f}")
        print(f"WER: {result['wer']:.4f}")

if __name__ == "__main__":
    main()
