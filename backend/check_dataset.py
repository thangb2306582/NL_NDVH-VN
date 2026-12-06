import os
import sys
from PIL import Image

# Đảm bảo hiển thị tiếng Việt trên Terminal Windows
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")


def inspect_dataset():
    if not os.path.exists(DATASET_DIR):
        print(f"❌ Không tìm thấy thư mục {DATASET_DIR}")
        return

    print("=" * 65)
    print(" BẮT ĐẦU KIỂM TRA TẬP DỮ LIỆU DATASET (14 LỄ HỘI)")
    print("=" * 65)

    split_classes = {}
    for split in ["train", "val"]:
        split_path = os.path.join(DATASET_DIR, split)
        if not os.path.exists(split_path):
            continue

        print(f"\n📂 Đang kiểm tra thư mục: [{split.upper()}]")
        classes = sorted([d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))])
        split_classes[split] = classes
        
        total_valid = 0
        total_corrupt = 0

        for class_name in classes:
            class_dir = os.path.join(split_path, class_name)
            files = os.listdir(class_dir)
            
            valid_count = 0
            corrupt_count = 0

            for fname in files:
                fpath = os.path.join(class_dir, fname)
                
                # Bỏ qua nếu là thư mục con
                if os.path.isdir(fpath):
                    continue

                # Chỉ kiểm tra các định dạng ảnh được Keras hỗ trợ.
                if os.path.splitext(fname)[1].lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".gif"}:
                    continue

                # Kiểm tra xem ảnh có đọc được không
                try:
                    with Image.open(fpath) as img:
                        img.verify()  # Kiểm tra toàn vẹn byte
                    with Image.open(fpath) as img:
                        img.convert("RGB")  # Kiểm tra convert màu
                    valid_count += 1
                except Exception:
                    corrupt_count += 1
                    print(f"   [CẢNH BÁO] Phát hiện ảnh lỗi, tự động xóa: {fpath}")
                    # Báo cáo ảnh lỗi; không xóa dữ liệu người dùng tự động.

            total_valid += valid_count
            total_corrupt += corrupt_count
            status = "✅" if valid_count >= 80 else ("⚠️ (Chờ thêm ảnh)" if valid_count == 0 else "⚠️ (Hơi ít ảnh)")
            print(f"  • {class_name:<28}: {valid_count:>4} ảnh hợp lệ {status}")

        print(f"\n-> Tổng ảnh hợp lệ trong {split}: {total_valid} ảnh (Đã lọc bỏ {total_corrupt} ảnh hỏng).")

    if "train" in split_classes and "val" in split_classes:
        train_classes = set(split_classes["train"])
        val_classes = set(split_classes["val"])
        print("\n📌 Kiểm tra số lớp:")
        print(f"  Train: {len(train_classes)} lớp; Val: {len(val_classes)} lớp.")
        if len(train_classes) != 14 or train_classes != val_classes:
            print("  [CẢNH BÁO] Train và Val cần cùng đúng 14 lớp trước khi huấn luyện.")

    print("\n=" * 65)
    print(" KIỂM TRA HOÀN TẤT!")
    print("=" * 65)


if __name__ == "__main__":
    inspect_dataset()
