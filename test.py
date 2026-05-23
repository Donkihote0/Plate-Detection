# file test ảnh trong các thư mục test
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from tool import full_pipeline_yolo_ocr, accuracy, CER, WER

def list_images_in_tree(root_dir, exts={'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}):
    """
    Duyệt toàn bộ cây thư mục và trả về list đường dẫn ảnh.
    """
    image_paths = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext in exts:
                full_path = os.path.join(dirpath, filename)
                image_paths.append(full_path)
    return sorted(image_paths)


def read_images_with_paths(root_dir):
    """
    Đọc toàn bộ ảnh trong cây thư mục và trả về cả path và image.
    """
    image_list = []
    paths = list_images_in_tree(root_dir)

    for path in paths:
        img = cv2.imread(path)
        if img is not None:
            image_list.append((path, img))
        else:
            print(f"⚠️ Không đọc được ảnh: {path}")
    return image_list


def group_images_by_folder(images_with_paths, images_per_folder=5):
    """
    Nhóm ảnh theo folder, mỗi folder có images_per_folder ảnh.
    """
    folders_dict = {}
    
    for path, img in images_with_paths:
        # Lấy tên folder từ path
        folder_name = os.path.basename(os.path.dirname(path))
        folder_path = os.path.dirname(path)
        
        if folder_path not in folders_dict:
            folders_dict[folder_path] = {
                'name': folder_name,
                'images': [],
                'paths': []
            }
        
        folders_dict[folder_path]['images'].append(img)
        folders_dict[folder_path]['paths'].append(path)
    
    return folders_dict


def create_visualizations(results, predictions, output_dir="test_results"):
    """
    Tạo các biểu đồ đánh giá.
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. BIỂU ĐỒ ĐỘ CHÍNH XÁC THEO FOLDER
    plt.figure(figsize=(12, 6))
    
    folder_names = [r['folder_name'] for r in results]
    accuracies = [r['accuracy'] * 100 for r in results]
    correct_counts = [r['correct'] for r in results]
    total_counts = [r['total_images'] for r in results]
    
    x = np.arange(len(folder_names))
    width = 0.35
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Biểu đồ cột: Accuracy
    bars = ax1.bar(x, accuracies, width, color='skyblue', edgecolor='black')
    ax1.set_xlabel('Folder', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Độ chính xác theo từng folder', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(folder_names, rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    # Thêm giá trị trên mỗi cột
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # Biểu đồ cột: Số lượng đúng/sai
    x2 = np.arange(len(folder_names))
    ax2.bar(x2 - width/2, correct_counts, width, label='Đúng', color='lightgreen', edgecolor='black')
    ax2.bar(x2 + width/2, [total - correct for total, correct in zip(total_counts, correct_counts)], 
            width, label='Sai', color='salmon', edgecolor='black')
    ax2.set_xlabel('Folder', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Số lượng ảnh', fontsize=12, fontweight='bold')
    ax2.set_title('Phân phối kết quả theo folder', fontsize=14, fontweight='bold')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(folder_names, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    accuracy_chart_path = os.path.join(output_dir, f'accuracy_by_folder_{timestamp}.png')
    plt.savefig(accuracy_chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. BIỂU ĐỒ PHÂN BỐ ĐỘ CHÍNH XÁC
    plt.figure(figsize=(10, 6))
    
    # Tạo bins cho histogram
    bins = [0, 20, 40, 60, 80, 100]
    labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
    
    acc_groups = []
    for acc in accuracies:
        if acc <= 20:
            acc_groups.append(labels[0])
        elif acc <= 40:
            acc_groups.append(labels[1])
        elif acc <= 60:
            acc_groups.append(labels[2])
        elif acc <= 80:
            acc_groups.append(labels[3])
        else:
            acc_groups.append(labels[4])
    
    from collections import Counter
    group_counts = Counter(acc_groups)
    
    # Đảm bảo đúng thứ tự labels
    sorted_labels = [label for label in labels if label in group_counts]
    sorted_counts = [group_counts[label] for label in sorted_labels]
    
    colors = ['#ff6b6b', '#ffa726', '#ffee58', '#90ee90', '#4caf50']
    
    plt.bar(sorted_labels, sorted_counts, color=colors[:len(sorted_labels)], edgecolor='black')
    plt.xlabel('Phạm vi độ chính xác', fontsize=12, fontweight='bold')
    plt.ylabel('Số folder', fontsize=12, fontweight='bold')
    plt.title('Phân bố độ chính xác của các folder', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    # Thêm số lượng trên mỗi cột
    for i, (label, count) in enumerate(zip(sorted_labels, sorted_counts)):
        plt.text(i, count + 0.1, str(count), ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    distribution_chart_path = os.path.join(output_dir, f'accuracy_distribution_{timestamp}.png')
    plt.savefig(distribution_chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. BIỂU ĐỒ SO SÁNH CÁC METRICS
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Subplot 1: Radar chart cho metrics tổng
    valid_predictions = [p for p in predictions if p['has_detection']]
    if valid_predictions:
        avg_cer = sum([p['CER'] for p in valid_predictions]) / len(valid_predictions) * 100
        avg_wer = sum([p['WER'] for p in valid_predictions]) / len(valid_predictions) * 100
    else:
        avg_cer = 100
        avg_wer = 100
    
    detection_rate = len(valid_predictions) / len(predictions) * 100 if predictions else 0
    overall_accuracy = sum([r['correct'] for r in results]) / sum([r['total_images'] for r in results]) * 100
    
    metrics = ['Accuracy', 'Detection Rate', '1-CER', '1-WER']
    values = [overall_accuracy, detection_rate, 100-avg_cer, 100-avg_wer]
    
    angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]
    metrics_radar = metrics + [metrics[0]]
    
    ax = axes[0, 0]
    ax = plt.subplot(2, 2, 1, projection='polar')
    ax.plot(angles, values, 'o-', linewidth=2, color='blue', markersize=8)
    ax.fill(angles, values, alpha=0.25, color='blue')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], fontsize=9)
    ax.set_title('Biểu đồ Radar - Hiệu suất tổng quan', fontsize=12, fontweight='bold', pad=20)
    ax.grid(True)
    
    # Thêm giá trị tại các điểm
    for angle, value, metric in zip(angles[:-1], values[:-1], metrics):
        ax.text(angle, value + 5, f'{value:.1f}%', ha='center', va='center', fontsize=9)
    
    # Subplot 2: Pie chart tỉ lệ đúng/sai
    total_correct = sum(correct_counts)
    total_wrong = sum(total_counts) - total_correct
    
    ax2 = axes[0, 1]
    sizes = [total_correct, total_wrong]
    labels_pie = ['Đúng', 'Sai']
    colors_pie = ['#66bb6a', '#ef5350']
    explode = (0.1, 0)
    
    ax2.pie(sizes, explode=explode, labels=labels_pie, colors=colors_pie, 
           autopct='%1.1f%%', shadow=True, startangle=90)
    ax2.axis('equal')
    ax2.set_title(f'Tỉ lệ nhận diện đúng/sai\n({total_correct}/{sum(total_counts)})', 
                  fontsize=12, fontweight='bold')
    
    # Subplot 3: Bar chart CER và WER theo folder
    ax3 = axes[1, 0]
    cer_by_folder = []
    wer_by_folder = []
    
    for r in results:
        folder_name = r['folder_name']
        folder_preds = [p for p in predictions if p['folder'] == folder_name and p['has_detection']]
        if folder_preds:
            cer_by_folder.append(sum([p['CER'] for p in folder_preds]) / len(folder_preds) * 100)
            wer_by_folder.append(sum([p['WER'] for p in folder_preds]) / len(folder_preds) * 100)
        else:
            cer_by_folder.append(100)
            wer_by_folder.append(100)
    
    x3 = np.arange(len(folder_names))
    width = 0.35
    
    ax3.bar(x3 - width/2, cer_by_folder, width, label='CER (%)', color='orange', alpha=0.7)
    ax3.bar(x3 + width/2, wer_by_folder, width, label='WER (%)', color='purple', alpha=0.7)
    ax3.set_xlabel('Folder', fontsize=11)
    ax3.set_ylabel('Error Rate (%)', fontsize=11)
    ax3.set_title('CER và WER theo folder', fontsize=12, fontweight='bold')
    ax3.set_xticks(x3)
    ax3.set_xticklabels(folder_names, rotation=45, ha='right', fontsize=9)
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # Subplot 4: Heatmap của các biển số
    ax4 = axes[1, 1]
    
    # Tạo ma trận confusion đơn giản
    unique_gts = list(set([p['ground_truth'] for p in predictions]))
    unique_preds = list(set([p['prediction'] for p in predictions if p['prediction']]))
    
    # Giới hạn số lượng để hiển thị đẹp
    max_display = 8
    if len(unique_gts) > max_display:
        unique_gts = unique_gts[:max_display]
    if len(unique_preds) > max_display:
        unique_preds = [p for p in unique_preds if p][:max_display]
    
    confusion = np.zeros((len(unique_gts), len(unique_preds)))
    
    for p in predictions:
        if p['ground_truth'] in unique_gts and p['prediction'] in unique_preds:
            i = unique_gts.index(p['ground_truth'])
            j = unique_preds.index(p['prediction'])
            confusion[i, j] += 1
    
    im = ax4.imshow(confusion, cmap='YlOrRd', aspect='auto')
    
    ax4.set_xticks(np.arange(len(unique_preds)))
    ax4.set_yticks(np.arange(len(unique_gts)))
    ax4.set_xticklabels(unique_preds, rotation=45, ha='right', fontsize=8)
    ax4.set_yticklabels(unique_gts, fontsize=8)
    ax4.set_xlabel('Dự đoán', fontsize=10)
    ax4.set_ylabel('Thực tế', fontsize=10)
    ax4.set_title('Ma trận nhầm lẫn (Top biển số)', fontsize=12, fontweight='bold')
    
    # Thêm giá trị vào các ô
    for i in range(len(unique_gts)):
        for j in range(len(unique_preds)):
            text = ax4.text(j, i, int(confusion[i, j]),
                          ha="center", va="center", 
                          color="white" if confusion[i, j] > confusion.max()/2 else "black",
                          fontsize=9)
    
    plt.colorbar(im, ax=ax4)
    
    plt.tight_layout()
    metrics_chart_path = os.path.join(output_dir, f'metrics_comparison_{timestamp}.png')
    plt.savefig(metrics_chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. BIỂU ĐỒ TỔNG KẾT CUỐI CÙNG
    fig = plt.figure(figsize=(16, 12))
    
    # Tạo layout
    gs = fig.add_gridspec(3, 3)
    
    # Overall metrics
    ax1 = fig.add_subplot(gs[0, :])
    metrics_summary = {
        'Độ chính xác': f'{overall_accuracy:.1f}%',
        'Tỉ lệ phát hiện': f'{detection_rate:.1f}%',
        'CER trung bình': f'{avg_cer:.1f}%',
        'WER trung bình': f'{avg_wer:.1f}%',
        'Tổng ảnh': str(sum(total_counts)),
        'Ảnh đúng': str(total_correct)
    }
    
    y_pos = np.arange(len(metrics_summary))
    values = [float(v.replace('%', '')) if '%' in v else float(v) for v in metrics_summary.values()]
    max_val = max(values)
    
    bars = ax1.barh(y_pos, values, color=['#4caf50', '#2196f3', '#ff9800', '#9c27b0', '#795548', '#607d8b'])
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(list(metrics_summary.keys()), fontsize=11, fontweight='bold')
    ax1.invert_yaxis()
    ax1.set_xlim(0, max_val * 1.2)
    ax1.set_title('TỔNG KẾT HIỆU SUẤT HỆ THỐNG', fontsize=16, fontweight='bold', pad=20)
    ax1.grid(axis='x', alpha=0.3)
    
    # Thêm giá trị
    for bar, value, key in zip(bars, values, metrics_summary.keys()):
        width = bar.get_width()
        label = metrics_summary[key]
        ax1.text(width + max_val * 0.02, bar.get_y() + bar.get_height()/2,
                label, va='center', fontsize=10, fontweight='bold')
    
    # Accuracy trend
    ax2 = fig.add_subplot(gs[1, 0:2])
    ax2.plot(folder_names, accuracies, 'o-', linewidth=2, markersize=8, color='blue')
    ax2.fill_between(folder_names, accuracies, alpha=0.3, color='blue')
    ax2.set_xlabel('Folder', fontsize=11)
    ax2.set_ylabel('Accuracy (%)', fontsize=11)
    ax2.set_title('Xu hướng độ chính xác', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticklabels(folder_names, rotation=45, ha='right')
    
    # Error rate comparison
    ax3 = fig.add_subplot(gs[1, 2])
    error_rates = {
        'CER': avg_cer,
        'WER': avg_wer,
        'Detection Error': 100 - detection_rate
    }
    
    colors_err = ['#ff9800', '#9c27b0', '#f44336']
    wedges, texts, autotexts = ax3.pie(error_rates.values(), labels=error_rates.keys(), 
                                      colors=colors_err, autopct='%1.1f%%',
                                      startangle=90, textprops={'fontsize': 10})
    ax3.set_title('Phân bố lỗi', fontsize=12, fontweight='bold')
    
    # Performance by image index
    ax4 = fig.add_subplot(gs[2, :])
    
    # Tính accuracy cho từng vị trí ảnh trong folder
    image_positions = {}
    for p in predictions:
        pos = p['image_index']
        if pos not in image_positions:
            image_positions[pos] = {'total': 0, 'correct': 0}
        image_positions[pos]['total'] += 1
        if p['accuracy'] == 1.0:
            image_positions[pos]['correct'] += 1
    
    positions = sorted(image_positions.keys())
    pos_accuracies = [image_positions[pos]['correct'] / image_positions[pos]['total'] * 100 
                     for pos in positions]
    
    x_pos = range(len(positions))
    bars_pos = ax4.bar(x_pos, pos_accuracies, color='teal', alpha=0.7)
    ax4.set_xlabel('Vị trí ảnh trong folder', fontsize=11)
    ax4.set_ylabel('Accuracy (%)', fontsize=11)
    ax4.set_title('Độ chính xác theo vị trí ảnh', fontsize=12, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f'Ảnh {p}' for p in positions])
    ax4.grid(axis='y', alpha=0.3)
    
    # Thêm giá trị
    for bar, acc in zip(bars_pos, pos_accuracies):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    summary_chart_path = os.path.join(output_dir, f'summary_report_{timestamp}.png')
    plt.savefig(summary_chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n📊 Đã tạo {len([accuracy_chart_path, distribution_chart_path, metrics_chart_path, summary_chart_path])} biểu đồ:")
    print(f"   1. {os.path.basename(accuracy_chart_path)} - Độ chính xác theo folder")
    print(f"   2. {os.path.basename(distribution_chart_path)} - Phân bố độ chính xác")
    print(f"   3. {os.path.basename(metrics_chart_path)} - So sánh metrics")
    print(f"   4. {os.path.basename(summary_chart_path)} - Báo cáo tổng hợp")
    
    return {
        'accuracy_chart': accuracy_chart_path,
        'distribution_chart': distribution_chart_path,
        'metrics_chart': metrics_chart_path,
        'summary_chart': summary_chart_path
    }


def evaluate_rotated_dataset(root_dir, gt_texts, images_per_folder=5):
    """
    Đánh giá hệ thống trên dataset rotated.
    """
    print("=" * 60)
    print("ĐÁNH GIÁ HỆ THỐNG NHẬN DIỆN BIỂN SỐ TRÊN ẢNH XOAY")
    print("=" * 60)
    
    # Đọc ảnh với path
    images_with_paths = read_images_with_paths(root_dir)
    total_images = len(images_with_paths)
    
    if total_images == 0:
        print("❌ Không tìm thấy ảnh trong thư mục!")
        return [], []
    
    print(f"📁 Đã tìm thấy {total_images} ảnh")
    
    # Nhóm ảnh theo folder
    folders_dict = group_images_by_folder(images_with_paths, images_per_folder)
    total_folders = len(folders_dict)
    
    print(f"📂 Số lượng folder: {total_folders}")
    print(f"📷 Ảnh mỗi folder (dự kiến): {images_per_folder}")
    print("-" * 60)
    
    results = []
    all_predictions = []
    
    folder_idx = 0
    for folder_path, folder_data in folders_dict.items():
        folder_idx += 1
        folder_name = folder_data['name']
        folder_images = folder_data['images']
        folder_paths = folder_data['paths']
        
        print(f"\n📂 Folder {folder_idx}: {folder_name}")
        
        correct_in_folder = 0
        folder_details = []
        
        # Xử lý từng ảnh trong folder
        for img_idx, (image, img_path) in enumerate(zip(folder_images, folder_paths)):
            if img_idx >= len(gt_texts):
                break
            
            gt_text = gt_texts[img_idx]
            filename = os.path.basename(img_path)
            
            # Chạy pipeline
            result = full_pipeline_yolo_ocr(image, gt_text=gt_text, debug=False)
            
            if result is None:
                pred_text = ""
                acc = 0
                cer_val = 1.0
                wer_val = 1.0
            else:
                pred_text = result['predict']
                acc = 1.0 if pred_text == gt_text else 0.0
                cer_val = CER(pred_text, gt_text)
                wer_val = WER(pred_text, gt_text)
                
                if acc == 1.0:
                    correct_in_folder += 1
            
            # Lưu chi tiết
            detail = {
                'folder': folder_name,
                'folder_path': folder_path,
                'image_name': filename,
                'image_index': img_idx + 1,
                'ground_truth': gt_text,
                'prediction': pred_text,
                'accuracy': acc,
                'CER': cer_val,
                'WER': wer_val,
                'has_detection': result is not None
            }
            folder_details.append(detail)
            all_predictions.append(detail)
        
        # Tính toán kết quả cho folder
        processed_count = min(len(folder_images), len(gt_texts))
        folder_accuracy = correct_in_folder / processed_count if processed_count > 0 else 0
        
        folder_result = {
            'folder_id': folder_idx,
            'folder_name': folder_name,
            'folder_path': folder_path,
            'total_images': processed_count,
            'correct': correct_in_folder,
            'accuracy': folder_accuracy,
            'details': folder_details
        }
        
        results.append(folder_result)
        
        print(f"   ✅ Đúng: {correct_in_folder}/{processed_count} "
              f"({folder_accuracy*100:.1f}%)")
    
    # TỔNG KẾT
    print("\n" + "=" * 60)
    print("TỔNG KẾT ĐÁNH GIÁ")
    print("=" * 60)
    
    # Tính tổng các metrics
    total_tested = sum([r['total_images'] for r in results])
    total_correct = sum([r['correct'] for r in results])
    overall_accuracy = total_correct / total_tested if total_tested > 0 else 0
    
    # Tính CER và WER trung bình
    valid_predictions = [p for p in all_predictions if p['has_detection']]
    if valid_predictions:
        avg_cer = sum([p['CER'] for p in valid_predictions]) / len(valid_predictions)
        avg_wer = sum([p['WER'] for p in valid_predictions]) / len(valid_predictions)
    else:
        avg_cer = 1.0
        avg_wer = 1.0
    
    detection_rate = len(valid_predictions) / len(all_predictions) if all_predictions else 0
    
    print(f"📈 Tổng số ảnh đã test: {total_tested}")
    print(f"✅ Số ảnh nhận diện đúng: {total_correct}")
    print(f"📊 Độ chính xác tổng: {overall_accuracy*100:.2f}%")
    print(f"🎯 Tỉ lệ phát hiện biển số: {detection_rate*100:.2f}%")
    print(f"🔤 CER trung bình: {avg_cer:.3f}")
    print(f"🔡 WER trung bình: {avg_wer:.3f}")
    
    # In kết quả từng folder
    print("\n📋 CHI TIẾT TỪNG FOLDER:")
    for r in results:
        print(f"   {r['folder_id']:2d}. {r['folder_name']:15s}: "
              f"{r['correct']:2d}/{r['total_images']:2d} "
              f"({r['accuracy']*100:5.1f}%)")
    
    return results, all_predictions


if __name__ == "__main__":
    # Ground Truth cho 5 biển số
    GT_TEXT = ["29-BH189.54", "18-C1125.59", "29-L5589.61", "17-AA752.54", "29-L5441.31"]
    
    # Đường dẫn đến thư mục test
    root = r"data/data/test/rotated_folders"
    
    # Kiểm tra thư mục tồn tại
    if not os.path.exists(root):
        print(f"❌ Thư mục không tồn tại: {root}")
        print(f"   Vui lòng kiểm tra đường dẫn!")
    else:
        # Chạy đánh giá
        results, predictions = evaluate_rotated_dataset(root, GT_TEXT, images_per_folder=5)
        
        # Tạo biểu đồ nếu có kết quả
        if results:
            chart_paths = create_visualizations(results, predictions)
            
            # In thông báo hoàn thành
            print("\n" + "=" * 60)
            print("🎉 HOÀN TẤT ĐÁNH GIÁ VÀ TẠO BIỂU ĐỒ!")
            print("=" * 60)
            print("📊 Các biểu đồ đã được lưu tại thư mục 'test_results':")
            
            for key, path in chart_paths.items():
                print(f"   📈 {key.replace('_', ' ').title()}:")
                print(f"      {os.path.basename(path)}")
            
            print("\n💡 Có thể mở các file PNG để xem phân tích chi tiết!")