# Dự án phân loại ảnh CT phổi hai bước

Đồ án phân loại ảnh CT phổi thành 3 nhóm (**Bình thường**, **Lành tính**, **Ác tính**) theo kiến trúc phân tầng hai bước kết hợp trích xuất 55 đặc trưng ảnh, chuẩn hóa dữ liệu, cân bằng lớp SMOTE và mô hình SVM, kèm giao diện web demo chạy cục bộ.

- **Nguồn dữ liệu**: [The IQ-OTH/NCCD lung cancer dataset](https://data.mendeley.com/datasets/bhmdr45bh2/3) (giấy phép **CC BY 4.0** — chi tiết trong [DATA_ATTRIBUTION.txt](DATA_ATTRIBUTION.txt)).
- **Kết quả toàn chuỗi trên tập test (211 ảnh)**: Accuracy **95,26%**, Macro-F1 **90,28%**.
- **Yêu cầu hệ thống**: Windows, **Python 3.12 (64-bit)**. *(Trên Linux/macOS, có thể tạo môi trường ảo và cài thư viện thủ công qua `pip install -r requirements-lock.txt` thay cho các tệp `.bat`.)*

## Thành phần dự án

| Thành phần | Vị trí |
| --- | --- |
| Code & cấu hình | Các tệp `.py`, giao diện `demo.html`, các tệp `.bat` và `requirements-lock.txt` |
| Dữ liệu & nhãn đối chiếu | `data/train`, `data/test` và `data/manifest.csv` |
| Mô hình đã học | `models/best_model.joblib` |
| Kết quả thực nghiệm | `results/*.csv`, `results/*.json`, `results/training.log` và `results/figures/*.png` |
| Thông tin nguồn dữ liệu | `DATA_ATTRIBUTION.txt` |

## Cài đặt và chạy Web Demo

1. **Tải mã nguồn**:
   ```bash
   git clone https://github.com/erdanmingxian/NotphoiCT.git
   cd NotphoiCT
   ```
   *(Hoặc tải ZIP từ GitHub và giải nén vào thư mục riêng trên Windows.)*
2. **Cài đặt môi trường** (chỉ cần chạy lần đầu, cần kết nối mạng):
   - Cài Python 3.12 64-bit nếu máy chưa có.
   - Chạy `SETUP_WINDOWS.bat` để tạo `.venv` và cài thư viện theo `requirements-lock.txt`.
   - *(Tùy chọn offline)*: Nếu có gói `ThuVien_CaiDat_Offline.zip` từ bản trước, giải nén vào thư mục dự án để có `wheelhouse/*.whl` (dành cho Windows Python 3.12 64-bit).
3. **Chạy ứng dụng web**:
   - Chạy `DEMO_WINDOWS.bat`, mở địa chỉ HTTP được in ra trên màn hình và giữ cửa sổ máy chủ đang chạy.
   - Không mở trực tiếp `demo.html` bằng `file://`.
   - Mô hình đã được huấn luyện sẵn (`models/best_model.joblib`), không cần huấn luyện lại trước khi chạy demo.
4. **Thao tác trên giao diện**:
   - Chọn hoặc kéo thả ảnh JPG/PNG (có thể lấy ảnh mẫu trong `data/test`); ảnh sẽ hiển thị và tự động phân tích.
   - Dùng **Phân tích lại** để chạy lại ảnh hiện tại, hoặc **Ảnh mới** để xóa ảnh và kết quả.

## Bài toán và cấu trúc mã nguồn

- **Luồng phân loại hai bước** (`predict.py`):
  `Ảnh CT` → `features.py` (trích xuất 55 đặc trưng) → **SVM bước 1** (`Bình thường` / `Bất thường`) → nếu `Bất thường`, **SVM bước 2** (`Lành tính` / `Ác tính`) → kết quả.
- **Tính điểm hiển thị**: Để hiển thị đủ ba tỷ lệ xác suất, bước 2 vẫn được tính điểm cho ảnh nhận nhãn `Bình thường` (điểm bổ sung này không làm thay đổi quyết định của bước 1):
  - `P1(Bình thường)`
  - `P1(Bất thường) * P2(Lành tính)`
  - `P1(Bất thường) * P2(Ác tính)`
- **Các module chính**:
  - `config.py`: Quản lý đường dẫn, seed và tên lớp.
  - `training_utils.py`: Kiểm tra dữ liệu, chia fold, chuẩn hóa (`StandardScaler`), SMOTE và cấu hình 8 họ mô hình.
  - `run_pipeline.py`: Lựa chọn riêng mô hình cho từng bước bằng Cross-Validation trên tập train, huấn luyện và đánh giá trên tập test.
  - `candidates.py`: Đề xuất khung vùng nghi ngờ bằng xử lý ảnh (khung chưa được kiểm định là nốt phổi).
  - `demo_server.py` & `demo.html`: Máy chủ HTTP và giao diện web cung cấp 2 API phân loại và khoanh vùng.
  - `bootstrap.py` & `SETUP_WINDOWS.bat`: Cài đặt thư viện theo `requirements-lock.txt`.

## Dữ liệu

| Nhãn đối chiếu | Train | Test |
| --- | ---: | ---: |
| Bình thường (Normal) | 324 | 81 |
| Lành tính (Benign) | 82 | 20 |
| Ác tính (Malignant) | 437 | 110 |
| **Tổng** | **843** | **211** |

- `Test001`–`Test211` nằm trong `data/test`; `Test212`–`Test1054` nằm trong `data/train`. Tiền tố `Test` chỉ là mã định danh ảnh, không phải nhãn hay đặc trưng.
- Nhãn được lưu trong `data/manifest.csv` (không suy nhãn từ tên tệp).
- Bước 1 dùng toàn bộ 843 ảnh train; bước 2 dùng 519 ảnh train bất thường.
- Đánh giá toàn chuỗi dùng 211 ảnh test; đánh giá riêng bước 2 dùng 130 ảnh test thật sự bất thường (tạm bỏ qua cửa bước 1).
- `StandardScaler` và SMOTE chỉ học từ tập train trong mỗi fold. SMOTE tạo vector đặc trưng tổng hợp, không tạo ảnh CT mới và không tăng mẫu test.

## Kết quả thực nghiệm (`results/`)

| Tệp / thư mục | Nội dung |
| --- | --- |
| `results_summary.csv` | Chỉ số bước 1, bước 2 và toàn chuỗi |
| `stage_metrics.json` | Chỉ số, ma trận và lỗi chuyển nhánh của hai bước |
| `classification_report.json` | Precision, recall, F1 theo lớp |
| `confusion_matrix.json` | Ma trận nhầm lẫn toàn chuỗi |
| `test_predictions.csv` | Dự đoán và đường chuyển nhánh của 211 ảnh test |
| `stage2_true_abnormal_predictions.csv` | Dự đoán riêng trên 130 ảnh test bất thường |
| `display_scores.csv` | Ba tỷ lệ tổng hợp cho từng ảnh test |
| `stage1_cv_selection.csv`, `stage2_cv_selection.csv` | So sánh 8 họ mô hình bằng CV trên train |
| `stage1_cv_grid_results.csv`, `stage2_cv_grid_results.csv` | Kết quả từng cấu hình / fold |
| `selection_decision.json` | Mô hình và tham số được chọn trước khi đánh giá test |
| `split_manifest.csv` | Phân chia train/test và fold của từng ảnh |
| `features.csv`, `features_meta.json` | Đặc trưng đã trích xuất và thông tin xác minh cache |
| `figures/` | Biểu đồ PNG: ma trận nhầm lẫn, so sánh CV, ROC của hai mô hình được chọn |
| `run_metadata.json`, `training.log`, `training_warnings.json` | Cấu hình, nhật ký và cảnh báo của lần huấn luyện |
| `results_provenance.json` | Nguồn đầu vào và mã băm khi xuất bảng/hình |
| `majority_baseline.json` | Đối chứng luôn dự đoán lớp phổ biến nhất |

## Tái lập huấn luyện và xuất lại kết quả

- **Huấn luyện lại từ đầu**: Chạy `RETRAIN_WINDOWS.bat` để trích xuất lại đặc trưng, huấn luyện và cập nhật mô hình, bảng số liệu và biểu đồ (thời gian chạy lâu hơn demo).
- **Chỉ xuất lại bảng và hình từ kết quả đã lưu**:
  ```bat
  .venv\Scripts\python.exe export_results.py
  ```
- Các ảnh, nhãn, gói mô hình và dự đoán đã lưu được giữ nguyên từ lần chạy trước. `run_metadata.json` ghi nhận lần huấn luyện thực tế (mã băm nguồn trong đó phản ánh thời điểm huấn luyện trước khi tinh gọn). Xuất lại bảng/hình không phải huấn luyện lại.

## Lưu ý và miễn trừ trách nhiệm

- Nhãn áp dụng cho toàn ảnh theo bộ dữ liệu IQ-OTH/NCCD; không gán nhãn toàn ảnh cho từng khung vùng nghi ngờ.
- Đánh giá ở mức ảnh, chưa xác minh độc lập theo bệnh nhân hoặc dữ liệu ngoài nguồn.
- **Đây là demo đồ án phục vụ học tập và nghiên cứu, không dùng để chẩn đoán y khoa cho người bệnh.**
