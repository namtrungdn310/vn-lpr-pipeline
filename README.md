# Vietnamese License Plate Pipeline

YOLO26n-OBB phát hiện biển số trên ảnh toàn cảnh. Bảy pipeline OCR nhận ảnh biển đã crop và trả về chuỗi ký tự. Hai phép đo dùng hai bộ dữ liệu riêng.

**[Mở bộ bảng cho bài báo](paper/README.md)**. Có sẵn Markdown, CSV, LaTeX và số liệu tổng hợp. Xem trực tiếp trên GitHub hoặc laptop, không cần GPU, Docker, dữ liệu hay trọng số.

| Kết quả | Tập test | Notebook chỉ đọc |
|---|---|---|
| [YOLO26n-OBB, FP32 và các bản lượng tử](paper/yolo.md) | Roboflow v1, 258 ảnh, 288 biển | [07](notebooks/07_quantize_yolo26_obb.ipynb) |
| [Bảy OCR FP32](paper/ocr.md) | VNLP, 1.886 biển | [10](notebooks/10_evaluate_vnlp_models.ipynb) |
| [VietLPR_v1, FP32 và các bản lượng tử](paper/vietlpr.md) | Cùng 1.886 biển | [11](notebooks/11_quantize_vnlp_vietlpr.ipynb) |

[Notebook 12](notebooks/12_vietlpr_paper_research.ipynb) cho thấy độ biến thiên giữa các seed. [Notebook 15](notebooks/15_yolo26_obb_capacity_research.ipynb) so sánh ứng viên YOLO trên validation.

## Làm việc trên laptop

Clone đúng nhánh đã bàn giao.

```powershell
git clone --branch dev https://github.com/namtrungdn310/vn-lpr-pipeline.git
cd vn-lpr-pipeline
python -X utf8 -B -m unittest tests.test_paper -v
```

Nếu đã có bản clone, lưu công việc cục bộ rồi dùng `git fetch origin`, `git switch dev` và `git pull --ff-only origin dev`. Kiểm thử bảng chỉ cần Python 3.11 trở lên và thư viện chuẩn. Để chạy các ô hiển thị trong Jupyter, dùng kernel Python có IPython.

## Tái lập thí nghiệm trên PC

- [Chuẩn bị VNLP](docs/vnlp_dataset.md) và [notebook 08](notebooks/08_prepare_vnlp_dataset.ipynb) dùng nguồn VNLP gốc, hồ sơ duyệt và môi trường dữ liệu riêng.
- [Hướng dẫn PC](docs/vnlp_pc_handoff.md) mô tả điều kiện tiếp tục thí nghiệm OCR và YOLO, các tệp ngoài Git và kiểm thử. Notebook 09, 13, 14 có thể khởi động công việc dài.
- [Ngân sách OCR](docs/vnlp_reduced_budget.md) và [nghiên cứu VietLPR](docs/vietlpr_paper_research.md) giải thích cách chọn model. Tên công bố VietLPR_v1 ứng với kiến trúc nguồn trong `third_party/VietLPR_v2`.
- Ảnh, venv, checkpoint, model ONNX, log và dự đoán từng ảnh nằm ngoài Git. Các notebook 03 và 06 phục vụ xuất báo cáo cũ của `ocr.benchmark`.

## Tìm mã theo công việc

| Công việc | Điểm bắt đầu |
|---|---|
| Duyệt ảnh, tách dòng chữ, chia tập và đóng gói VNLP | [Notebook 08](notebooks/08_prepare_vnlp_dataset.ipynb) và [dataset_preparation](dataset_preparation/) |
| Train và chọn bảy OCR trên validation | [Notebook 09](notebooks/09_train_vnlp_models.ipynb), [ocr/adaptation](ocr/adaptation/) và [cấu hình VNLP](configs/ocr/vnlp_training.json) |
| Đo OCR và lượng tử hóa VietLPR | [scripts/paper_release](scripts/paper_release/) |
| Chuẩn bị, train và đo YOLO26n-OBB | [plate_detection](plate_detection/), [scripts/roboflow_paper](scripts/roboflow_paper/) và [notebook 14](notebooks/14_yolo26_obb_paper.ipynb) |
| Đánh giá toàn cảnh từ detector đến OCR | [Notebook 13](notebooks/13_evaluate_detector_full_pipeline.ipynb) và [scripts/detection_paper](scripts/detection_paper/) |

Luồng dựng dataset v2 từ nhãn Roboflow và trình đánh giá `lpr/` cũ có trong lịch sử Git ở commit `7c38fd1`. Khi tiếp tục lượt đo trên PC, giữ nguyên các tệp đã khóa trong manifest, kể cả các mô-đun trong `ocr/` mà notebook không gọi trực tiếp.

Kết quả công bố ở đây chỉ mô tả hai thành phần nhận dạng biển số. Chưa có số đo hoàn chỉnh cho toàn luồng camera → detector → OCR.
