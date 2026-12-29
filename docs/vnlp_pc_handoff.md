# Bàn giao PC và laptop

## Viết bài trên laptop

Mở [paper](../paper/README.md) trên nhánh `dev`. Markdown, CSV, TeX và các giá trị tổng hợp đã nằm trong Git. Notebook 07, 10, 11, 12 và 15 chỉ đọc thư mục đó, dùng kernel Python có IPython. Không chạy setup PC để xem bảng.

## Hồ sơ cần giữ trên PC

| Thành phần | Vị trí |
|---|---|
| VNLP đã lọc | `vn-plate-dataset_vnlp.zip` ở gốc repo và `data/prepared/vn-plate-dataset_vnlp/` |
| OCR, checkpoint và log | `runs/ocr_vnlp`, junction đến `D:\training\vn-lpr-pipeline\runs\ocr_vnlp` |
| Bảy model OCR và ba bản lượng tử | `runs/ocr_vnlp/paper_release/df0eab2b32834a95/` |
| YOLO gốc cho đối chiếu | `runs/plate_detection/yolo26n_obb/` |
| Huấn luyện YOLO Roboflow | `D:\training\vn-lpr-pipeline\runs\yolo26_obb_paper_20261210` |
| Kết quả YOLO cuối | `D:\training\vn-lpr-pipeline\runs\yolo_capacity_research_20261210\final_comparison` |
| Đánh giá toàn cảnh đang tạm dừng | `D:\training\vn-lpr-pipeline\runs\yolo_paper_20261208` |

Giữ các thư mục mà `selected_registry.json`, `quantization_registry.json` và `selected_models.json` trỏ đến. Một số đường dẫn tuyệt đối nằm ngoài thư mục kết quả cuối. Bản clone chỉ có mã, cấu hình, kiểm thử và bảng tổng hợp. Muốn tiếp tục job cũ cần cả hồ sơ chạy, mã đúng checksum và phần cứng phù hợp.

SHA-256 của ZIP đã chuẩn hóa là `649a9dd30290b295e87a65bbb88efcabbe03295cc5068f142a0897d164163419`. Tệp này khác ZIP gốc cho [notebook 08](vnlp_dataset.md). Dùng `Get-FileHash -Algorithm SHA256 .\vn-plate-dataset_vnlp.zip` để đối chiếu.

## Chạy thí nghiệm có chủ đích

1. PC gốc dùng Windows, RTX 5070 và i5-14600K. `scripts/setup_pc.ps1` cài các môi trường OCR dùng Python 3.11. Torch 2.8.0 cu128 cho train, Paddle GPU 3.2.2 cu129 tách khỏi Paddle CPU 3.1.1 và Paddle2ONNX 2.1.0 cho export. Dùng `.venv-benchmark` cho ONNX Runtime CPU. Giữ nguyên các môi trường đã đo khi tiếp tục trên PC.
2. [Notebook 09](../notebooks/09_train_vnlp_models.ipynb) dùng manifest gốc do `scripts/vietlpr_paper_benchmark.py` tạo. Nếu đã có manifest, controller `scripts.paper_release.runner` tiếp tục hoặc trả kết quả hoàn tất. Nếu chưa có, nhánh train yêu cầu VietLPR và CCT đã chốt và chạy theo [ngân sách rút gọn](vnlp_reduced_budget.md). Đây là chế độ tiếp tục nghiên cứu có sẵn. Khi dựng nghiên cứu mới cần khởi tạo đủ model và tạo các manifest mới riêng. Không sửa checksum của lượt cũ để ép resume.
3. [Notebook 14](../notebooks/14_yolo26_obb_paper.ipynb) điều phối nghiên cứu bổ sung từ lượt Roboflow gốc với [cấu hình này](../configs/detection/yolo_capacity_research.json). Cần mô hình nền, nguồn polygon đúng SHA, hồ sơ huấn luyện và môi trường Ultralytics đã dùng trên PC. Setup OCR không cung cấp các điều kiện đó.
4. [Notebook 13](../notebooks/13_evaluate_detector_full_pipeline.ipynb) dùng detector lịch sử và nguồn VNLP toàn cảnh. Lượt đo này tạm dừng ở 2/60 pass. Không ghép số đo dở dang vào bảng chính.

## Truy vết phiên bản

`scripts/vietlpr_paper_benchmark.py` trong Git khớp manifest benchmark B0 và YOLO cuối. Kế hoạch thử kiến trúc VietLPR ban đầu khóa một phiên bản sớm hơn. Bản cũ có SHA-256 bắt đầu bằng `ca67367464e7` còn ở `runs/ocr_vnlp/execution_budget/d2d3f6f80aefceef/revisions/20261203_160921_utc/scripts/` trên PC. Không dùng mã phiên bản cuối để resume pilot cũ. Phần hậu kiểm OCR dùng mã trong `scripts/paper_release/` và snapshot riêng.

## Kiểm thử

Từ gốc dự án trên Windows, chạy từng nhóm trong môi trường tương ứng.

```powershell
python -X utf8 -B -m unittest tests.test_paper -v
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests/dataset -q
.\.venv-train-torch\Scripts\python.exe -X utf8 -B -m unittest discover -s tests/ocr -t . -q
.\.venv-benchmark\Scripts\python.exe -X utf8 -B -m unittest discover -s tests/detection -t . -q
```

Nhóm dataset dùng Python 3.13 với `requirements/dataset-dev.txt`. Năm kiểm thử ảnh gốc cần ZIP VNLP và `runs/vnlp_preparation/split_plan.json` tạo bởi `dataset_preparation.vnlp.plan()`. Hai kiểm thử đối chiếu Paddle cần checkout `third_party/PaddleOCR_training` đúng revision trong `configs/ocr/vnlp_training.json`. Các kiểm thử này báo skip nếu thiếu đầu vào.
