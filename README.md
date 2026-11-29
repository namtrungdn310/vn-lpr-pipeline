# Vietnamese License Plate Pipeline

Luồng hiện tại: **chuẩn hoá VNLP → train/val bảy OCR trên PC → so sánh ONNX FP32 trên CPU**.
YOLO26n-OBB giữ checkpoint đã chốt. VietLPR_v1 là kiến trúc nguồn V2 đổi tên,
không phải kiến trúc V1 cũ đã bỏ.

| Notebook | Nơi chạy | Công việc |
|---|---|---|
| [08_prepare_vnlp_dataset](notebooks/08_prepare_vnlp_dataset.ipynb) | Laptop/CPU | Rà nguồn, lọc, gom nhóm, chia tập, xuất và kiểm DET/REC |
| [09_train_vnlp_models](notebooks/09_train_vnlp_models.ipynb) | PC RTX 5070 12 GB | Kiểm GPU, train/val, resume, chọn best và xuất FP32 |
| [10_evaluate_vnlp_models](notebooks/10_evaluate_vnlp_models.ipynb) | PC i5-14600KF | Đo đủ năm vòng và bảng so sánh riêng |

Notebook 09/10 mặc định chỉ xem; các cờ cài/train/benchmark đều `False`.
Đã kiểm điều phối và chạy chế độ xem trên laptop. Phần train/export model thực
cần kiểm trên PC; cấu hình khởi đầu chưa phải cấu hình tối ưu đã chứng minh cho từng model.

## Bắt đầu trên PC

```powershell
git fetch origin
git switch dev
git pull --ff-only origin dev
```

Nếu Git báo thay đổi cục bộ, lưu chúng trước khi chuyển nhánh; không reset/xoá ép.
Chép riêng **vn-plate-dataset_vnlp.zip** và **VNLP_HANDOFF.txt** sang PC; giải nén
vào `data/prepared/`, rồi kiểm:

```powershell
python .\data\prepared\vn-plate-dataset_vnlp\verify_handoff.py
```

Nếu môi trường PC chưa có, chạy `.\scripts\setup_pc.ps1` trên RTX5070.
Nếu đã cài, dùng lại sau kiểm preflight. Kernel 09: **VN-LPR PC training**;
kernel 10: **VN-LPR CPU benchmark**. Paddle chạy bằng môi trường riêng từ notebook.

Hướng dẫn đầy đủ và prompt tiếp tục: **[docs/vnlp_pc_handoff.md](docs/vnlp_pc_handoff.md)**.
Code không tự train trên laptop; giữ dữ liệu và trọng số ngoài Git.

## Dataset VNLP đã chốt

Kiểm 37.297 ảnh nguồn, giữ **13.076**, loại **24.221**. Đã kiểm tự động toàn nguồn
và có 143 ảnh duyệt trực quan bổ sung; không tuyên bố tất cả đã duyệt thủ công.

| Tập | Nhóm | DET toàn biển | REC dòng chữ |
|---|---:|---:|---:|
| train | 7.037 | 9.211 | 11.997 |
| val | 1.509 | 1.979 | 2.573 |
| test | 1.507 | 1.886 | 2.414 |

Gom theo biển, nguồn/pixel và cảnh gần trước chia tập; kiểm cả JPEG DET/REC thực.
Ảnh không bảo đảm nhãn hoặc crop bị loại, không đổi GT theo dự đoán OCR.
Chi tiết, giới hạn chọn mẫu và quy trình tái dựng: [docs/vnlp_dataset.md](docs/vnlp_dataset.md).
Fingerprint: `55a8706c36467bf8035319872cd734b9c03747c8d9034215930ba78d473ab8cd`.

## Bảy OCR của lượt mới

| Model | Khởi tạo/luồng |
|---|---|
| VietLPR_v1 | Nguồn V2, trọng số mới; DET → crop → REC, EMA và chọn best theo nguồn |
| CCT_S_VN | Fine-tune CCT-S-v1 global Keras trên toàn biển |
| PP-OCRv4_mobile | Fine-tune DET dòng và REC từ pretrained chính thức |
| PP-OCRv6_small | Fine-tune DET dòng và REC từ pretrained chính thức |
| PP-OCRv5_mobile | Fine-tune DET dòng và REC từ pretrained chính thức |
| PP-OCRv6_tiny | Fine-tune DET dòng và REC từ pretrained chính thức |
| LPRNet_VN | Kiến trúc/xử lý VN, trọng số mới; CTC toàn biển |

Profile mới: `configs/ocr/vnlp_training.json`; kết quả: `runs/ocr_vnlp/`.
Chỉ train cập nhật trọng số, val chọn checkpoint/cấu hình, test đánh giá cuối.
Trên PC cần kiểm hội tụ và điều chỉnh theo từng model bằng val trước chốt test.
CCT/Paddle có pretraining bên ngoài; chưa chứng minh toàn bộ lịch sử pretraining
không giao test. Không gọi đây là so sánh thuần kiến trúc hoặc cùng ngân sách train.

## Benchmark

FP32, ONNX Runtime CPU, ảnh trong RAM, batch một ảnh, bốn P-core vật lý,
intra-op 4/inter-op 1, OpenCV một luồng, tắt spinning, warmup 20.
**7 model × 5 vòng = 35 pass**, chạy tuần tự và đổi thứ tự model theo seed.
Speed gồm tiền xử lý đến chuỗi cuối, loại I/O/tải model. Không dùng box GT khi inference.
SD từ năm trung bình vòng; FPS = 1000/Speed; model chậm nhất làm Speedup 1×.
Rank: ACC giảm → CER tăng → Speed tăng. Không ghép kết quả dataset/máy cũ.

Đây là benchmark OCR trên biển đã crop, chủ yếu ảnh đăng kiểm đã lọc. Không suy ra
tốc độ camera → YOLO → OCR hoặc hiệu năng Pi5. Với thứ hạng gần nhau, cần CI và
so sánh ghép cặp theo nhóm biển khi viết paper.

## Cấu trúc

```text
dataset_preparation/          Chuẩn hoá DET/REC, kiểm và bàn giao dữ liệu
ocr/adaptation/               Train/export và benchmark OCR theo profile
plate_detection/, lpr/        Detector đã chốt và ghép pipeline toàn cảnh
third_party/                 Kiến trúc/tiền hậu xử lý nguồn đã pin
configs/ocr/vnlp_training.json  Profile của notebook 09/10
metadata/vnlp/                Sửa nhãn và hồ sơ duyệt cần để tái dựng
requirements/                Môi trường dataset, train và CPU riêng
notebooks/, docs/            Quy trình và hướng dẫn
data/, runs/                 Dữ liệu/model/kết quả cục bộ, ngoài Git
```

## Hồ sơ lịch sử vẫn dùng để truy vết

- Notebook 01 và [docs/dataset.md](docs/dataset.md): dataset v2 cũ, giữ nguyên.
- Notebook 02/03, `adaptation.json` và [docs/pc_training.md](docs/pc_training.md): lượt v2, train sáu OCR và giữ VietLPR đã chốt; không dùng cho lượt VNLP.
- Notebook 04/05: detector nano và luồng toàn cảnh; không trộn số đo vào bảng OCR mới.
- Notebook 06/07: hồ sơ lượng tử hoá trên ThinkPad, khác lượt FP32 PC.

Các nguồn và helper còn được các luồng này gọi vẫn được giữ. Nhánh suy luận/nạp
kiến trúc VietLPR V1 đã bỏ được loại khỏi code. Tên thư mục `third_party/VietLPR_v2`
và tên cấu hình nguồn giữ để đối chiếu với notebook gốc.

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/dataset -q
.\.venv-ocr\Scripts\python.exe -B -m unittest tests.ocr.test_adaptation tests.ocr.test_vnlp_workflow tests.ocr.test_protocol -q
```

Kiểm source/model có Torch và GPU smoke thực hiện trên PC bằng môi trường train.
Không cài lại các bộ GPU vào laptop chỉ để chạy kiểm thử.
