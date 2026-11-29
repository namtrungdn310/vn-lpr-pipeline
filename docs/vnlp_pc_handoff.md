# Chạy lượt VNLP trên PC

Train trên **PC Windows 11, RTX 5070 12 GB**. Benchmark trên **CPU i5-14600KF** của
cùng PC. Laptop dùng chuẩn bị dữ liệu và xem notebook.

- `08_prepare_vnlp_dataset.ipynb`: bộ dữ liệu đã chốt.
- `09_train_vnlp_models.ipynb`: train/val, resume và xuất ONNX FP32 cho bảy OCR.
- `10_evaluate_vnlp_models.ipynb`: năm vòng benchmark và bảng so sánh riêng.

Profile: `configs/ocr/vnlp_training.json`. Kết quả: `runs/ocr_vnlp/`.
Notebook 02/03 và `adaptation.json` thuộc lượt v2 lịch sử.

## Dữ liệu

Trên PC, đồng bộ code từ `dev` trước:

```powershell
git fetch origin
git switch dev
git pull --ff-only origin dev
```

Nếu Git báo thay đổi cục bộ, lưu chúng trước khi chuyển nhánh; không dùng reset/xoá ép.

Chép riêng `vn-plate-dataset_vnlp.zip` cùng `VNLP_HANDOFF.txt` sang PC. So SHA:

```powershell
Get-FileHash .\vn-plate-dataset_vnlp.zip -Algorithm SHA256
```

SHA đã chốt: `649a9dd30290b295e87a65bbb88efcabbe03295cc5068f142a0897d164163419`.
Giải nén vào `data/prepared/`, rồi kiểm:

```powershell
python .\data\prepared\vn-plate-dataset_vnlp\verify_handoff.py
```

Train 9211 DET / 11997 REC; val 1979 / 2573; test 1886 / 2414, thuộc 1507 nhóm.
Không đổi nhãn, split hoặc lọc lại test theo kết quả model. ZIP/model nằm ngoài Git.

## Notebook 09

Chọn kernel **VN-LPR PC training** (`.venv-train-torch`). Cell đầu chọn profile
VNLP cho cả tiến trình con. Paddle tự chạy bằng `.venv-train-paddle`.

Nếu cần cài môi trường trên PC, chạy `scripts/setup_pc.ps1`, hoặc bật `RUN_SETUP`
trong notebook. Cell này kiểm RTX5070 trước khi gọi cài. Nếu môi trường đã có,
giữ `RUN_SETUP=False`. Không cài bộ GPU vào laptop.

Đọc cell kiểm dataset/model. Bật `RUN_PREPARE=True` để kiểm đầy đủ dữ liệu và tạo
đầu vào train/val. Bật `RUN_SMOKE=True` để kiểm một epoch ít mẫu VietLPR,
resume và export theo nguồn V2; file kiểm nằm tạm trong `runs/smoke/`, không vào
lượt chính. Sau khi đạt, bật `RUN_TRAIN=True`, chạy lần lượt bảy cell model.
Suite cũng tự kiểm GPU, checksum và chuẩn bị dữ liệu trước train. Chạy lại cùng
cấu hình để resume; model đã frozen hợp lệ được bỏ qua.

| Model | Khởi tạo / luồng |
|---|---|
| VietLPR_v1 | Kiến trúc gốc V2 đổi tên, trọng số mới; DET → crop → REC theo nguồn |
| CCT_S_VN | Fine-tune checkpoint CCT-S-v1 global Keras, toàn biển |
| PP-OCRv4_mobile | Pretrained chính thức, train lại DET và REC |
| PP-OCRv6_small | Pretrained chính thức, train lại DET và REC |
| PP-OCRv5_mobile | Pretrained chính thức, train lại DET và REC |
| PP-OCRv6_tiny | Pretrained chính thức, train lại DET và REC |
| LPRNet_VN | Kiến trúc/xử lý VN, trọng số mới; CTC toàn biển |

LPRNet không nạp checkpoint VN cũ vì chưa rõ giao tập test VNLP. CCT/Paddle dùng
pretrained bên ngoài; chưa chứng minh toàn bộ lịch sử pretraining không giao test.
Công bố nguồn và giới hạn này khi viết paper. Không gọi đây là so sánh mọi model
đều train từ đầu hoặc đều dùng chung pretraining.

Giữ thông số nguồn VietLPR, gồm EMA, jitter và crop DET chỉ từ train. CCT/LPRNet
chọn best theo val ACC/CER; Paddle theo metric nguồn. Epoch và ngân sách train
được lưu theo model: VietLPR nguồn DET/REC tối đa 200 epoch, các adapter còn lại
100 epoch theo profile; không gọi là ngân sách train giống nhau.

Đây là cấu hình khởi đầu, chưa phải cấu hình tối ưu đã xác nhận trên VNLP.
Trên PC cần theo dõi loss/ACC/CER của val, điều chỉnh theo từng model khi cần
và chốt toàn bộ lựa chọn trước khi đo test. Năm vòng benchmark chỉ đánh giá
độ ổn định thời gian, không thay thế việc kiểm hội tụ hoặc biến thiên train.

Đầu ra từng model: `runs/ocr_vnlp/<Model>/onnx/`, kèm `frozen.json`. FP32 được kiểm
bằng graph và parity native/ONNX trên val. YOLO26n-OBB và kết quả lịch sử giữ nguyên.

## Notebook 10

Chọn kernel **VN-LPR CPU benchmark** (`.venv-benchmark`). Sau khi đủ bảy frozen,
bật `RUN_BENCHMARK=True`. Mặc định resume lượt đo đang có cùng manifest; thay
code/config/model/máy đo sẽ bị từ chối.

Protocol: ONNX Runtime CPU, ảnh trong RAM, batch 1, bốn P-core vật lý, intra-op 4,
inter-op 1, OpenCV 1, không spinning, warmup 20, năm vòng đầy đủ. Đo tuần tự,
đổi thứ tự model theo seed. Speed gồm tiền xử lý → suy luận → hậu xử lý đến
chuỗi cuối; không tính đọc đĩa/tải model. Không dùng box GT khi inference.

Bảng chỉ xuất hiện sau **35 pass**: Rank, Model, ACC, CER, Speed ± SD, FPS, Speedup.
Rank theo ACC giảm → CER tăng → Speed tăng; model chậm nhất làm Speedup 1×.
SD tính từ năm trung bình vòng, FPS = 1000/Speed. Không ghép số đo laptop/v2 cũ.
Kết quả gốc, CSV, Markdown và manifest nằm trong `runs/ocr_vnlp/benchmark/`.

Nếu hai model gần nhau, bổ sung khoảng tin cậy ACC và so sánh ghép cặp theo nhóm
biển trước khi kết luận trên paper. Tập đã lọc chủ yếu ảnh đăng kiểm; không suy
ra thứ hạng cho mọi camera giao thông.

## Prompt tiếp tục trên PC

```text
Tiếp tục dự án vn-lpr-pipeline trên PC Windows11, RTX5070 12GB, i5-14600KF.
Đọc docs/vnlp_pc_handoff.md. Dùng notebook09/10 và vnlp_training.json, không dùng
profile adaptation v2 cũ. Xác nhận dataset ZIP SHA, chạy verify_handoff.py và kiểm
đúng fingerprint 55a8706c36467bf8035319872cd734b9c03747c8d9034215930ba78d473ab8cd.
Kiểm môi trường hiện có trước khi cài; chạy GPU preflight rồi xác minh train ->
resume -> export/parity trên PC trước lượt dài. Code điều phối và chế độ xem đã
được kiểm trên laptop; GPU/model thực chưa được thử trong lượt chuẩn bị này.
Train đủ bảy OCR trên train/val, xuất FP32. VietLPR_v1 phải là kiến trúc gốc V2
đổi tên. Không khôi phục model V1 đã bỏ, không nạp trọng số cũ có thể đã học test.
Không đổi dataset/split/chuẩn hoá hoặc dùng val/test để tăng train. Giữ YOLO26n-OBB.
Chọn checkpoint bằng val, đo test cuối theo notebook10, đủ 35 pass trên đúng CPU,
giữ protocol RAM/4Pcore/noSpin/5round. Lưu output thực và bảng riêng của VNLP.
Không tự push dữ liệu, ZIP hoặc model. Không tuyên bố pretraining độc lập hoàn
toàn hoặc mọi ảnh đã duyệt thủ công; công bố đúng phạm vi và giới hạn dữ liệu.
```
