# Run All trên PC

PC **Windows 11 • RTX 5070 12 GB • i5-14600KF**. Laptop chỉ chuẩn bị dữ liệu và đọc kết quả.
VietLPR_v1 là **kiến trúc nguồn V2 đổi tên**, không phải V1 cũ. YOLO26n-OBB giữ nguyên.

## Chuẩn bị một lần

1. Có Git, Python 3.11, VS Code/Jupyter và driver NVIDIA hỗ trợ CUDA 12.9.
2. Đồng bộ code:

   ```powershell
   git fetch origin
   git switch dev
   git pull --ff-only origin dev
   ```

   Nếu Git báo thay đổi cục bộ, lưu chúng trước; không reset/xoá ép.
3. Chép **vn-plate-dataset_vnlp.zip** vào gốc dự án hoặc `data/prepared/`.
   Không cần ZIP nguồn 3,7 GB hay chạy lại08. SHA256:
   `649a9dd30290b295e87a65bbb88efcabbe03295cc5068f142a0897d164163419`.
4. Chọn kernel Python đang hoạt động. Notebook dùng thư viện chuẩn để bootstrap;
   framework luôn chạy bằng venv riêng. Nếu chưa có kernel, cài `ipykernel` vào
   Python mở notebook. Có thể dùng kernel **VN-LPR PC training** cho09 và
   **VN-LPR CPU benchmark** cho10/11 khi đã được đăng ký.
5. Cắm nguồn, giữ máy hoạt động, có mạng tải package/pretrained lần đầu và ít nhất
   **35 GiB trống trên ổ dự án trước mỗi trial**. Đóng tác vụ nặng khi đo tốc độ.

Chạy **09 Run All → đợi hoàn tất → 10 Run All → 11 Run All**.
Không cần chat tiếp với Codex để điều phối công việc thông thường.

## 09 — Tự train và chọn cấu hình

Notebook tự kiểm CPU/GPU, ZIP SHA/CRC/đường dẫn an toàn, giải nén nếu chưa có,
kiểm toàn bộ checksum/cấu trúc/liên kết nhãn/split, tái dùng hoặc cài venv riêng,
kiểm GPU forward/backward thật và checkout nguồn đã pin. Đầu vào train/val dùng
chung; không đổi nhãn/split. Từng model train/export thử một epoch ít mẫu trước
khi train dài.

Mỗi model có **3 LR ban đầu + tối đa2 trial thích nghi** bằng val: thăm dò biên LR,
hoặc tăng epoch khi best còn nằm cuối đường học/thiếu đường học. Gia hạn tạo trial
mới với lịch LR mới, không sửa lịch checkpoint đang resume. So toàn pipeline trên
val: ACC giảm → CER tăng → thứ tự trial khi hoà. Trong từng trial vẫn chọn checkpoint
theo metric nguồn. Đủ bảy FP32 cùng study mới cho phép10/11 chạy.

| Model | Khởi tạo/luồng | Epoch cơ sở | LR thử ban đầu |
|---|---|---:|---|
| VietLPR_v1 | Nguồn V2; random; EMA, DET → crop → REC | 200/task | DET .002, REC .0015 × {.5, 1, 2} |
| CCT_S_VN | CCT-S-v1 global Keras; toàn biển | 100 | .0001 × {.3, 1, 3} |
| PP-OCRv4_mobile | Pretrained chính thức; DET và REC | 100/task | LR riêng YAML nguồn × {.1, .3, 1} |
| PP-OCRv6_small | Pretrained chính thức; DET và REC | 100/task | LR riêng YAML nguồn × {.1, .3, 1} |
| PP-OCRv5_mobile | Pretrained chính thức; DET và REC | 100/task | LR riêng YAML nguồn × {.1, .3, 1} |
| PP-OCRv6_tiny | Pretrained chính thức; DET và REC | 100/task | LR riêng YAML nguồn × {.1, .3, 1} |
| LPRNet_VN | Kiến trúc/xử lý VN; random; CTC toàn biển | 100 | .0005 × {.2, 1, 2} |

Ngân sách tối đa5 trial đầy đủ/model, epoch tối đa2× cơ sở. Chọn tốt nhất trong
các cấu hình hợp lệ đã thử, **không chứng minh tối ưu toàn cục**. Bảng val ghi
`convergence`, kể cả khi chưa thấy hội tụ. Cùng số trial không có nghĩa cùng compute
hay cùng pretraining. Lịch sử pretraining ngoài của CCT/Paddle chưa được chứng minh
hoàn toàn độc lập với test; phải công bố khi viết paper.

OOM tự tạo attempt riêng, giảm batch tối đa ba lần. Checkpoint hỏng được thử lại
trong attempt riêng. Loss NaN/Inf loại trial. Lỗi chưa biết, checksum sai, thiếu
đĩa hoặc driver lỗi sẽ dừng và chỉ rõ log; không bảo đảm tự sửa mọi lỗi máy.
Ngắt/mất điện thì mở lại **Run All**: dùng lại trial đã xong, resume checkpoint
hợp lệ. Không đổi code/config/dataset giữa lượt dài nếu muốn resume cùng study.

Đầu ra:

- `runs/ocr_vnlp/<Model>/onnx/`: FP32 được chọn.
- `frozen.json`, `selection.json` cạnh ONNX: SHA, cấu hình train thật, val scores,
  nguồn kiến trúc và trial được chọn.
- `runs/ocr_vnlp/tuning/<study>/<Model>/`: profile, checkpoint, history, log,
  val predictions và kết quả thử.
- `runs/ocr_vnlp/data/`: đầu vào train/val dùng chung.
- `runs/pc_setup/assets/`: pretrained dùng chung, tránh tải trùng mỗi trial.

Chỉ xoá checkpoint native trial không thắng sau khi chọn xong trong study đó;
giữ checkpoint thắng, ONNX, history, log và bằng chứng val. Dữ liệu/YOLO giữ nguyên.

## 10 — Benchmark bảy FP32

Run All kiểm đủ model cùng study rồi đo **7×5=35 pass**, toàn **1.886 ảnh biển test**,
thuộc1.507 nhóm. ONNX Runtime CPU1.20.1, ảnh RAM, batch một biển, 4 P-core vật lý,
intra-op4/inter-op1, OpenCV1, tắt spinning, warmup20. REC nguồn có thể gom các dòng
cùng biển thành batch. Speed gồm tiền xử lý → suy luận → hậu xử lý đến chuỗi cuối,
loại đọc đĩa/tải model; không dùng box GT khi inference. Thứ tự model/ảnh xáo theo
seed. Mỗi pass một tiến trình, lưu SHA/CPU affinity/nguồn điện; Run All lại tiếp tục
pass chưa xong.

Rank ACC giảm → CER tăng → Speed tăng; chậm nhất1×. SD mẫu từ năm trung bình vòng;
FPS=1000/Speed. Raw predictions/timing, CSV, Markdown, manifest:
`runs/ocr_vnlp/benchmark/`.

## 11 — Lượng tử VietLPR mới

Dùng đúng FP32 vừa chốt ở09:

- Calibration train:256 DET +128 REC và crop DET FP32 dự đoán trên train.
- Năm ứng viên INT8 (Conv S8S8/U8S8/U8U8, MatMul động), hai INT4 block32/128.
- Chọn speed toàn val trong3 vòng; ACC giảm tối đa0,5 điểm %, CER tăng tối đa
  0,2 điểm %. Không ai đạt thì báo **Val gate FAIL**, không giả nhãn lượng tử.
- Đóng băng rồi đo FP32/INT8/INT4 bằng **cùng hàm/protocol với10**, đủ **3×5=15 pass**.
- Rank FPS giảm, chậm nhất1×, Size cả DET+REC ONNX (MB thập phân).
  Bản còn phép tính chính FP32 ghi **mixed**, kể cả INT8.

FP32 đo lại cùng INT8/INT4; cùng protocol không có nghĩa FPS hai thời điểm phải trùng.
Không ép khớp bằng cách sao chép FPS10. Lượng tử có thể chậm hơn FP32 trên CPU thật.
Model/recipe/val trials/graph inventory/raw timing: `runs/ocr_vnlp/quantization/`.
Không lượng tử lại YOLO ở11.

## Phạm vi xác minh

Đã kiểm điều phối notebook giả lập, phục hồi OOM, chọn bằng val, hàng rào test,
profile độc lập, hàm đo chung và graph INT8/INT4 mẫu chạy thật trên CPU laptop.
Chưa train/export model thật RTX5070 trong lượt chuẩn bị. Notebook09 kiểm
train/export thật từng model trước trial dài trên PC.

VNLP đã lọc chủ yếu ảnh đăng kiểm. Năm vòng timing không thay thế nhiều seed train
hoặc khoảng tin cậy ACC; không suy rộng sang mọi camera/Pi5. Không sửa GT/split hay
tune theo test rồi gọi đó là test độc lập. Dữ liệu, ZIP, model và kết quả ngoài Git.
