# Dataset VNLP — chuẩn bị và bàn giao

Chạy [notebook 08](../notebooks/08_prepare_vnlp_dataset.ipynb) bằng kernel `.venv`.
Máy mới cài `requirements/dataset-dev.txt`. Notebook chỉ chuẩn bị dữ liệu trên CPU.

Đích: `data/prepared/vn-plate-dataset_vnlp/` và ZIP cùng tên. Giữ nguyên dataset v2
và trọng số cũ. Lượt mới train lại bảy OCR, gồm VietLPR_v1 — đúng kiến trúc trước
đây tên V2. YOLO26n-OBB giữ nguyên.

## Nguồn

- [fict-labs/VNLP](https://github.com/fict-labs/VNLP), 37.297 ảnh.
- ZIP: `data/raw/vnlp/VNLP_detection.zip`.
- SHA256: `f9da66c4cb443375ff40be140628ccfb3dc35f22755d82e341299e05b07a4a21`.
- Bốn số cuối tên ảnh phải đọc là **xmin,ymin,xmax,ymax**, khác mô tả XYWH trong README nguồn.
- Ba trường đầu chưa được chứng minh là camera/track ID; không dùng để tuyên bố độc lập nguồn.

Phần lớn ảnh ở trung tâm đăng kiểm. Trích dẫn các bài tác giả nêu trong README;
không tự suy diễn quyền công bố lại toàn bộ ảnh.

## Luồng chốt dữ liệu

1. Kiểm SHA/CRC, giải mã mọi ảnh, kiểm box và lưu hash pixel.
2. Áp dụng sửa nhãn cụ thể có bằng chứng trong `metadata/vnlp/source_reviews.json`.
   Giữ số 0 đầu; không tự đổi O/0, I/1 hoặc cắt nhãn dài cho vừa model.
3. Gom cùng biển, ảnh nguồn/pixel trùng và cảnh rất gần. Liên kết cảnh chỉ để chia
   tập bảo thủ, không biến nhãn hai biển khác nhau thành cùng GT.
4. DB định vị dòng trên toàn biển, rồi fit nét và nắn REC. Không chia nửa ảnh cố
   định. Nhánh lỗi được thử fit nét cũ sau định vị DB; không dựng crop mặc định.
5. Kiểm vùng chứa từng ký tự nằm trong box bằng bộ fit nét độc lập trên mọi ảnh
   đủ điều kiện; chặn crop mất nét hoặc lấy thêm viền biển. Không giao dòng,
   đúng biên ảnh crop biển.
6. Kiểm độ phân giải theo số ký tự, tương phản và độ nét của REC JPEG thực.
   Đối chiếu nhãn bằng crop thực và vùng mở rộng đã che dòng bên cạnh.
7. Giữ khi hai crop khớp GT với tin cậy cao; hoặc có nhiều ảnh nguồn khác nhau
   cùng biển đủ mạnh để đối chiếu. Không đếm JPEG trùng thành hai bằng chứng.
   Không sửa nhãn nguồn thành dự đoán OCR.
8. Xem trực quan mẫu cố định ở cả nhóm được giữ và nhóm chưa xác minh được.
   Lưu quyết định trực quan riêng, không gọi mọi ảnh là đã duyệt thủ công.
9. Loại mẫu còn không bảo đảm, ghi lý do từng ảnh. Mẫu bị loại không nằm trong
   thư mục ảnh bàn giao; ZIP gốc được giữ để tái kiểm.
10. Kiểm pixel DET/REC sau JPEG. Trùng pixel phải cùng split; cùng đầu số nhưng
    khác pixel không tự bị gom. Cùng đầu vào mà khác nhãn phải bị chặn và loại.
11. Chia **nhóm được giữ**. Mục tiêu 70/15/15, ngân sách tối thiểu 1.000 train,
    500 val, 1.000 test. Khi cần, chuyển cả nhóm theo hash trước train; không nới
    chất lượng để tăng cỡ mẫu và không dùng kết quả benchmark để chọn split.
12. Xuất, kiểm mọi file/nhãn/recipe, tái tạo DET và REC từ nguồn so từng byte, kiểm trùng
    khác split, đóng ZIP rồi đối chiếu CRC/SHA từng thành phần.

Cấu hình: `configs/dataset/vnlp.json`, `configs/dataset/vnlp_curation.json`.
Giữ/loại không đọc split và không dùng dự đoán của bảy model sẽ xếp hạng.
Nhãn MD/NN mười ký tự có thể hợp lệ; không loại chỉ để vừa CCT chín slot.

## Bằng chứng và giới hạn

Công cụ annotation cố định: PP-OCRv3 DB và
[English PP-OCRv3](https://huggingface.co/SWHL/RapidOCR/tree/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv3).
Trọng số English nằm trong `data/tools/annotation/`, có kiểm SHA, không vào Git.
Input BGR cao 48 px theo [cấu hình PaddleOCR nguồn](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.6/configs/rec/PP-OCRv3/en_PP-OCRv3_rec.yml).

Tin cậy của OCR không phải xác suất GT chắc chắn đúng. Việc lọc tự động có thể
thiên về kiểu ảnh công cụ xác minh được. Đây là **tập đã lọc chất lượng**, không
đại diện mọi camera giao thông; thứ hạng chỉ áp dụng phạm vi đó. Có xem trực quan
bổ sung, không tuyên bố toàn bộ nguồn được người duyệt thủ công hoặc tuyệt đối
không còn lỗi.

## Bộ bàn giao

```text
vn-plate-dataset_vnlp/
  train/{det,rec}/images/*.jpg
  train/det/det_labels.txt
  train/rec/rec_labels.txt
  val/                       # cùng cấu trúc
  test/                      # cùng cấu trúc
  samples.jsonl              # chỉ các ảnh được giữ
  review_decisions.json      # quyết định mọi ảnh nguồn
  curation_evidence.jsonl     # bằng chứng, không dùng làm input train
  curation_receipt.json
  family_anchors.json
  repair_guard.json
  grouping_links.json
  pixel_inventory.json
  pixel_conflicts.json
  selection_summary.json
  source_reviews.json
  manifest.json
  verify_handoff.py
  README.md
```

DET là toàn biển, polygon ôm từng dòng. REC nắn từ cùng polygon trên pixel nguồn,
JPEG chất lượng 95; không làm nét hay phóng đại ảnh thành phẩm. Hai ảnh đối chiếu
của công cụ không được tính thành hai mẫu dataset.

Sau giải nén trên PC, chạy trong dataset: `python verify_handoff.py`.
Lệnh dùng Python chuẩn để kiểm checksum, cấu trúc, liên kết và split từ hồ sơ đã
chốt; không cần ZIP gốc hoặc framework train. Kiểm pixel và tái tạo từ nguồn đã
chạy trước đóng gói. SHA ZIP và số ảnh thực tế có trong `VNLP_HANDOFF.txt` cạnh ZIP.

Muốn tái chuẩn hoá cần ZIP nguồn đúng SHA và môi trường dataset. Hồ sơ sáu crop
pilot cùng 143 ảnh đã xem bổ sung được lưu trong `metadata/vnlp/review_inputs.json`;
notebook tự khôi phục hồ sơ khi dựng trên máy mới. Các lượt tự động được tính lại.
Giữ `runs/vnlp_preparation/` giúp dùng checkpoint thay vì chạy lại toàn nguồn;
Git không mang checkpoint, ảnh hoặc trọng số annotation.

## Kết quả chốt

Toàn nguồn **37.297 ảnh** có quyết định: giữ **13.076**, loại **24.221**.
Đã xem trực quan bổ sung **143 ảnh**, bao gồm mẫu trước và sau khi siết kiểm nét;
các ảnh còn lại được kiểm tự động, không gọi là duyệt thủ công.

| Tập | Nhóm | DET toàn biển | REC dòng chữ |
|---|---:|---:|---:|
| train | 7.037 | 9.211 | 11.997 |
| val | 1.509 | 1.979 | 2.573 |
| test | 1.507 | 1.886 | 2.414 |
| Tổng | 10.053 | 13.076 | 16.984 |

Cùng biển và họ ảnh nguồn được giữ cùng nhóm. Bộ lọc còn chặn ảnh DET/REC trùng
pixel hoặc nhãn mâu thuẫn; không tuyên bố biết mọi quan hệ camera/video tiềm ẩn.
Không tăng số test bằng augmentation hoặc coi mỗi crop dòng là một biển độc lập.

## Lượt train trên PC

Chốt manifest trước train. Train cập nhật trọng số, val chọn checkpoint, test đo
cuối. Dùng `label_statistics` trong manifest để tạo head, không cắt nhãn cho vừa.

Profile VNLP cho **cả bảy** OCR nằm trong `configs/ocr/vnlp_training.json`:
[notebook 09](../notebooks/09_train_vnlp_models.ipynb) train/val/export trên RTX5070,
[notebook 10](../notebooks/10_evaluate_vnlp_models.ipynb) đo trên CPU i5-14600KF.
`configs/ocr/adaptation.json` thuộc v2 cũ và giữ VietLPR không train; không chạy nó
rồi gọi là lượt VNLP. Không dùng
checkpoint đã học VNLP test hoặc không rõ lịch sử để tuyên bố test độc lập.

VietLPR và LPRNet khởi tạo mới; CCT dùng checkpoint global trainable và Paddle dùng
pretrained chính thức. LPRNet không nạp trọng số VN cũ vì chưa rõ giao tập test.
Lịch sử pretraining bên ngoài của CCT/Paddle chưa được chứng minh hoàn toàn độc lập;
công bố giới hạn này khi viết paper. Các tham số nguồn, số epoch và cách chọn best
được lưu theo model, không tuyên bố mọi model có cùng ngân sách train.

Train GPU RTX 5070 trên PC, xuất FP32. Benchmark i5-14600KF theo protocol đã chốt:
ONNX Runtime CPU, ảnh trong RAM, 4 P-core, không spinning, warmup và 5 lượt.
Không trộn bảng dataset/phần cứng cũ vào lượt mới.
