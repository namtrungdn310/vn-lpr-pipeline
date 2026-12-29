# Kết quả thực nghiệm nhận dạng biển số

| Phạm vi | Bảng | Số liệu | LaTeX |
|---|---|---|---|
| Phát hiện biển số YOLO26n-OBB | [Markdown](yolo.md) | [CSV](yolo.csv) | [TeX](yolo.tex) |
| Nhận dạng ký tự, bảy OCR FP32 | [Markdown](ocr.md) | [CSV](ocr.csv) | [TeX](ocr.tex) |
| Lượng tử hóa VietLPR_v1 | [Markdown](vietlpr.md) | [CSV](vietlpr.csv) | [TeX](vietlpr.tex) |

Trong LaTeX, thêm `\usepackage{booktabs}`. Tệp `ocr.tex` đã gồm môi trường `table*`. Hai tệp còn lại chứa `tabular`, có thể đặt trong môi trường bảng của tạp chí. Giữ chú thích về phạm vi đo, đơn vị phần trăm và độ chính xác hỗn hợp khi trích bảng.

[Số liệu chi tiết](metrics.json) gồm trung bình từng vòng, số lỗi, khoảng tin cậy OCR, so sánh ghép cặp, năm seed VietLPR và kiểm tra chéo v2. [Nguồn số liệu](provenance.json) ghi tên lượt chạy tương đối với thư mục `runs` và SHA-256 của các tệp gốc trên PC. Kiểm tra tính nhất quán bằng `python -X utf8 -B -m unittest tests.test_paper -v` từ gốc repo.

## Kết quả có thể báo cáo

- **Detector**. YOLO26n-OBB FP32 đạt AP50–95 **84,7034%**, nhận đúng 282/288 biển tại ngưỡng vận hành và mất trung bình **23,000 ms/ảnh**. Hai bản lượng tử nhỏ hơn nhưng không nhanh hơn theo trung bình năm vòng. INT8 chỉ áp dụng cho backbone 0–10. INT4 chỉ nén trọng số pointwise thuộc module 19–22, block 32. Head vẫn FP32.
- **OCR**. CCT_S_VN đọc đúng 1.886/1.886 biển trong mẫu test. VietLPR_v1 FP32 đọc đúng 1.872/1.886, có 17 lỗi trên 15.027 ký tự và nhanh nhất trong bảy pipeline ở **1,521 ms/biển**. CCT không có lỗi quan sát được nên không dùng bootstrap suy biến để tuyên bố độ chính xác tuyệt đối trên quần thể.
- **VietLPR**. Bản INT8 MatMul giữ nguyên số biển đúng và tổng lỗi ký tự của FP32 ở **1,307 ms/biển**. INT8 Conv + MatMul đọc đúng thêm một biển nhưng thời gian trung bình tăng lên **2,186 ms/biển**. Chênh lệch một biển chưa đủ để kết luận ưu thế tổng quát.

## Thiết kế đánh giá

**Phát hiện biển số.** [Vietnamese License Plate, Roboflow v1](https://universe.roboflow.com/thaos-workspace-ciocz/vietnamese-license-plate-ypfnp) gồm polygon biển dài và ngắn, gộp thành một lớp. Sau cách ly ảnh lỗi và nhóm giao tập còn 3.591 train, 515 val, 258 test với tổng 5.252 OBB. Ảnh train có tăng cường sẵn. Chưa xác nhận độc lập tuyệt đối theo danh tính xe. [Cấu hình](../configs/detection/roboflow_paper.json) và [15 phương án kiểm tra thêm](yolo_validation.md) ghi lại phạm vi tìm kiếm. Giữ checkpoint epoch 150, đầu vào 640 × 640. Tính AP bằng IoU polygon ở 101 mức recall. Precision và recall dùng confidence 0,25 và IoU 0,5. Bảng ghi rõ hai ngưỡng lọc khác nhau cho AP và P/R.

**Đọc biển số.** [VNLP đã tuyển chọn](../docs/vnlp_dataset.md) gồm 9.211 ảnh train, 1.979 val và 1.886 test, chủ yếu từ trung tâm đăng kiểm. ACC là tỷ lệ chuỗi toàn biển đúng sau chuẩn hóa. CER bằng tổng khoảng cách chỉnh sửa chia tổng số ký tự chuẩn. Chọn cấu hình trên validation. Các model có [ngân sách tìm kiếm](../docs/vnlp_reduced_budget.md) và nguồn pretraining khác nhau. VietLPR dùng kiến trúc gốc, lịch `v1_schedule`, seed 45 và `GeometryLPR`. Trung bình ± SD qua năm seed là 99,2153 ± 0,0691% ACC và 0,1211 ± 0,0172% CER.

**Độ bất định.** Các khoảng bootstrap OCR dùng 5.000 lần lấy mẫu lại theo nhóm. Khoảng chênh lệch ACC/CER ghép cặp trong `paired_micro_group_bootstrap` mang tính thăm dò. Hiệu chỉnh Holm chỉ áp dụng cho phép thử riêng về đọc đúng mọi ảnh trong nhóm. Test đã được đánh giá nhiều lần. Trên 1.200 ảnh v2 bổ sung từng dùng khi phát triển, ACC của VietLPR là 76,25% và CCT là 97,83%. Cần đánh giá độc lập trước khi suy rộng sang camera giao thông.

**Tốc độ.** Windows, Intel Core i5-14600K, bốn lõi P vật lý, ONNX Runtime CPU 1.20.1, intra-op 4, inter-op 1, OpenCV một luồng, tắt spinning, batch 1, warmup 20. Thời gian gồm tiền xử lý, suy luận và giải mã, loại đọc ảnh và khởi tạo model. SD mẫu tính trên năm trung bình vòng. FPS = 1.000 / ms. Speedup tính theo model chậm nhất trong từng bảng. Tốc độ OCR tính trên một biển đã crop. Tốc độ detector tính trên một ảnh toàn cảnh. Hai tập test khác nhau nên không cộng FPS hoặc nhân các tỷ lệ để suy ra hiệu năng toàn hệ thống.
