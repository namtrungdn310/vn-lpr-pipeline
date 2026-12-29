**YOLO26n-OBB · Roboflow v1 · exact polygon IoU · i5-14600K, 4 lõi P vật lý.**

| Rank | Model | mAP50 (%) | mAP50–95 (%) | P (%) | R (%) | Speed ± SD (ms/ảnh) | FPS | Speedup | Size (MB) | Val gate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | YOLO26n-OBB_fp32 | 97.8798 | 84.7034 | 95.2703 | 97.9167 | 23.000 ± 0.411 | 43.48 | 1.04× | 9.985 | Đạt |
| 2 | YOLO26n-OBB_int8 | 97.8792 | 84.6916 | 95.2542 | 97.5694 | 23.886 ± 1.630 | 41.87 | 1.00× | 6.081 | Đạt |
| 3 | YOLO26n-OBB_int4 | 97.9098 | 84.6464 | 95.9184 | 97.9167 | 23.462 ± 0.306 | 42.62 | 1.02× | 8.745 | Đạt |

Cùng một checkpoint FP32 được chọn bằng validation. INT8 hiệu chuẩn từ 256 ảnh train. INT4 chỉ nén weight của các pointwise Conv đủ điều kiện. Detector head và các phép còn lại giữ FP32.

- **fp32**: Original architecture YOLO26n-OBB FP32, fixed640 input
- **int8**: W8A8 uint8/int8 QDQ on backbone modules0-10; detector head and other ops FP32
- **int4**: W4A32 pointwise weights in modules19-22, block32. Backbone0-10, head23 and remaining operations FP32

P/R tại confidence 0,25, polygon IoU 0,5, maxDet=20. AP dùng confidence≥0,001, maxDet=300, 101 mức recall. Một lớp biển số nên mAP bằng AP của lớp đó. Metric polygon IoU khác ProbIoU trong hồ sơ Ultralytics 8.4.14 cũ. Không so trực tiếp hai bộ số.

Speed gồm letterbox + ONNX + decode trên mỗi ảnh toàn cảnh. Không gồm đọc file, khởi tạo, ghi tiến độ, crop hoặc OCR. Batch1, ORT intra4/inter1, OpenCV1, tắt spinning, warmup20, năm process đo độc lập. SD là SD mẫu của năm trung bình vòng. Speedup lấy bản chậm nhất làm 1. Không suy ra FPS toàn hệ thống OCR từ đây.

Dataset gồm 3.591 train / 515 val / 258 test, 5.252 OBB. Giữ đúng phép chuẩn hóa, đệm biên và cách ly các nhóm đã duyệt. Đây là bộ công khai với ảnh train đã tăng cường offline, chưa chứng nhận mọi danh tính xe độc lập hoặc mọi nguồn pretraining. Phạm vi thử nghiệm hữu hạn.
