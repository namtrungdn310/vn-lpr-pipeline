# Kiểm chứng VietLPR trên VNLP

Khi ACC trên validation gần nhau, ưu tiên CER thấp hơn. Chưa chốt ngưỡng chênh lệch ACC cụ thể. Nghiên cứu này xếp theo CER tăng dần, sau đó theo ACC giảm dần.

## Bằng chứng ban đầu — chỉ validation

| Luồng | ACC (%) | CER (%) | Đúng / tổng | Lỗi ký tự |
|---|---:|---:|---:|---:|
| Cặp người dùng chốt, runtime gốc | 99.039919 | 0.297978 | 1960 / 1979 | 47 |
| Cùng trọng số, sửa thứ tự góc trước warp | 99.343103 | 0.107779 | 1966 / 1979 | 17 |
| Chẩn đoán dùng box GT | 99.696817 | 0.057060 | 1973 / 1979 | 9 |

Hàng GT chỉ dùng để phân tích, không phải kết quả triển khai. 16/19 lỗi gốc được sửa khi dùng box GT; không được suy diễn cả 16 đều do DET. Crop GT và crop dự đoán khác phân phối và kích thước. Sáu lỗi thực tế có thứ tự góc bắt đầu từ góc trên phải, khiến cạnh đứng được ánh xạ thành chiều ngang REC: ảnh dòng chữ bị xoay 90°. Đã tái hiện bằng ảnh và kiểm thử hình học, rồi sửa bằng thứ tự `[tl,tr,br,bl]` trong hệ tọa độ ảnh thật. Trọng số ONNX gốc không đổi. Kết quả sau sửa vẫn còn lỗi hình học/phân phối crop và lỗi nhận dạng cần kiểm chứng tiếp.

`baseline_audit.json`, `geometry_only.json`, `validation_errors.png`, `crop_comparison.png` nằm trong `runs/ocr_vnlp/research/paper_vietlpr/` (vật lý ở `D:\training\vn-lpr-pipeline\runs\ocr_vnlp\research\paper_vietlpr`). Không dùng test để chẩn đoán/tối ưu. Kiểm tra giao nhóm/pixel chỉ đọc ID metadata của các split; kết quả không có giao nhóm, ảnh pixel hay crop pixel giữa các split. Không có nhãn train vượt khả năng timestep CTC.

## Thí nghiệm đã định trước

Xem cấu hình [vietlpr_paper_research.json](../configs/ocr/vietlpr_paper_research.json). Tối đa **11 lượt DET+REC**, mỗi task 200 epoch:

1. `v1_schedule`: nguyên kiến trúc V1, sửa góc ở cả train/inference, chạy hết cosine tới pha LR thấp, chọn checkpoint theo CER toàn biển rồi ACC.
2. `v1_resolution160`: như trên, tăng độ phân giải DET 128→160; số tham số không đổi.
3. `v1_fpn64`: DET FPN 48→64; giữ backbone, cấu trúc DET→REC và toàn bộ REC. Đây là biến thể kiến trúc nhỏ, phải ghi tên riêng.

Ba lượt pilot dùng seed 42. Chọn một cấu hình nguyên kiến trúc bằng validation, rồi lặp lại cấu hình đó và FPN64 với seed 43–46. Báo cáo cả năm seed và riêng bốn seed xác nhận; không che ảnh hưởng chọn cấu hình từ pilot.

Khởi tạo DET bằng seed, REC bằng seed+10000 ngay trước khi tạo model, để thay số kênh FPN không vô tình làm thay đổi trọng số REC ban đầu. Trong cùng seed, hai nhánh dùng cùng khởi tạo REC và cùng quy tắc augmentation; crop dự đoán khác nhau là tác động dự kiến của DET.

LR DET .004 và REC .00075 lấy từ hai thành phần người dùng đã chốt. Batch 16/64, AdamW, EMA, augmentation gốc giữ cùng cấu hình giữa các nhánh. Native checkpoint chính xác của hai thành phần pin đã bị quy trình cũ prune; các lượt nghiên cứu khởi tạo ngẫu nhiên mới, không giả vờ warm-start từ ONNX đã fusion. Dừng sớm được bỏ để lịch cosine thực sự đi tới cuối. Đây là tối ưu protocol tổng hợp; không gán toàn bộ chênh lệch cho riêng lịch LR.

DET checkpoint được chọn bằng CER toàn biển với REC pin cố định. REC được train với crop từ chính DET đã chọn của lượt đó, rồi chọn bằng CER toàn biển với DET đó. Chạy validation toàn biển mỗi năm epoch; không dùng box GT trong luồng này. Đánh giá chọn checkpoint bằng FP32; AMP chỉ phục vụ train. Export dùng cấu trúc deploy và kiểm native↔deploy↔ONNX hiện có, đồng thời đo lại toàn bộ validation bằng runtime sửa góc. Model nghiên cứu có adapter riêng: dùng `lpr_infer.py` đi cùng export, không nạp qua adapter canonical cũ rồi gọi đó là model đã sửa.

Best/last lưu nguyên tử; last có optimizer, scheduler, scaler, EMA và RNG Python/NumPy/Torch CPU/CUDA. Resume từ cuối epoch đã hoàn tất. Checkpoint EMA mỗi năm epoch được giữ cho truy vết. Kiểm thử CPU xác nhận resume khớp lượt không gián đoạn; không cam kết CUDA CTC bitwise deterministic trên mọi lần chạy. RAM còn dưới 4 GiB hoặc commit ≥90% ba mẫu liên tiếp sẽ dừng worker và retry có giới hạn; không ép máy dùng hết RAM.

GradScaler khởi tạo ở 1024, chỉ tăng scheduler/EMA khi optimizer thực sự cập nhật. Smoke dùng 64 mẫu train/val đầu tiên cho hai epoch mỗi task, yêu cầu có cập nhật optimizer thành công và export parity; số ACC ở smoke không dùng để chọn cấu hình. Chọn checkpoint toàn biển trong smoke vẫn dùng validation, không chạm test.

## Kết quả chốt

Bảng [bảy OCR FP32](../paper/ocr.md) có một dòng VietLPR_v1 dùng `v1_schedule` seed 45 với adapter `GeometryLPR`. Các cấu hình khác dùng để so sánh trên validation. Khi chọn ứng viên VietLPR, CER là tiêu chí ưu tiên rồi đến ACC. Thứ tự hiển thị bảng bảy model theo ACC giảm dần, CER tăng dần, sau đó độ trễ tăng dần.

[Năm seed và số liệu ghép cặp](../paper/metrics.json) được báo cáo riêng. Không chọn lại seed sau khi xem test. [Hướng dẫn trích bảng](../paper/README.md) mô tả giới hạn của dữ liệu đã tuyển chọn và kết quả đối chiếu trên v2.
