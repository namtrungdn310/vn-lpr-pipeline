| Rank | Model | ACC (%) | CER (%) | Speed ± SD (ms/ảnh) | FPS | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CCT_S_VN | 100.0000 | 0.0000 | 21.722 ± 0.549 | 46.04 | 32.50× |
| 2 | PP-OCRv5_mobile | 99.8409 | 0.0333 | 45.639 ± 0.381 | 21.91 | 15.47× |
| 3 | PP-OCRv4_mobile | 99.4698 | 0.0665 | 65.493 ± 0.415 | 15.27 | 10.78× |
| 4 | VietLPR_v1 | 99.2577 | 0.1131 | 1.521 ± 0.234 | 657.29 | 463.99× |
| 5 | PP-OCRv6_tiny | 98.9396 | 0.2795 | 10.193 ± 0.248 | 98.11 | 69.25× |
| 6 | PP-OCRv6_small | 98.7275 | 0.4392 | 705.922 ± 1.129 | 1.42 | 1.00× |
| 7 | LPRNet_VN | 88.2291 | 2.8083 | 3.371 ± 0.211 | 296.68 | 209.44× |

FP32, i5-14600K, bốn lõi vật lý, batch 1, năm vòng. Ảnh crop biển → chuỗi ký tự. Thời gian không gồm YOLO, đọc file hoặc khởi tạo model. Speedup lấy pipeline chậm nhất làm chuẩn 1. Test hiện tại là đánh giá lặp lại trên tập VNLP đã tuyển chọn. Bộ v2 là kiểm chứng bổ sung từng được dùng trong phát triển. Không khẳng định test hoàn toàn mới, ngân sách train ngang nhau hoặc tối ưu toàn cục.
