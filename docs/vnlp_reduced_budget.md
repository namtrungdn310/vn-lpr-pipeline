# Ngân sách huấn luyện OCR trên VNLP

| Model | Ngân sách thực hiện |
|---|---:|
| VietLPR_v1 | Giữ kết quả đã hoàn tất, không train thêm |
| CCT_S_VN | Giữ kết quả đã hoàn tất, không train thêm |
| PP-OCRv4_mobile | Một lượt đã hoàn tất: `initial_1` |
| PP-OCRv5_mobile | Một lượt: `initial_1` |
| PP-OCRv6_small | Hai lượt: `initial_1`, `initial_2` |
| PP-OCRv6_tiny | Hai lượt: `initial_1`, `initial_2` |
| LPRNet_VN | Hai lượt: `initial_1`, `initial_2` |

Không chạy lượt adaptive. Một lượt Paddle bao gồm cả DET và REC; smoke kiểm GPU và đánh giá pretrained epoch0 không phải lượt train đầy đủ. Đánh giá cặp DET/REC và hậu xử lý trên validation vẫn giữ để chọn kết quả hợp lệ trong ngân sách này.

PP-OCRv4 `initial_1` đã xong DET 100/100 và REC 100/100. `initial_2` đã dừng có chủ đích, giữ checkpoint DET epoch 22 cùng optimizer/RNG/log, không dùng cấu hình dở dang này để chọn model. Biên bản và SHA checkpoint: `runs/ocr_vnlp/research/paper_vietlpr/reduced_budget_handoff.json`.

[Cấu hình thực thi](../configs/ocr/vnlp_execution_budget.json) giữ study `53d06accc364f06f`. Bộ điều phối `scripts/vnlp_budgeted_search.py` giới hạn số lượt trước khi train. Hồ sơ từng model ghi lại chính sách trong `execution_budget_amendment.json`, các lượt đã chạy trong `execution_budget_complete.json` và quyết định trong `selection.json`. Lịch này không áp dụng hồi tố cho các lượt nghiên cứu bổ sung của [VietLPR](vietlpr_paper_research.md). Mỗi lần thay đổi ngân sách có hồ sơ phiên bản riêng.

## Khôi phục export PP-OCRv6

Smoke PP-OCRv6_small dừng ở kiểm tra số học DET: một ảnh validation dài có sai khác tối đa 0.0015623 giữa ONNX và Paddle CPU. Thử tắt/bật tối ưu đồ thị và 1/4 luồng không giải quyết được. Chuyển đúng năm `ReduceMean` trên tensor FP32 rank 4, axes H/W và `keepdims=1` thành `GlobalAveragePool` cho kết quả tương đương về toán học, và khớp Paddle hơn trên cấu hình này. Theo [đặc tả GlobalAveragePool](https://onnx.ai/onnx/operators/onnx__GlobalAveragePool.html) và [ReduceMean](https://onnx.ai/onnx/operators/onnx__ReduceMean.html), hai phép tính tương đương trong trường hợp được giới hạn này.

Bản export đã qua lại đủ ba ảnh DET và ba ảnh REC với nguyên `rtol=0.001, atol=0.0001`; sai khác DET tối đa 0.000233174, REC tối đa 0.000004292, mọi phần tử đều qua tiêu chí kết hợp atol/rtol. Không thay trọng số, kiến trúc, dtype, dữ liệu, số epoch hay ngưỡng chấp nhận. Kiểm thử riêng xác nhận nhiều batch/kích thước động, bảo toàn initializer, tính idempotent và không sửa nhầm phép giảm chiều channel/rank khác.

`scripts/vnlp_runtime_module.py` truyền adapter `scripts/paddle_export_compat.py` đến các tiến trình export con. Chỉ graph DET PP-OCRv6_small/tiny được áp dụng phép hạ toán tử phù hợp điều kiện; gate native↔ONNX gốc vẫn chạy sau đó. `onnx/export_compat.json` nằm trong checksum artifact, ghi SHA trước/sau, danh sách node và SHA adapter. Thời gian benchmark sẽ đo chính graph được lưu này. Các source train/export gốc và study ID không thay đổi; manifest thực thi được sửa có lưu phiên bản tại `execution_budget/<budget_sha>/revisions/`. Checkpoint smoke đã train được tái sử dụng, không train lại các model hoàn tất và không tăng số lượt.

Kiểm tra pretrained epoch0 sau đó cho thấy backend Paddle CPU không-oneDNN còn 13 phần tử vượt sai số trên ảnh dài. Bản tham chiếu Paddle **oneDNN FP32, bốn luồng** khớp ONNX đã hạ toán tử tốt hơn: ba ảnh DET có max_abs ≤0.000011206, không phần tử nào trượt cùng gate cũ; cả ba ảnh REC cũng qua, max_abs ≤0.000024558. Adapter bật oneDNN riêng cho tham chiếu DET PP-OCRv6, không bật BF16/INT8 và không đổi backend benchmark ONNX. Metadata ghi rõ backend tham chiếu thực tế. Probe con chạy qua Python subprocess xác nhận exit code 0; lịch thực thi được lưu thêm revision trước khi tiếp tục.
