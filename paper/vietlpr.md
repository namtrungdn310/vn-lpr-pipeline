| VietLPR_v1 | ACC (%) | CER (%) | Speed ± SD (ms/ảnh) | FPS |
|---|---:|---:|---:|---:|
| FP32 | 99.2577 | 0.1131 | 1.521 ± 0.234 | 657.29 |
| int8_matmul | 99.2577 | 0.1131 | 1.307 ± 0.053 | 765.06 |
| int8_conv_matmul | 99.3107 | 0.1065 | 2.186 ± 0.069 | 457.55 |
| int4_weight_only | 99.1516 | 0.1264 | 1.315 ± 0.076 | 760.52 |

Cùng 1.886 ảnh test VNLP, CPU i5-14600K, 4 lõi P, batch 1, năm vòng. FP32 lấy từ bảng bảy OCR. Ba biến thể vượt ngưỡng chất lượng trên validation. INT4 chỉ nén trọng số MatMul đủ điều kiện trong REC. Các bản INT8 vẫn có toán tử FP32.
