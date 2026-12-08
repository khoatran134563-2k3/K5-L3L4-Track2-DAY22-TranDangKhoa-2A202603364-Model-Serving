# LAB 22 · Model Serving cho Trợ lý Vận hành

- Học viên thực hiện cá nhân: Trần Đăng Khoa · 2A202603364 · K5-L3L4-Track2
- Ngày đo: 08/12/2026 (GMT+7)
- Máy: Intel Core i7-1165G7, 4 nhân / 8 luồng, 16 GB RAM vật lý, Ubuntu WSL2 với 7,6 GiB RAM và 2 GiB swap. Inference CPU.
- Engine: llama.cpp b12977 (1579b0254), Python 3.12.16 trong môi trường riêng của lab.
- Model: Qwen3-0.6B, tự lượng tử hóa từ cùng GGUF BF16 để giữ đường cơ sở tương thích và giảm thời gian chạy trên CPU.

## Khuyến nghị

Chưa khuyến nghị triển khai production. Sweep dùng llama.cpp b12977 và `Qwen3-0.6B-Q8_0.gguf` (qua gate). Các điểm đo chưa tìm được knee thỏa đồng thời TTFT, ITL và điều kiện hợp lệ. Goodput quan sát tốt nhất là 0.062 req/s với `-np 1` tại rate 0.142 req/s, nơi TTFT p95 vẫn là 7.94 s.

## 1 · KV calculator

Công thức dùng `bytes/token = 2 × số lớp × số KV head × chiều mỗi head × bytes/phần tử`. So sánh với phần KV thực cấp phát tại context 4096.

| Config | Lớp | KV heads | Head dim | B/token f16 | MiB @4096 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448.00 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448.00 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576.00 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576.00 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640.00 |

| Kiểu KV | Tính (MiB) | Server (MiB) | Chênh lệch (%) |
| --- | --- | --- | --- |
| f16 | 448.00 | 448.00 | 0.00 |
| q8_0 | 238.00 | 238.00 | 0.00 |

Đối chiếu bằng Qwen3-0.6B-Q4_K_M, `-c 4096 -np 1 -v`, cùng kiểu cho K và V. q8_0 dùng 34 byte mỗi block 32 phần tử, tương đương 1,0625 byte/phần tử, và chạy với `-fa on`. Đọc dòng cấp phát cuối cùng cho 4.096 cell. Cả hai loại khớp ở độ chính xác log.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** A đưa phần cố định lên đầu nên cache được nhiều token hơn và giảm TTFT. B đưa giờ thay đổi lên đầu nên mất phần lớn prefix chung. Reuse 256 có thể không cứu được B nếu token giờ mới chặn phần khớp phía sau.

| Biến thể | Lượt | TTFT trung vị (ms) | cache_n trung vị | prompt_n trung vị | Cache trung vị (%) |
| --- | --- | --- | --- | --- | --- |
| A·reuse 0 | 20 | 2517 | 2990.0 | 42.5 | 98.60 |
| B·reuse 0 | 20 | 25363 | 14.0 | 3018.5 | 0.46 |
| B·reuse 256 | 20 | 24990 | 14.0 | 3018.5 | 0.46 |

Cùng Q4_K_M, một slot, context 8192, nhiệt độ 0, tối đa 8 token sinh và một lượt warm-up mỗi biến thể. Một số câu phát EOS sớm, chỉ có 3 token nhìn thấy (5 lượt ở A và 2 lượt ở mỗi biến thể B). TTFT đo tại token đầu trên mọi lượt. Tỉ lệ cache mỗi lượt là cache_n chia cho tổng cache_n và prompt_n. TTFT trung vị của A giảm 90,08% so với B reuse 0. Tỷ số TTFT trung vị B/A là 10,08. B reuse 256 cache trung vị 14.0 token so với 14.0 ở B reuse 0. Ở B, thời gian đổi ngay gần đầu prompt. Reuse bằng dịch KV có thể bỏ qua token dư trong cache nhưng token mới chưa khớp của prompt cản việc nối tiếp với khối cố định. Với A, đổi câu hỏi và giờ ở đuôi chỉ buộc prefill lại phần đuôi.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

**Ngưỡng trước khi đo:** mean KLD ≤ 0,05, same-top ≥ 90%, giảm điểm tiếng Việt ≤ 5 điểm phần trăm so với Q8_0. Ngưỡng kiểm soát độ lệch phân phối, độ ổn định lựa chọn token và số câu đúng trên 30 tác vụ.

| GGUF | GiB | pp512 tok/s | tg128 tok/s | Mean KLD | Same-top (%) | PPL ratio | Vi đúng/30 | Vi (%) | Giảm (điểm %) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B-Q4_K_M.gguf | 0.369 | 237.3 ± 19.6 | 51.7 ± 4.6 | 0.059438 | 85.098 | 1.06770 | 16/30 | 53.33 | 20.00 | Trượt |
| Qwen3-0.6B-Q8_0.gguf | 0.596 | 187.9 ± 16.0 | 41.4 ± 3.8 | 0.001392 | 97.598 | 1.00066 | 22/30 | 73.33 | 0.00 | Qua |

`llama-bench -p 512 -n 128 -r 5 -o json`, 4 luồng, mean ± độ lệch chuẩn mẫu. Q4_K_M so với Q8_0 chênh +26.3% ở prefill và +24.9% ở decode. KLD so với logits Qwen3-0.6B BF16 được tạo từ `data/logix/kld_text.txt`, `-c 512 --chunks 8` cho cả hai bản. Điểm tiếng Việt dùng đáp án của starter trên 30 tác vụ, một slot context 4096, greedy, tối đa 32 token. Q8_0 là mốc tính mức giảm điểm. Q4_K_M vượt ngưỡng KLD, thấp hơn mức trùng token tối thiểu và giảm 20 điểm phần trăm trên bài tiếng Việt. Q8_0 đạt cả hai cửa bắt buộc. Chưa đo cửa context dài.

Gate được lưu lúc 2026-12-08 18:27:40 và Task 3 bắt đầu lúc 18:50:54 (GMT+7).

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO trước khi đo:** TTFT p95 ≤ 2 s, ITL p50 ≤ 100 ms. **Dự đoán:** hai slot có thể cân bằng throughput và độ trễ tốt nhất trên CPU 4 nhân / 8 luồng.

Dùng `Qwen3-0.6B-Q8_0.gguf`. Open-loop Poisson với seed 22, 20 request/mức tải, `ignore_eos`, 32 token sinh, cùng chuỗi câu hỏi và prefix chung giữa các mức. Mỗi slot warm-up hai lần trước khi đo. Context tổng bằng 4096 × số slot. Rate tự chọn từ thời gian phục vụ một request khi một slot rảnh, rồi dùng cùng dải cho cả ba cấu hình.

| Slot | Context tổng | Mức tải | E2E rảnh (s) | Knee (req/s) | Goodput tại knee (req/s) |
| --- | --- | --- | --- | --- | --- |
| 1 | 4096 | 5 | 4.59 | — | — |
| 2 | 8192 | 5 | 4.54 | — | — |
| 4 | 16384 | 4 | 5.00 | — | — |

| Slot | Rate yêu cầu | Xong/s | Tok/s | TTFT p50 (s) | TTFT p95 (s) | ITL p50 (ms) | Goodput/s | Lỗi (%) | Queue |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.076 | 0.075 | 2.4 | 1.74 | 5.92 | 63.4 | 0.052 | 0 | Ổn |
| 1 | 0.109 | 0.107 | 3.4 | 2.06 | 6.63 | 62.9 | 0.048 | 0 | Ổn |
| 1 | 0.142 | 0.138 | 4.4 | 2.22 | 7.94 | 64.2 | 0.062 | 0 | Ổn |
| 1 | 0.174 | 0.166 | 5.3 | 3.96 | 8.11 | 68.0 | 0.050 | 0 | Ổn |
| 1 | 0.218 | 0.188 | 6.0 | 8.37 | 12.42 | 73.8 | 0.019 | 0 | Ổn |
| 2 | 0.076 | 0.075 | 2.3 | 1.85 | 7.43 | 105.6 | 0.015 | 0 | Ổn |
| 2 | 0.109 | 0.107 | 3.4 | 1.97 | 7.33 | 119.6 | 0.027 | 0 | Ổn |
| 2 | 0.142 | 0.139 | 4.4 | 1.93 | 6.54 | 132.8 | 0.028 | 0 | Ổn |
| 2 | 0.174 | 0.170 | 5.3 | 1.25 | 4.67 | 122.0 | 0.042 | 0 | Ổn |
| 2 | 0.218 | 0.200 | 6.2 | 3.90 | 11.85 | 151.5 | 0.000 | 0 | Ổn |
| 4 | 0.076 | 0.075 | 2.3 | 2.44 | 5.37 | 142.3 | 0.007 | 0 | Ổn |
| 4 | 0.082 | 0.081 | 2.5 | 2.24 | 4.60 | 124.3 | 0.008 | 0 | Ổn |
| 4 | 0.090 | 0.088 | 2.8 | 2.29 | 7.43 | 129.0 | 0.018 | 0 | Ổn |
| 4 | 0.109 | 0.107 | 3.3 | 4.72 | 11.23 | 183.9 | 0.011 | 0 | Ổn |

Dấu — ở cột knee nghĩa là chưa tìm thấy rate hợp lệ. Knee lấy từ mức đã đo cao nhất thỏa cả hai SLO, không lỗi và queue ổn theo quy tắc của bộ đo. Goodput đếm request đạt TTFT và ITL trên tổng thời gian chạy, gồm thời gian chờ request đến và thời gian xả hàng đợi. Các mức tải dừng tăng khi p95 vượt 10 s hoặc hai mức liền có queue tăng. ITL theo mức tải là p50 của ITL trung bình mỗi request.

Ở rate thấp nhất, theo thứ tự số slot trong bảng, TTFT p95 lần lượt là 5.92, 7.43, 5.37 s, ITL p50 lần lượt là 63.4, 105.6, 142.3 ms. Kết quả chưa xác nhận dự đoán hai slot cho knee tốt nhất. Ở mức chung cao nhất 0.109 req/s, throughput theo thứ tự slot là 0.107, 0.107, 0.107 req/s, TTFT p95 là 6.63, 7.33, 11.23 s, và ITL p50 là 62.9, 119.6, 183.9 ms. Nhiều slot cho phép xử lý request đồng thời nhưng chia sẻ cùng CPU. Chi phí mỗi bước decode khi nhiều request đang chạy có thể tăng.

Lượt sweep chính của bốn slot dừng sau rate 0.109 req/s vì p95 TTFT vượt 10 s. Đo bổ sung các rate thấp hơn (0.082, 0.090 req/s) sau khi khởi động server và warm-up đủ bốn slot. Các điểm đã đo được giữ nguyên. Hai lượt dùng cùng model, context, seed, SLO và 20 request mỗi mức.

![Knee](../results/sweep.svg)

## Giới hạn

Phép đo phục vụ trên một máy WSL2 và một bộ tác vụ LogiX tổng hợp. Các kết luận chỉ áp dụng cho cấu hình đã đo.

Qwen3-0.6B được chọn để tạo logits BF16 cùng họ model trong giới hạn WSL và giảm thời gian prefill. Tỉ lệ trùng token và KLD đo trên một văn bản ngắn. Điểm LogiX với 30 câu chỉ phản ánh các mẫu tác vụ có đáp án kiểm tra được. Kết quả tải phụ thuộc trạng thái cache, độ dài prompt, lịch đến Poisson đã chuẩn hóa theo rate và tài nguyên CPU khả dụng. Một lần sweep mỗi điểm và p95 trên 20 mẫu có thể dao động. Cần đo thêm context dài và tải thực tế trước khi triển khai.

Các server chạy CPU mặc định 4 luồng decode và 4 luồng batch, bind `127.0.0.1`. Lệnh server thực tế có trong từng JSON kết quả. GGUF BF16 có SHA-256 `f9c9f1d3c1e21755b82d4e165f88dbbbd4355646d632fb5d6cef7c66ed4ee04e`. Hai bản quant được tạo bằng `llama-quantize` b12977 từ cùng tệp này. Xem [trích đoạn log và mốc đo](../results/evidence.txt) để đối chiếu sau khi clone.
