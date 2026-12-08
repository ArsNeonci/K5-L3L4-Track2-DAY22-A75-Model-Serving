# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: 3 người (A · bench, B · prompt + review, C · KV + report) · Engine + phiên bản: llama.cpp (llama-server, llama-bench, llama-perplexity); build ghi theo từng máy bên dưới
Model: Qwen3-8B (Q4_K_M và Q8_0; base KLD tự tính từ Qwen3-8B BF16 (8 chunk × 512 token, `llama-perplexity` b13043, máy A)) · Ngày đo: 08/12/2026

| Phần                               | Người                              | Máy                                                                                           | Build llama.cpp |
|------------------------------------|------------------------------------|-----------------------------------------------------------------------------------------------|-----------------|
| Mục 1 · KV                         | Lê Đức Trúc Lâm (MSSV 2A202603787) | Apple M4 Pro, 24 GB, macOS 27 Golden Gate (Darwin arm64)                                      | b12977          |
| Mục 2 · Thứ tự prompt              | Cấn Xuân Nghĩa (MSSV 2A202603805)  | Windows (build 26300), Intel Core i5-12450HX, 16 GB RAM, RTX 3050 Laptop 6 GB, backend Vulkan | b12977          |
| Mục 3 · Quant + gate, Mục 4 · Knee | Chu Quang Linh (MSSV 2A202603809)  | AMD Ryzen 7 5800H, 15,4 GB RAM, RTX 3050 Laptop 4 GB, Windows 11, backend Vulkan              | b13043          |

Ba máy khác nhau: số của mỗi mục chỉ so sánh được trong cùng mục (cùng máy), không so chéo giữa các mục.

## Đăng ký trước khi đo (viết trước mọi lần đo, git commit là bằng chứng)

- **SLO:** TTFT p95 ≤ 2 s · ITL ≤ 100 ms (mặc định của `steps/4_sweep.py`).
- **Ngưỡng gate** (`submission/gate.json`): mean KLD ≤ 0,05 · trùng token đầu ≥ 90 % · tụt điểm tiếng Việt ≤ 5 điểm % so với bản lớn nhất.
- **Dự đoán Mục 2:** B (giờ ở đầu prompt) chậm hơn A khoảng 20–30 lần vì phải tính lại gần cả 3.000 token (`cache_n` ≈ 14 so với ≈ 2.990 ở A); `--cache-reuse 256` **không** cứu được B, vì một token giờ đã đổi chặn mọi khớp phía sau.
- **Dự đoán Mục 3:** Q4_K_M nhanh hơn Q8_0 ở decode (tg) khoảng 1,4–1,7 lần, prefill (pp) gần như không đổi. Q8_0 qua gate. Q4_K_M có thể sát ngưỡng top-1 90 %; chưa biết có qua không.
- **Dự đoán Mục 4:** máy A chỉ có 4 GB VRAM nên 8B chạy lai CPU + GPU, sức tính đã gần hết ở `-np 2`; `-np 2` cho knee cao nhất, `-np 4` không hơn `-np 2` mà ITL cao hơn.

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

## 1 · KV calculator

bytes/token = 2 (K và V) × layers × kv_heads × head_dim × 2 byte (f16). Đọc từ `data/configs/*.json`, tính cho 5 config (`results/kv.json`):

| Config | layers | kv_heads | head_dim | B/token (f16) | MiB ở `-c 4096` |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640 |

Đối chiếu với llama-server (`-v`, dòng `llama_kv_cache: size = …`, Qwen3-8B-Q4_K_M, `-c 4096`, `-np 1`, máy C):

| Kiểu KV cache | Tính (MiB) | Server báo (MiB) | Lệch |
|---|---|---|---|
| f16 | 576,00 | 576,0 | 0,00 % |
| q8_0 | 306,00 | 306,0 | 0,00 % |
| q4_0 | 162,00 | 162,0 | 0,00 % |

Lệch 0 %: Qwen3 là attention chuẩn (GQA), không có sliding window, layer tuyến tính hay MLA, nên công thức đúng nguyên. q8_0 bằng 17/32 và q4_0 bằng 9/32 của f16 do mỗi block lượng tử hoá mang thêm scale. Kiểu KV q8_0/q4_0 chạy với `-fa on`. Với 8B, một slot 4.096 token tốn 576 MiB ở f16, nên 4 slot (`-c 16384`) tốn 2,25 GiB KV: đây là chi phí bộ nhớ của việc thêm slot ở Mục 4.

## 2 · Thứ tự prompt

**Thiết kế đo.** Máy B chạy Windows, Intel Core i5-12450HX, 16 GB RAM, RTX 3050 Laptop 6 GB, llama.cpp b12977 (Vulkan, tự chọn số layer đưa lên GPU) và Qwen3-8B Q4_K_M. Mỗi biến thể dùng một slot, context 8.192 token, một lượt làm nóng và 20 lượt đo với tối đa 8 token đầu ra mỗi lượt. Ba biến thể dùng cùng chuỗi giờ và câu hỏi. TTFT đo từ lúc client gửi request đến token đầu tiên nhận được, còn `prompt_n` và `cache_n` lấy từ phản hồi của server.

| Biến thể | TTFT trung vị (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|
| A · giờ ở cuối, reuse 0 | 293 | 42,5 | 2.990 |
| B · giờ ở đầu, reuse 0 | 5.003 | 3.018,5 | 14 |
| B · giờ ở đầu, reuse 256 | 5.188 | 3.018,5 | 14 |

B chậm hơn A **17,1 lần** với `reuse 0` và **17,7 lần** với `reuse 256`, thấp hơn mức 20–30 lần dự đoán. Số token cache khớp dự đoán. A dùng lại khoảng 99% prompt, còn B dùng lại 14 token rồi phải tính lại gần hết phần còn lại. Khi giờ đổi ở đầu, `--cache-reuse 256` vẫn chỉ lấy 14 token từ cache và TTFT trung vị không giảm.

**Thử cắt lịch sử (`--trim-demo`).** Sau khi bỏ ghi chú đầu prompt, `reuse 0` dùng lại 3 token, tính 3.000 token và mất 4.717 ms đến token đầu. Với `reuse 256`, server dùng lại 3.002 token, tính 1 token và mất 710 ms. Trong tình huống này, đoạn dài còn lại đã tồn tại trong cache và có thể được dịch về vị trí mới. Vì vậy, đặt phần hệ thống và tool schema ổn định trước phần giờ và câu hỏi là cách trực tiếp để giảm TTFT cho prompt này.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm % so với bản lớn nhất. Lý do: chỉ chọn bản quant có phân phối token gần bản BF16 và mất tối đa một câu đúng trên bộ 30 tác vụ tiếng Việt.

Máy A chạy llama.cpp b13043 với Vulkan và 12 layer trên GPU (`-ngl 12`). `llama-bench` chạy 5 lần cho mỗi bản. `pp512` đo tốc độ xử lý prompt 512 token, còn `tg128` đo tốc độ sinh 128 token. Mean KLD và tỷ lệ trùng token đầu được đối chiếu với logits BF16 tính trên máy A, dùng 8 đoạn × 512 token. Điểm tiếng Việt lấy từ 30 tác vụ LogiX.

| Bản quant | Kích thước (GiB) | pp512 (token/s, trung bình ± SD) | tg128 (token/s, trung bình ± SD) | Mean KLD so với BF16 | Trùng token đầu (%) | Điểm tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-8B-Q4_K_M | 4,68 | 315,7 ± 8,3 | 5,5 ± 0,4 | 0,0608 | 83,92 | 17/30 (56,67%) | Trượt |
| Qwen3-8B-Q8_0 | 8,11 | 252,2 ± 37,3 | 3,0 ± 0,3 | 0,0078 | 92,01 | 19/30 (63,33%) | Qua |

Q4_K_M dùng ít hơn 42,3% dung lượng đĩa. Trên máy A, decode nhanh gấp khoảng **1,84 lần**, cao hơn dự đoán 1,4–1,7 lần. Prefill trung bình cũng nhanh hơn khoảng **25%**, khác với dự đoán gần như không đổi. Độ lệch chuẩn prefill của Q8_0 là 37,3 token/s qua 5 lần lặp.

**Chọn Q8_0 cho lần đo sweep.** Q4_K_M vượt ngưỡng mean KLD, dưới ngưỡng trùng token đầu và trả lời đúng ít hơn Q8_0 hai câu, tương ứng giảm 6,67 điểm phần trăm. Q8_0 đạt cả ba ngưỡng và là bản tham chiếu của bài tiếng Việt. Bài kiểm tra ngữ cảnh dài chưa được thực hiện.

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

- Task 2 đo một slot đã làm nóng, với prompt khoảng 3.000 token có phần hệ thống và 18 tool schema cố định. TTFT có thể thay đổi khi chạy nhiều slot, khi cache còn lạnh hoặc khi các request chia sẻ ít token đầu hơn.
- Task 2 giới hạn đầu ra ở 8 token và dùng TTFT để so độ trễ. Bài đo không cho biết cách sắp xếp prompt ảnh hưởng thế nào đến chất lượng câu trả lời hoặc thời gian hoàn tất một câu trả lời dài.
- Các phép đo chạy trên phần cứng và build khác nhau. So sánh biến thể trên cùng máy trong từng thí nghiệm. Điểm tiếng Việt dùng 30 tác vụ LogiX tổng hợp và phụ thuộc vào độ bao phủ của bộ câu hỏi này.
