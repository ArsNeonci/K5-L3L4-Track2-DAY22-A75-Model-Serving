# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: 3 người (A · bench, B · prompt + review, C · KV + report) · Engine + phiên bản: llama.cpp (llama-server, llama-bench, llama-perplexity); build ghi theo từng máy bên dưới
Model: Qwen3-8B (Q4_K_M và Q8_0; base KLD BF16 do GV phát) · Ngày đo: 08/12/2026

| Phần | Người | Máy | Build llama.cpp |
|---|---|---|---|
| Mục 1 · KV | Lê Đức Trúc Lâm | Apple M4 Pro, 24 GB, macOS (Darwin arm64) | b12977 |
| Mục 2 · Thứ tự prompt | Cấn Xuân Nghĩa (MSSV 2A202603805) | Windows, Intel Core (Family 6 Model 151), [điền RAM/GPU] | b12977 |
| Mục 3 · Quant + gate, Mục 4 · Knee | Chu Quang Linh | AMD Ryzen 7 5800H, 15,4 GB RAM, RTX 3050 Laptop 4 GB, Windows 11, backend Vulkan | b13043 |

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

[điền: TTFT trung vị của A, B (reuse 0), B (reuse 256) và cache_n. Trước khi đo bạn dự đoán gì? Kết quả có khác dự đoán không, vì sao?]

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm % so với bản lớn nhất. Lý do: chỉ chọn bản quant có phân phối token gần bản BF16 và mất tối đa một câu đúng trên bộ 30 tác vụ tiếng Việt.

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
