# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: 3 người (A · bench, B · prompt + review, C · KV + report) · Engine + phiên bản: llama.cpp (llama-server, llama-bench, llama-perplexity); build ghi theo từng máy bên dưới
Model: Qwen3-8B (Q4_K_M và Q8_0; base KLD tự tính từ Qwen3-8B BF16 (8 chunk × 512 token, `llama-perplexity` b13043, máy A)) · Ngày đo: 08–09/12/2026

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
- **Mốc thời gian.** Phần đăng ký này được commit lúc 19:41 ngày 08/12, trước các lần đo T2 (19:56), T3 (23:45) và T4 (Colab, sau 00:00 ngày 09/12). Riêng `results/kv.json` (Mục 1) đo lúc 17:28, trước commit đăng ký; Mục 1 chỉ là công thức và đối chiếu bộ nhớ, không có ngưỡng hay dự đoán nào bị ảnh hưởng.
- **Dự đoán Mục 4:** máy A chỉ có 4 GB VRAM nên 8B chạy lai CPU + GPU, sức tính đã gần hết ở `-np 2`; `-np 2` cho knee cao nhất, `-np 4` không hơn `-np 2` mà ITL cao hơn.

## Khuyến nghị

Dùng **llama.cpp (llama-server) với Qwen3-8B-Q8_0, `-np 4`, và bố cục prompt A** (khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối). Trên Colab L4 (SLO TTFT p95 ≤ 2 s, ITL ≤ 100 ms), knee của `-np 4` là **1,307 req/s** (`-np 1`: 0,436, `-np 2`: 0,872), goodput cao nhất 1,040 req/s, ITL p50 ≤ 69 ms. Q8_0 qua gate (KLD 0,0078; top-1 92,01 %; 19/30 câu tiếng Việt); Q4_K_M decode nhanh hơn 1,84 lần nhưng **trượt** cả cửa 1 lẫn cửa 3 nên không ship.

**Hai nhóm số đo ở hai máy khác nhau.** Gate và tốc độ quant đo trên laptop A (RTX 3050 4 GB, Q8_0 chỉ 3,0 token/s khi offload 12 lớp); knee đo trên Colab L4. Knee 1,307 req/s không áp dụng cho laptop A: trên laptop như A, Q8_0 sẽ vỡ SLO ở tải thấp hơn nhiều và nên đo lại trước khi ship. Phần chất lượng (gate) không phụ thuộc máy; phần knee thì có.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q8_0 (qua gate) | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 1.307 (đo trên Colab L4) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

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

Hai bản GGUF đã được kiểm SHA-256 trên máy B. Q4_K_M chiếm 4,68 GiB, ít hơn Q8_0 khoảng 3,43 GiB (42,3%) dung lượng trên đĩa. So sánh tốc độ cần dùng cùng máy và cấu hình chạy. `pp512` đo tốc độ xử lý prompt 512 token, còn `tg128` đo tốc độ sinh 128 token.

| Bản quant | Kích thước (GiB) | pp512 (token/s, trung bình ± SD) | tg128 (token/s, trung bình ± SD) | Mean KLD so với BF16 | Trùng token đầu (%) | Điểm tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-8B-Q4_K_M | 4,68 | 315,7 ± 8,3 | 5,52 ± 0,40 | 0,0608 | 83,92 | 17/30 | **trượt** (cửa 1 và cửa 3) |
| Qwen3-8B-Q8_0 | 8,11 | 252,2 ± 37,3 | 3,00 ± 0,34 | 0,0078 | 92,01 | 19/30 | **qua** |

Số tốc độ lặp 5 lần mỗi bản. Đo trên máy A (Ryzen 7 5800H, 15,4 GB RAM, RTX 3050 Laptop 4 GB), llama.cpp b13043, backend Vulkan, **chỉ dùng RTX 3050 (`GGML_VK_VISIBLE_DEVICES=1`) với `-ngl 12`** cho cả hai bản (cấu hình mặc định chia model sang iGPU AMD và báo lỗi cấp phát Vulkan). Vì 8B không vừa 4 GB VRAM nên chỉ 12 lớp chạy trên GPU, phần còn lại chạy CPU: tg thấp hơn nhiều so với máy GV (12,8 t/s).

**Cách tính KLD.** Base logits do nhóm tự tính từ `Qwen3-8B-BF16.gguf` (8 chunk × 512 token, `llama-perplexity` b13043) trên `data/logix/kld_text.txt`, rồi so từng bản quant với đúng base đó (cùng `-c 512`, cùng 8 chunk). PPL: BF16 8,172; Q8_0 8,220 (tỉ lệ 1,0059); Q4_K_M 8,357 (tỉ lệ 1,0226). Văn bản KLD trên máy A có xuống dòng CRLF (Windows), bản trên GitHub là LF; cả base lẫn các bản quant đều dùng cùng file này nên so sánh nhất quán, nhưng base này không dùng lẫn được với base tính từ bản LF.

**Gate** (ngưỡng đã đăng ký trước khi đo):
- Cửa 1 (phân phối): Q8_0 qua (KLD 0,0078 ≤ 0,05; top-1 92,01 % ≥ 90 %). Q4_K_M **trượt** cả hai: KLD 0,0608 > 0,05 và top-1 83,92 % < 90 %.
- Cửa 3 (30 task tiếng Việt, so với Q8_0 là bản lớn nhất đã đo): Q4_K_M tụt 2 câu = 6,67 điểm % > 5 nên **trượt**; Q8_0 là mốc so sánh (0 điểm).
- Cửa 2 (context dài) không đo (tuỳ chọn trong lab).

Kết luận gate: **chỉ Q8_0 đủ điều kiện ship**. Q4_K_M nhỏ hơn 42,3 % và decode nhanh hơn 1,84 lần (5,52 so với 3,00 t/s) nhưng trượt gate nên không khuyến nghị.

**Quant tăng tốc pha nào.** Quant tăng tốc decode (tg): Q4_K_M nhanh hơn Q8_0 1,84 lần, do mỗi token sinh phải đọc ít byte trọng số hơn. Prefill (pp) lần này cũng chênh (315,7 so với 252,2 t/s, +25 %), không "gần như không đổi" như dự đoán ở phần Đăng ký trước; Q8_0 còn nhiễu lớn (SD 37,3). Với `-ngl 12`, phần trọng số chạy CPU chiếm nhiều nên băng thông bộ nhớ cũng ảnh hưởng prefill; kết luận "quant không tăng tốc prefill" chỉ đúng khi toàn bộ model nằm trên GPU, và không kiểm được ở máy này.

**So với dự đoán trước khi đo (Đăng ký trước).** Đúng: Q8_0 qua gate. Sai: tg tăng 1,84 lần (dự đoán 1,4–1,7), pp không gần như không đổi (+25 %), và Q4_K_M không "sát ngưỡng" mà trượt rõ ở cả cửa 1 lẫn cửa 3.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**Máy đo Mục 4: Google Colab, không phải laptop.** Laptop A (RTX 3050 4 GB) chỉ offload được 12 lớp và decode Q8_0 chỉ ~3 t/s, nên sweep ở đó quá chậm; nhóm chạy `steps/4_sweep.py` nguyên bản trên Colab: NVIDIA L4 (23 GB VRAM), Xeon 2,2 GHz, 53 GB RAM, Linux, llama.cpp b13043 (commit 6606b17, giống máy A), `-ngl 99`. Model **Qwen3-8B-Q8_0** (bản qua gate ở Mục 3; KLD và điểm tiếng Việt không phụ thuộc máy). Số của mục này **không so được** với tg/pp ở Mục 3 (máy khác).

Open-loop Poisson, 20 request mỗi mức, cùng một chuỗi đến (seed 22) cho mọi mức, prefix chung đã nằm trong cache mọi slot (`cache_n` 2.986), 32 token ra (`ignore_eos`), SLO TTFT p95 ≤ 2 s · ITL ≤ 100 ms (ghi trước khi đo). Rate tự chọn = 0,5 … 3 × 0,872 req/s (0,872 = 1 / 1,15 s, thời gian một request chạy một mình ở `-np 1`).

| -np | Knee dưới SLO (req/s) | p95 TTFT tại knee | Goodput lớn nhất (req/s) | ITL p50 lúc tải nhẹ | ITL p50 quanh knee |
|---|---|---|---|---|---|
| 1 | **0.436** | 1.83 s | 0.469 | 35 ms | 35 ms |
| 2 | **0.872** | 1.58 s | 0.816 | 39 ms | 41 ms |
| 4 | **1.307** | 1.44 s | 1.040 | 40 ms | 53 ms |

Mức rate ngay trên knee đều vỡ SLO: `-np 1` ở 0,654 req/s cho p95 2,49 s; `-np 2` ở 1,089 req/s cho 2,12 s; `-np 4` ở 1,743 req/s cho 3,05 s (hàng chờ dài ra). Các mức có cảnh báo hàng chờ đang dài ra (`-np 2` ở 1,743; `-np 4` ở 1,743 và 2,179 req/s) không tính là knee.

Giá của việc thêm slot (ITL) rất nhỏ trên L4: ITL p50 lúc tải nhẹ 35 → 39 → 40 ms, và ở mọi mức tải đã đo ITL p50 ≤ 69 ms, luôn dưới SLO 100 ms. Đổi lại knee tăng gần tuyến tính theo số slot (0,436 → 0,872 → 1,307 req/s, tức ×2 và ×3). Giá thật của slot ở đây là bộ nhớ KV (`-c` = 4096 × `-np`, 576 MiB mỗi slot ở f16, xem Mục 1), không phải độ trễ decode.

**Dự đoán trước khi đo (Đăng ký trước) sai.** Dự đoán `-np 2` thắng và `-np 4` không hơn dựa trên laptop 4 GB VRAM đã gần hết sức tính. Trên L4 GPU còn dư sức tính nên `-np 4` thắng với knee 1,307 req/s. Dự đoán đó chưa được kiểm trên laptop A vì T4 không chạy ở đó.

Knee chỉ đọc được trên lưới rate tự chọn (bước 0,22–0,44 req/s), nên knee thật có thể cao hơn giá trị báo cáo tối đa một bước lưới.



![Knee](../results/sweep.svg)

## Giới hạn

- Task 2 đo một slot đã làm nóng, với prompt khoảng 3.000 token có phần hệ thống và 18 tool schema cố định. TTFT có thể thay đổi khi chạy nhiều slot, khi cache còn lạnh hoặc khi các request chia sẻ ít token đầu hơn.
- Task 2 giới hạn đầu ra ở 8 token và dùng TTFT để so độ trễ. Bài đo không cho biết cách sắp xếp prompt ảnh hưởng thế nào đến chất lượng câu trả lời hoặc thời gian hoàn tất một câu trả lời dài.
- Các phép đo chạy trên phần cứng và build khác nhau. So sánh biến thể trên cùng máy trong từng thí nghiệm. Điểm tiếng Việt dùng 30 tác vụ LogiX tổng hợp và phụ thuộc vào độ bao phủ của bộ câu hỏi này.
- Mục 3 và Mục 4 đo trên hai máy khác nhau (laptop A và Colab L4). Gate và tốc độ quant không so được với knee; khuyến nghị `-np 4` chưa được kiểm trên laptop.
- Mục 3 chạy với `-ngl 12` trên RTX 3050 4 GB, nên tg/pp bị CPU kéo xuống; pp của Q8_0 nhiễu lớn (SD 37,3 token/s trên 5 lần lặp), vì vậy chênh pp giữa hai bản chỉ nên đọc là gần đúng. Cửa 2 (context dài) không đo.
- Điểm tiếng Việt chỉ có 30 câu và so với Q8_0 chứ không phải BF16; một câu lệch bằng 3,33 điểm %, nên ngưỡng "tụt ≤ 5 điểm" thực chất cho phép lệch một câu. KLD dùng 8 chunk × 512 token trên văn bản LogiX tự sinh, base tự tính (xuống dòng CRLF trên Windows).
- Mục 4: mỗi mức 20 request, p95 của 20 giá trị là giá trị thứ 19; lưới rate thưa (bước 0,22–0,44 req/s) nên knee thật có thể cao hơn giá trị báo cáo tối đa một bước lưới; một lần chạy, một seed, `-np 8` và `--prefix unique` không đo.
- Mục 2 đo trên Q4_K_M còn khuyến nghị là Q8_0. Cơ chế (tính lại prompt khi một token đầu đổi) không phụ thuộc lượng tử hoá nên kết luận về bố cục A so với B nhiều khả năng đúng với Q8_0, nhưng chưa đo.
- Văn bản KLD trên máy A có xuống dòng CRLF còn bản GitHub là LF: base và các bản quant ở Mục 3 dùng cùng file CRLF nên nhất quán nội bộ, nhưng không dùng lẫn với base tính từ bản LF.
- Ba máy chạy hai build llama.cpp khác nhau (b12977 cho B, C; b13043 cho A và Colab); chỉ so số trong cùng một mục.
