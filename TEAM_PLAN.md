# LAB 22 · Team plan & status board

> File này dùng để **phối hợp 3 người** trong buổi lab. Mỗi khi xong một bước: tick ô của mình, ghi số chính, commit + push theo quy ước ở mục 4.
> Không phải deliverable chấm điểm: deliverable vẫn là `results/*.json`, `submission/gate.json`, `submission/REPORT.md` (xem [README.md](README.md), [RUBRIC.md](RUBRIC.md)).

## 0 · Thành viên & vai

| Vai                       | Người                              | Máy (chip · RAM · GPU · OS)                                                                   | Engine + phiên bản                | Model dùng             |
|---------------------------|------------------------------------|-----------------------------------------------------------------------------------------------|-----------------------------------|------------------------|
| **A · Bench**             | Chu Quang Linh (MSSV 2A202603809)  | Ryzen 7 5800H · 15,4 GB · RTX 3050 Laptop 4 GB (backend Vulkan) · Windows 11                  | llama.cpp b13043 (winget, Vulkan) | Qwen3-8B Q4_K_M + Q8_0 |
| **B · Prompt + Review**   | Cấn Xuân Nghĩa (MSSV 2A202603805)  | Windows (build 26300), Intel Core i5-12450HX, 16 GB RAM, RTX 3050 Laptop 6 GB, backend Vulkan | llama.cpp b12977                  | Qwen3-8B Q4_K_M + Q8_0 |
| **C · KV + Report owner** | Lê Đức Trúc Lâm (MSSV 2A202603787) | Apple M4 Pro, 24 GB, macOS 27 Golden Gate (Darwin arm64)                                      | llama.cpp b12977                  | Qwen3-8B Q4_K_M + Q8_0 |

**Quyết định model (chốt tối hôm trước):** **Qwen3-8B** — 1 lượt prompt 3k token không cache trên máy A (8B Q4_K_M) = 10,1 s (< 60 s nên không cần hạ xuống 1.7B)

## 1 · Quyền sở hữu file (chống conflict)

Chỉ `git add` file mình sở hữu. Muốn sửa file của người khác → nhắn chủ file.

| File | Chủ | Ghi chú |
|---|---|---|
| `submission/gate.json` | C | **Đóng băng** sau commit đầu tiên. Không ai sửa / checkout lại (mtime bị so với giờ đo). |
| `results/kv.json` | C | |
| `results/prompt_order.json`, `.svg` | B | |
| `results/quant.json`, `.svg` | A | |
| `results/sweep.json`, `.svg` | A | |
| `REPORT.md` · header, Khuyến nghị, Mục 1 | C | |
| `REPORT.md` · Mục 2, Mục 3, Giới hạn | B | Mục 3 viết từ `results/quant.json` của A |
| `REPORT.md` · Mục 4 | A | |
| `TEAM_PLAN.md` · mục 3 (status) | mỗi người dòng/khối của mình | Không sửa khối của người khác |

## 2 · Spec từng việc

Mỗi việc: **Input → Lệnh → Output → Done khi**. Đường dẫn model luôn viết tương đối (`models/...`).

### P0 · Chuẩn bị (tối hôm trước · cả 3)
- Lệnh: cài llama.cpp (Windows: `LLAMA_BIN_DIR=<thư mục có llama-server>`), `python -m pytest -q tests`, `python steps/1_kv.py`, chạy thử toàn bộ 4 step với `--tier smoke`.
- Done khi: test xanh trên cả 3 máy; A và B đều có model đề (B làm máy dự phòng bench); A có file base `.kld`.

### P1 · Đăng ký trước (tối hôm trước · C)
- Output:
  - `submission/gate.json`: `max_mean_kld`, `min_same_top_pct`, `max_vi_drop_pts`, `why`.
  - `REPORT.md`: SLO (TTFT p95 ≤ … s, ITL ≤ … ms), dự đoán task 2 (B chậm hơn A bao nhiêu lần? reuse 256 có cứu không?), dự đoán task 4 (`-np` nào thắng?).
- Done khi: đã push; commit `prereg:` có timestamp **trước** mọi lần đo. A đã `git pull`.

### T1 · KV calculator (C)
- Lệnh: `python steps/1_kv.py --model models/<model>.gguf --config data/configs/<config>.json --cache-types f16 q8_0 q4_0`
- Output: `results/kv.json`
- Done khi: ≥ 3 config có `bytes_per_token_f16`; mọi `server_checks[].diff_pct` ≤ 2 %; Mục 1 trong REPORT có công thức + số tính vs số server + giải thích lệch.

### T2 · Thứ tự prompt (B)
- Lệnh: `python steps/2_prompt_order.py --model models/<model>.gguf` rồi `... --trim-demo`
- Output: `results/prompt_order.json`, `.svg`
- Done khi: A, B·reuse0, B·reuse256 mỗi biến thể **≥ 20 lượt** (dưới 20 → verify FAIL); Mục 2 có TTFT trung vị (ms) + `cache_n`/`prompt_n` + so với dự đoán.

### T3 · Quant ladder + gate (A)
- Điều kiện trước: `gate.json` đã pull và không bị sửa sau đó.
- Lệnh: `python steps/3_quant.py --models models/<Q4_K_M>.gguf models/<Q8_0>.gguf --kld-base models/<base>.kld --repeats 5`
- Output: `results/quant.json`, `.svg`
- Done khi: ≥ 2 bản, mỗi bản ≥ 3 lần lặp, có KLD + điểm tiếng Việt + gate pass/fail. A ghi **bản qua gate** vào status → B bắt đầu viết Mục 3.

### T4 · Open-loop sweep (A)
- Điều kiện trước: T3 xong, đã chọn bản quant **qua gate**.
- Lệnh: `python steps/4_sweep.py --model models/<bản qua gate>.gguf --np 1 2 4` (còn giờ: thêm `8`)
- Output: `results/sweep.json`, `.svg`
- Done khi: ≥ 2 mức `-np`, mỗi đường ≥ 4 mức rate, có `knee_rate`; Mục 4 có knee từng `-np`, goodput, ITL p50 khi thêm slot.

### R1 · Review chéo số (B)
- Done khi: mọi con số trong REPORT đã đối chiếu với `results/*.json` (knee 0–3 chữ số thập phân, tg t/s 0–1, TTFT ms số nguyên); tên bản quant khuyến nghị đúng tên file bỏ `.gguf`.

### R2 · Chốt nộp (C)
- Lệnh: `python verify.py`
- Done khi: **0 FAIL**, không còn ô `[điền …]`, Khuyến nghị có engine + quant + `-np` + knee + kết quả gate; push trước **12:45**.

## 3 · Status board

Trạng thái: `TODO` · `DOING` · `BLOCKED (lý do)` · `DONE`. Cập nhật **chỉ khối của mình**, ghi giờ (HH:MM) và số chính.

### A · Bench
| Việc | Trạng thái | Giờ | Số chính / ghi chú |
|---|---|---|---|
| P0 chuẩn bị | DONE | 17:45 | 41 test qua · smoke 0.6B chạy đủ · Qwen3-8B Q4_K_M + Q8_0 đã kiểm SHA-256 · 1 lượt 3k token không cache (8B Q4_K_M) = 10,1 s · còn thiếu base `.kld` từ GV |
| T3 quant + gate | DONE | 23:50 | bản qua gate: **Q8_0** (KLD 0,0078 · top-1 92,0 % · VN 19/30 · tg 3,0 ± 0,3 · pp 252) · Q4_K_M trượt (KLD 0,0608 · top-1 83,9 % · VN 17/30 · tg 5,5 ± 0,4 · pp 316) · base BF16 tự tính trên máy A · chạy `GGML_VK_VISIBLE_DEVICES=1`, `-ngl 12` · `results/quant.json` đã push |
| T4 sweep | DONE | 01:15 | đo trên **Colab L4** (Gemini chạy, Q8_0, `-ngl 99`, b13043), không phải laptop A · knee -np 1 / 2 / 4 = 0,436 / 0,872 / 1,307 req/s · goodput max 0,469 / 0,816 / 1,040 · ITL p50 ≤ 69 ms · `results/sweep.json` đã push |
| Mục 4 REPORT | DONE | 01:15 | Ghi rõ đo trên Colab, dự đoán -np 2 thắng đã sai (-np 4 thắng) |

### B · Prompt + Review
| Việc | Trạng thái | Giờ | Số chính / ghi chú |
|---|---|---|---|
| P0 chuẩn bị (+ model dự phòng) | DONE | 17:07 | 41 test qua · smoke Qwen3-0.6B đủ 4 bước · Qwen3-8B Q4_K_M và Q8_0 đã kiểm SHA-256 |
| T2 prompt order | DONE | 19:56 | Qwen3-8B · 20 lượt/biến thể · TTFT A / B / B·256: 293 / 5003 / 5188 ms · có trim demo |
| Mục 2 REPORT | DONE | 19:56 | Đối chiếu TTFT, `prompt_n`, `cache_n` và dự đoán trước đo |
| Mục 3 REPORT | DONE (A điền hộ B) | 01:40 | Bảng tốc độ, KLD, gate và cấu hình `-ngl 12` đã điền từ `results/quant.json`. B chỉ cần đọc lại và đối chiếu ở R1; không viết lại. |
| Giới hạn | DONE | 19:56 | Phạm vi phép đo prompt, khác biệt máy và bộ câu hỏi tiếng Việt |
| R1 review chéo số | DONE (A làm hộ B) | 01:50 | Đã đối chiếu Mục 1–4 với `results/*.json`: TTFT Mục 2 (293 / 5003 / 5188 ms, 17,1× và 17,7×), KV, bảng quant, knee. Đã làm rõ mốc P1 (kv.json 17:28 trước commit đăng ký 19:41) và bổ sung Giới hạn. |

### C · KV + Report owner
| Việc | Trạng thái | Giờ | Số chính / ghi chú |
|---|---|---|---|
| P0 chuẩn bị | DONE | 17:28 | KV đo được trên M4 Pro 24 GB, llama.cpp b12977 |
| P1 đăng ký trước | DONE | 18:00 | gate.json (commit abe8b31) · SLO + dự đoán Mục 2/3/4 trong REPORT.md |
| T1 KV | DONE | 17:28 | lệch lớn nhất: 0,00 % (f16 576 / q8_0 306 / q4_0 162 MiB) |
| Header + Mục 1 + Khuyến nghị | DONE (A làm hộ C) | 01:50 | Khuyến nghị: Qwen3-8B-Q8_0, `-np 4`, knee 1,307 req/s (Colab L4), qua gate. |
| R2 verify + nộp | DONE (A làm hộ C) | 01:55 | verify: 26 PASS / 0 FAIL / 1 INFO |

### Phụ thuộc (ai chờ ai)
```
P1 (C) ──► T3 (A) ──► T4 (A) ──► Mục 4 (A) ──┐
              └──► Mục 3 (B) ─────────────────┼──► R1 (B) ──► R2 (C) ──► nộp 12:45
T1 (C), T2 (B) chạy song song ngay T+0 ───────┘
```

### Mốc thời gian (T = 11:00)
| Mốc | Kỳ vọng |
|---|---|
| T+0 | A chạy T3 · B chạy T2 · C chạy T1 |
| T+30 | T1, T2 DONE |
| T+40 | T3 DONE, A báo bản qua gate → A chạy T4, B viết Mục 3 |
| T+75 | T4 DONE |
| T+90 | R1 DONE |
| T+100 | R2: verify 0 FAIL, push |

## 4 · Quy ước git khi cập nhật

1. Trước khi sửa: `git pull --rebase`.
2. Commit chỉ gồm file của mình + khối status của mình trong `TEAM_PLAN.md`.
3. Message: `<mã việc>: <trạng thái> - <số chính>` — ví dụ:
   - `prereg: DONE - gate + SLO + du doan`
   - `T3: DONE - Q8_0 qua gate, Q4_K_M truot cua 1`
   - `T4: DOING - xong -np 1, 2`
   - `T2: BLOCKED - llama-server khong chay tren Windows`
4. Push ngay sau khi commit; conflict ở `TEAM_PLAN.md` → giữ khối của người khác nguyên vẹn, chỉ giữ thay đổi của mình.
5. **Cấm**: commit `models/`, `*.kld`, `results/logs/`; sửa `submission/gate.json` sau P1; chạy bất cứ thứ gì nặng trên máy A khi đang đo.

## 5 · Khi có sự cố

| Sự cố | Xử lý |
|---|---|
| Máy A hỏng / quá chậm | B chuyển thành bench (đã có model): chạy lại T3 → T4 trên máy B, ghi rõ trong REPORT |
| T2 không kịp 20 lượt | Chạy `--turns 10`, ghi rõ trong REPORT (verify FAIL mục "đủ lượt" nhưng rubric không trừ khi nói rõ) |
| Không bản nào qua gate | Không ship bản trượt làm mặc định; khuyến nghị bản lớn nhất, nói rõ ô khuyến nghị là "trượt" nếu buộc phải dùng |
| Hết giờ giữa T4 | Dùng các `-np` đã đo xong (cần ≥ 2), ghi phần thiếu vào Giới hạn |
