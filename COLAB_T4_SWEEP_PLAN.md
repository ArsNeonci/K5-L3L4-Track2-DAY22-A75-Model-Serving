# Plan cho Gemini (Antigravity CLI + Colab): chạy T4 open-loop sweep

## Mục tiêu
Chạy `steps/4_sweep.py` với **Qwen3-8B-Q8_0** (bản đã qua gate) trên Colab GPU, thu `results/sweep.json` và `results/sweep.svg`. Chỉ làm đúng việc này.

## Phải nói rõ với người dùng trước khi chạy (đánh đổi)
Đề bài hỏi "trên laptop của bạn". Máy A (laptop RTX 3050 4 GB) chỉ offload được 12 lớp, tg của Q8_0 chỉ ~3 t/s nên sweep trên máy A rất chậm. Chạy trên Colab GPU cho số **khác máy**: knee sẽ cao hơn nhiều và **không phải số của laptop**. Vì vậy:
- REPORT Mục 4 phải ghi rõ "đo trên Colab (GPU …), không phải laptop A" và không so chéo với Mục 3 (đo trên máy A).
- Phần gate (KLD, tiếng Việt) không phụ thuộc máy nên vẫn dùng được.

## Ràng buộc (đúng chính xác, không đổi sau khi thấy kết quả)
| Tham số | Giá trị |
|---|---|
| Model | `Qwen3-8B-Q8_0.gguf` từ repo `Qwen/Qwen3-8B-GGUF`, 8.709.518.112 byte, sha256 `408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6` |
| llama.cpp | tag **b13043**, build `llama-server` |
| SLO (đã đăng ký trước) | TTFT p95 ≤ 2 s, ITL ≤ 100 ms (mặc định `--slo-ttft 2.0 --slo-itl 0.1`; **không đổi**) |
| `-np` | 1 2 4 |
| Số request mỗi mức | `--n 20` |
| Rate | để script tự chọn (không truyền `--rates`) |
| Không được | sửa code trong `steps/` hay `servekit/`, đổi SLO, đổi model, in token ra log, chia sẻ file công khai |

## Các bước

### 1. Runtime Colab
Runtime **GPU** (ưu tiên L4 hoặc A100, 8,7 GB Q8_0 + KV vừa VRAM 24 GB; T4 15 GB cũng vừa cho `-np 1 2`, `-np 4` có thể thiếu). Kiểm `!nvidia-smi`, `!free -g`, `!df -h /content` (trống ≥ 20 GB). Ghi lại tên GPU.

### 2. Đưa repo vào Colab
Người dùng upload file zip repo (`lab22-repo.zip`, xuất bằng `git archive`) lên `/content`, rồi:
```bash
cd /content && unzip -q lab22-repo.zip -d lab22 && cd lab22
python -m pip -q install -r requirements.txt   # chỉ stdlib nên có thể trống
```

### 3. Build llama-server b13043 (CUDA)
```bash
cd /content && git clone --depth 1 --branch b13043 https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j"$(nproc)"
./build/bin/llama-server --version      # phải ra build 13043
```

### 4. Tải model + kiểm sha256
```bash
cd /content/lab22 && mkdir -p models
pip -q install huggingface_hub
python - <<'EOF'
from huggingface_hub import hf_hub_download
hf_hub_download("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q8_0.gguf", local_dir="models")
EOF
sha256sum models/Qwen3-8B-Q8_0.gguf     # phải khớp bảng ràng buộc, sai thì xoá và tải lại
```

### 5. Chạy sweep
```bash
cd /content/lab22
export LLAMA_BIN_DIR=/content/llama.cpp/build/bin
export N22_LLAMA_ARGS="-ngl 99"
python -u steps/4_sweep.py --model models/Qwen3-8B-Q8_0.gguf --np 1 2 4 --n 20 2>&1 | tee sweep.log
```
Ước tính 20–40 phút. Không chạy thứ gì khác trên runtime trong lúc đo (làm lệch số). Nếu Colab ngắt, chạy lại từ đầu; không ghép hai lần đo.

### 6. Kiểm tra
- `results/sweep.json` tồn tại, `load.kind` chứa "open", có `slo.ttft_p95_s = 2`.
- Có ≥ 2 mức `-np`, mỗi đường ≥ 4 mức rate, mỗi đường có `knee_rate`.
- `machine` trong JSON ghi đúng GPU Colab (script tự ghi).

### 7. Bàn giao
Lưu `results/sweep.json`, `results/sweep.svg`, `sweep.log` lên Google Drive riêng của người dùng (không chia sẻ công khai). Báo lại:
1. Bảng cuối của `sweep.log` (knee, goodput max, ITL p50 theo `-np`).
2. Tên GPU, RAM, build llama.cpp.
3. Mọi cảnh báo trong log (request timeout, `-np 4` thiếu bộ nhớ…).

## Phía máy A sau khi nhận file (không phải việc của Gemini)
1. Đặt vào `results/sweep.json`, `results/sweep.svg`.
2. Viết Mục 4 trong REPORT, **ghi rõ đo trên Colab**; sửa lại dự đoán Mục 4 (dự đoán cũ dựa trên laptop 4 GB VRAM) cho trung thực.
3. `python verify.py`, rồi commit và push.

## Khi nào không dùng plan này
Nếu muốn số của chính laptop A thì chạy cục bộ: `GGML_VK_VISIBLE_DEVICES=1`, `N22_LLAMA_ARGS="-ngl 12"`, `--np 1 2` với 4–5 mức rate nhỏ.
