# Plan cho Gemini (Antigravity CLI + Colab): tính base logits `Qwen3-8B-base.kld`

## Mục tiêu
Tạo file `Qwen3-8B-base.kld` (~620 MB) = logits của **Qwen3-8B BF16** trên đúng văn bản KLD của lab, để máy A so KLD cho các bản quant (cửa 1 của gate). Chỉ làm đúng việc này; không chạy benchmark nào khác.

## Ràng buộc (bắt buộc đúng, nếu sai file sẽ không dùng được)
| Tham số | Giá trị |
|---|---|
| Model | `Qwen3-8B-BF16.gguf`, repo `unsloth/Qwen3-8B-GGUF`, 16.388.044.384 byte, sha256 `5e416a2020fe63e76ea13c8979be35fc6070aaf3578f7876400c55c2f5c3eb30` |
| Văn bản | `data/logix/kld_text.txt` của repo, 30.569 byte, sha256 `b4b5459782a9a14223dc70978b1f5c497699e82a4b1ea97fc0e25b0d8a0ab08c` |
| Context | `-c 512` |
| Số chunk | `--chunks 8` |
| llama.cpp | tag **b13043** (build máy A), dùng `llama-perplexity` |
| Không được | đổi chunk/ctx, dùng bản lượng tử làm base, đăng nhập hộ ai ngoài tài khoản Colab của người dùng, in token/secret ra log |

## Các bước

### 1. Runtime Colab
- Tạo notebook mới, runtime **High-RAM** (cần > 20 GB RAM). Ưu tiên GPU L4/A100; T4 (15 GB VRAM) không chứa nổi BF16 nên chạy CPU cũng chấp nhận được.
- Kiểm: `!free -g` (RAM ≥ 20 GB), `!df -h /content` (trống ≥ 25 GB), `!nvidia-smi` (nếu có GPU).
- Nếu không có High-RAM: **dừng và báo người dùng**, không chạy tiếp (RAM thường 12 GB sẽ không đủ).

### 2. Build llama.cpp b13043
```bash
git clone --depth 1 --branch b13043 https://github.com/ggml-org/llama.cpp
cd llama.cpp
# có GPU:
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
# không GPU:  cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-perplexity -j"$(nproc)"
./build/bin/llama-perplexity --version
```
Done khi in ra `build: ... (13043)`.

### 3. Tải model + kiểm sha256
```bash
pip -q install huggingface_hub
python - <<'EOF'
from huggingface_hub import hf_hub_download
print(hf_hub_download("unsloth/Qwen3-8B-GGUF", "Qwen3-8B-BF16.gguf", local_dir="/content/models"))
EOF
sha256sum /content/models/Qwen3-8B-BF16.gguf
```
Done khi sha256 **khớp** bảng trên. Không khớp: xoá file và tải lại.

### 4. Đưa văn bản KLD vào Colab
Người dùng upload `data/logix/kld_text.txt` (hoặc `git clone` repo `ArsNeonci/K5-L3L4-Track2-DAY22-A75-Model-Serving` rồi lấy file). Kiểm `sha256sum kld_text.txt` khớp bảng trên.

### 5. Tính base logits
```bash
./llama.cpp/build/bin/llama-perplexity \
  -m /content/models/Qwen3-8B-BF16.gguf \
  -f /content/kld_text.txt \
  -c 512 --chunks 8 \
  --kl-divergence-base /content/Qwen3-8B-base.kld \
  2>&1 | tee /content/base.log
```
Thêm `-ngl 99` nếu có GPU L4/A100 đủ VRAM, nếu không để CPU. Ước tính: CPU 20–60 phút, GPU vài phút.

### 6. Kiểm tra kết quả
- `ls -l /content/Qwen3-8B-base.kld`: kỳ vọng **~620 MB** (khoảng 77,5 MB × 8 chunk). Lệch xa (< 500 MB hoặc > 700 MB) thì báo lỗi, không bàn giao.
- `base.log` có dòng PPL cuối (`Final estimate` hoặc tương đương) và không có `error`/`out of memory`.
- Ghi lại: `sha256sum /content/Qwen3-8B-base.kld`.

### 7. Bàn giao
- Lưu `Qwen3-8B-base.kld` và `base.log` lên Google Drive của người dùng (thư mục riêng, không chia sẻ công khai), rồi nhờ người dùng tải về.
- Báo lại đúng các thông tin sau: kích thước file, sha256, dòng cuối của `base.log`, loại runtime (CPU/GPU, RAM), build llama.cpp.

## Phía máy A sau khi nhận file (không phải việc của Gemini)
1. Đặt file vào `models/Qwen3-8B-base.kld` (đã nằm trong `.gitignore`).
2. Chạy:
   ```
   python steps/3_quant.py --models models/Qwen3-8B-Q4_K_M.gguf models/Qwen3-8B-Q8_0.gguf --kld-base models/Qwen3-8B-base.kld --repeats 5
   ```
3. Nếu `llama-perplexity` báo không đọc được file, nguyên nhân thường là khác build; tính lại đúng b13043.
4. Ghi vào REPORT Mục 3: base do nhóm tự tính trên Colab (ghi build, loại runtime), không phải file GV phát.

## Khi nào dùng plan này
Chỉ khi T3 chạy cục bộ (tự tính base từ BF16 trên máy A, RAM 15,4 GB) bị hết bộ nhớ hoặc quá chậm. Nếu T3 cục bộ chạy xong thì bỏ qua file này.
