# Báo cáo Day 17 · Kiến trúc Mạng Nơ-ron (MNIST)

## 1. So sánh MLP và CNN (số tham số, `val_acc`, và vai trò dùng chung kernel)

| Model (`config`) | Số tham số (`params`) | `val_acc` (3 seed) | `test_acc` (3 seed) | `val_shift4` (3 seed) | `train_s` (s) | `p95_ms` (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `raw_mlp` (`default`) | 50,890 | 95.23% ± 0.41% | 95.83% ± 0.34% | 27.96% ± 1.01% | 2.40 ± 0.30 | 0.044 (median) |
| `cnn` (`w8-flatten`) | 9,098 | 98.13% ± 0.16% | 98.46% ± 0.07% | 60.49% ± 1.43% | 31.00 ± 1.31 | 0.492 (median) |

- **Số tham số và độ chính xác:** `cnn` (`9,098` tham số) ít hơn `raw_mlp` (`50,890` tham số) khoảng **5.6 lần**, nhưng đạt `val_acc` trung bình **98.13% ± 0.16%**, cao hơn `raw_mlp` (**95.23% ± 0.41%**) gần **2.9 điểm phần trăm**.
- **Vai trò của dùng chung kernel (weight sharing):** `raw_mlp` duỗi ảnh 28×28 thành 784 chiều và cấp một trọng số riêng cho mỗi pixel đến từng neuron ẩn, nên phần lớn tham số bị lãng phí để học lại cùng một nét (cạnh ngang, nét cong) tại từng tọa độ cố định. Ngược lại, `conv2d` dùng **cùng một bộ lọc 3×3** trượt qua mọi vị trí của ảnh, vừa giảm mạnh số tham số cần học, vừa ép mô hình trích xuất đặc trưng cục bộ bất biến tương đối với vị trí nhỏ (kết hợp với `MaxPool2d(2)` giúp `val_shift4` tăng từ 27.96% lên 60.49%).

---

## 2. Shuffle test (`--permute`) ở seed 0: Ảnh hưởng của vị trí tương đối giữa các pixel

| Model (`config`, seed 0) | `val_acc` (ảnh gốc) | `val_acc` (`--permute`) | Chênh lệch (`val_acc`) | `test_acc` (ảnh gốc) | `test_acc` (`--permute`) |
|---|---:|---:|---:|---:|---:|
| `raw_mlp` (`default`) | 0.9482 (94.82%) | 0.9528 (95.28%) | +0.46 đpt | 0.9552 (95.52%) | 0.9586 (95.86%) |
| `cnn` (`w8-flatten`) | 0.9824 (98.24%) | 0.9460 (94.60%) | **-3.64 đpt** | 0.9846 (98.46%) | 0.9490 (94.90%) |

- **`raw_mlp` hầu như không bị ảnh hưởng** khi áp dụng cùng một hoán vị pixel cố định (94.82% → 95.28%, chỉ dao động trong mức nhiễu khởi tạo/SGD), vì phép nhân ma trận `x @ W1` đối xử bình đẳng với mọi cột đầu vào, không có giả định về cấu trúc không gian 2D hay pixel lân cận.
- **`cnn` giảm mạnh 3.64 điểm phần trăm** (98.24% → 94.60%) vì các bộ lọc 3×3 dựa vào giả định **tính cục bộ không gian (spatial locality)**: các pixel cạnh nhau tạo thành nét, góc, cạnh. Khi pixel bị xáo trộn cố định, các ô 3×3 không còn chứa cấu trúc hình học liên tục, khiến dùng chung kernel mất tác dụng trích xuất đặc trưng thị giác.

---

## 3. Thử nghiệm Bước 3 ở seed 0 (cải tiến CNN và kiến trúc khác)

Ngưỡng lọc theo đề bài tại seed 0: `val_acc >= 0.9824 - 0.005 = 0.9774` (97.74%).

| Model | Config | `params` | `val_acc` | Đạt ngưỡng (≥0.9774) | `val_shift4` | `p95_ms` | `train_s` |
|---|---|---:|---:|:---:|---:|---:|---:|
| `cnn` (baseline) | `w8-flatten` | 9,098 | 0.9824 | — | 0.6128 | 0.492 | 30.8 |
| `cnn` (+ aug) | `w8-flatten-aug2` | 9,098 | **0.9806** | Có | **0.9094** | 0.483 | 31.5 |
| `cnn` (+ bn) | `w8-flatten-bn` | 9,146 | 0.9814 | Có | 0.6386 | 0.742 | 31.9 |
| `cnn` (+ gap) | `w8-gap` | 1,418 | 0.6624 | Không | 0.6488 | 0.440 | 29.7 |
| `cnn_attn` | `default` | 15,306 | 0.9788 | Có | 0.8794 | 1.276 | 43.9 |
| `lstm` | `default` | 24,714 | 0.9666 | Không | 0.4764 | 0.348 | 9.4 |
| `vit` | `default` | 19,594 | 0.9340 | Không | 0.5432 | 1.349 | 32.9 |

- **So sánh kiến trúc khác với CNN gốc:**
  - `cnn_attn` (`15,306` tham số) dùng stem tích chập rồi áp dụng self-attention trên 49 vị trí (7×7), đạt `val_acc = 0.9788` (chỉ thấp hơn CNN gốc 0.36 đpt) nhưng **`val_shift4` tăng vọt lên 0.8794** (so với 0.6128 của CNN gốc) vì attention cho phép các token tương tác toàn cục bất kể vị trí. Đánh đổi là số tham số tăng ~1.68×, thời gian train tăng từ `30.8s` lên `43.9s`, và độ trễ `p95_ms` tăng ~2.6× (`1.276 ms` so với `0.492 ms`).
  - `lstm` (`24,714` tham số) đọc tuần tự 28 hàng nên train nhanh trên CPU (`9.4s`, `p95_ms = 0.348 ms`), nhưng `val_acc = 0.9666` và `val_shift4 = 0.4764` đều kém hơn CNN gốc do thiếu inductive bias 2D theo cả chiều dọc và ngang.
  - `vit` (`19,594` tham số) chia patch 4×4 thiếu inductive bias cục bộ nên với 2 epoch trên MNIST chỉ đạt `val_acc = 0.9340` và độ trễ cao (`1.349 ms`).
  - `cnn` với `--head gap` (`1,418` tham số) mất hoàn toàn thông tin vị trí tương đối giữa các nét (vd. phân biệt số 6 và số 9 khó hơn với mạng nông 2 lớp conv) nên `val_acc` tụt xuống `0.6624`.

---

## 4. Cấu hình đã chọn, kết quả qua 3 seed và rủi ro thực tế

- **Cấu hình chọn:** `model = cnn`, `config = w8-flatten-aug2` (`python train.py --model cnn --augment 2`).
- **Lý do chọn:** Trong số các cấu hình đạt ngưỡng `val_acc >= 0.9774` ở seed 0 (`w8-flatten-aug2`, `w8-flatten-bn`, `cnn_attn`), `cnn` với `--augment 2` đạt **`val_shift4 = 0.9094` cao nhất** (+29.66 đpt so với baseline 0.6128), trong khi `val_acc` chỉ giảm 0.18 đpt (0.9806 vs 0.9824), giữ nguyên số tham số (`9,098`) và độ trễ inference thấp.
- **Kết quả qua 3 seed (0, 1, 2) so với CNN gốc (`w8-flatten`):**

| Model (`config`) | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` | `shift4_acc` | `train_s` (s) |
|---|---:|---:|---:|---:|---:|---:|
| `cnn` (`w8-flatten`) | 98.13% ± 0.16% | 60.49% ± 1.43% | 98.46% ± 0.07% | 95.25% ± 0.74% | 62.81% ± 1.31% | 31.00 ± 1.31 |
| `cnn` (`w8-flatten-aug2`) | **97.94% ± 0.11%** | **90.06% ± 0.79%** | **98.51% ± 0.06%** | **97.72% ± 0.10%** | **91.06% ± 0.58%** | 32.77 ± 1.12 |

  Trên tập test, `w8-flatten-aug2` đạt `test_acc = 98.51% ± 0.06%` (ngang ngửa và ổn định hơn baseline), đồng thời cải thiện mạnh `shift2_acc` từ `95.25%` lên **`97.72% ± 0.10%`** và `shift4_acc` từ `62.81%` lên **`91.06% ± 0.58%`**.
- **Rủi ro khi dùng thực tế:** Mô hình chỉ được huấn luyện với phép dịch ngẫu nhiên `max_px=2` trong khung 28×28 và vẫn dùng `flatten` ở lớp cuối, nên nếu ảnh thực tế bị **dịch lớn hơn (>4–6 pixel), xoay, phóng to/thu nhỏ hoặc đổi độ dày nét / nhiễu nền**, độ chính xác sẽ suy giảm; ngoài ra ảnh lệch sát biên có nguy cơ bị cắt mất nét chữ.

---

## 5. Bonus · Bước 4: Diffusion (`TinyUNet`, 349,633 tham số, `cuda`, 3 epoch)

Chạy `python diffuse.py --epochs 3` (`eta=1.0`, `T=200`, thời gian train `56.4s` trên CUDA GPU):

| `network_calls` | `batch` | `seconds_for_64` (s) | `ms_per_call` (ms) | File ảnh |
|---:|---:|---:|---:|---|
| 200 | 64 | 1.63 | 8.2 | `samples_200.png` |
| 20 | 64 | 0.14 | 7.1 | `samples_20.png` |
| 5 | 64 | 0.04 | 9.0 | `samples_5.png` |

- **Đánh đổi chất lượng và thời gian:** Thời gian sinh 64 ảnh tỉ lệ gần như tuyến tính với số lần gọi mạng (`network_calls`): giảm từ 200 xuống 20 lần giúp tăng tốc ~11.6× (`1.63s` → `0.14s`) mà vẫn giữ chữ số rõ nét; giảm tiếp xuống 5 lần chỉ mất `0.04s` (~40× nhanh hơn 200 bước) nhưng bước nhảy lớn làm ảnh sinh ra mờ và méo nét hơn.
