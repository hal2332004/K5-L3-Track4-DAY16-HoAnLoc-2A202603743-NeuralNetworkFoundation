# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** `2A202603743` · **Seed (in từ `set_student`):** `1383456877` (phiên `351b05ab`)

## 0. Kết quả
Accuracy val của bản nộp: **91,11%** (`macro-F1: 89,47%`, recall biển STOP: `1,00`) · Số lần chạy trong `runs.csv`: **21**.

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
Thí nghiệm **A** (`CONFIG_A`: 1 lớp ẩn 128, SGD `lr=0,01`, không momentum, `normalize=False`, 10 epoch) chỉ đạt **train 50,93% · val 43,85%** (chênh `+7,1` điểm), cả `train_loss` (`3,67 → 2,04`) và `val_loss` (`3,60 → 2,18`) đều còn đang đi xuống ở epoch 10 → **underfit** rõ rệt, dù gradient bình thường (`L1/L2 = 0,826`, lớn nhất `0,918`).

- **Phép kiểm 1 (`check_step0`):** `loss bước 0 = 3,76`, khớp hoàn toàn với $\ln 43 = 3,76$. Điều này **loại trừ** lỗi khởi tạo trọng số, lỗi hàm loss và lỗi gán nhãn (mạng mới khởi tạo dự đoán gần đều $1/43$).
- **Phép kiểm 2 (`overfit_one_batch` trên 16 ảnh, 200 bước):**
  - Chưa chuẩn hoá (`CONFIG_A`): loss giảm rất chậm (`3,7678 → 3,5192 → 2,1426`).
  - Đã chuẩn hoá (`normalize=True`): loss tụt nhanh xuống sát 0 (`3,8424 → 0,2305 → 0,0190`).
  - Phép kiểm này **loại trừ** lỗi ở code vòng huấn luyện/lan truyền ngược, đồng thời chỉ ra nút thắt nằm ở thang đo/phân phối đầu vào.
- **Thống kê đầu vào (`feature_stats`):** cả HOG (1764 cột: `mean 0,019…0,318`, `std 0,047…0,205`) và lưới màu (48 cột: `mean 0,267…0,390`, `std 0,186…0,275`) đều không âm (không căn giữa quanh `0`) và chênh lệch độ lệch chuẩn nhiều lần giữa các cột, làm bề mặt loss bị kéo dẹt và SGD học rất chậm.
- **So sánh trước/sau (B so với A):** chỉ bật `normalize=True` (tính `mean/std` riêng trên `train` để tránh rò rỉ dữ liệu và giữ nhất quán khi suy luận) đã giúp val tăng vọt từ **43,85% → 89,12%** (**+45,27 điểm %**).

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)

| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---:|---:|---|---|
| **A** | Khởi điểm | — | 65,0 | 43,85 | **Underfit** | Đầu vào chưa chuẩn hoá (không căn giữa, lệch thang đo) và không momentum |
| **B** | A | `normalize=True` | 60,0 / 90,0 | 89,12 | **Ổn** | Chuẩn hoá đưa các đặc trưng về mean 0, std 1 giúp SGD hội tụ nhanh hơn nhiều |
| **C** | B | `momentum=0,9` | 95,0 | 91,11 | **Ổn** | Quán tính làm mượt hướng cập nhật và tăng lr hiệu dụng, vượt mốc 90% |
| **D** | C | `lr=1e-4` | 90,0 / 50,0 | 47,13 | **Underfit** | Learning rate giảm 100 lần nên bước đi quá nhỏ trong 10 epoch (bất ngờ nhất lúc đầu) |
| **E** | C | `optimizer="adam"` | 60,0 / 80,0 | 86,12 | **Overfit** | Giữ nguyên `lr=0,01` quá lớn cho Adam → `val_loss` vọt `1,49 → 10,83`, gap `+13,4` điểm |
| **F** | C | `batch_size=1024` | 80,0 | 89,90 | **Ổn** | Batch lớn giảm số bước cập nhật mỗi epoch nên hội tụ chậm hơn C ở 10 epoch |
| **F** | C | `batch_size=16` | 80,0 | 91,24 | **Ổn** | Nhiều bước cập nhật hơn mỗi epoch, nhỉnh hơn C nhẹ nhưng chạy lâu hơn (19s vs 4s) |
| **F-lr** | F (`bs=16`) | `lr=1e-4` | 85,0 | 87,73 | **Ổn** | Giảm lr quá nhỏ trên batch 16 làm chậm tốc độ học, val giảm 3,5 điểm |
| **G** | C | `hidden=(1024,512,256)` | 90,0 | 90,18 | **Ổn** | Mạng nhiều tham số hơn, train đạt 100%, `val_loss` bắt đầu tăng nhẹ sau epoch 5 |
| **H** | G | `epochs=20` | 90,0 | 90,57 | **Ổn** | Train giữ 100%, `val_loss` tăng dần (`0,355 → 0,401`), dấu hiệu chớm overfit |
| **M** | C | `hidden=(256,)*6` (`relu`) | 90,0 | 81,99 | **Overfit** | Mạng sâu 6 lớp không regularization dễ học thuộc train (`98,2%`), gap `+16,2` điểm |
| **I** | C | `dropout=0,2` | 90,0 | **92,33** | **Ổn** | Tắt ngẫu nhiên 20% nơ-ron giúp giảm đồng thích nghi, thu hẹp gap còn `+7,7` điểm |
| **J** | C | `weight_decay=1e-4` | 94,0 | 91,19 | **Ổn** | Phạt L2 nhẹ, cải thiện rất nhỏ so với C |
| **K** | C | `scheduler="cosine"` | 89,0 | 91,32 | **Ổn** | Giảm dần lr theo hàm cos giúp hội tụ ổn định hơn ở các epoch cuối |
| **L** | C | `input_noise=0,1` | 87,0 | 91,06 | **Ổn** | Thêm nhiễu nhẹ đầu vào giữ val tương đương C |
| **X** | C | `weight_decay=0,2` | 92,0 / 75,0 | 65,84 | **Underfit** | Weight decay quá lớn kìm hãm trọng số, train chỉ đạt `72,6%` |
| **final** | C | Chạy lại `seed_offset=0` | 91,0 | **91,11** | **Ổn** | Tái lập chính xác cấu hình đã chọn để lưu `submission/model.pt` |

*(Thống kê dự đoán từ notebook: sai lệch trung bình `-1,2` điểm — thường đoán cao hơn thực tế; bất ngờ nhất là **D** đoán `90,0%` nhưng ra `47,1%` do đánh giá thấp tác động của việc giảm `lr` 100 lần.)*

### 2b. Ba hình đã chọn để trình chiếu
1. **Hình 1 — Underfit (`L.viz.curves(rA)` và `L.viz.report(rA)`):** *Thấy gì:* train (`50,9%`) và val (`43,9%`) đều thấp, hai đường loss còn dốc xuống ở epoch 10. *Vì sao:* đầu vào chưa chuẩn hoá và chưa có momentum khiến SGD bước quá chậm. *Đổi gì để sửa:* bật `normalize=True` (B) và thêm `momentum=0,9` (C).
2. **Hình 2 — Overfit (`L.viz.diagnose(rE)` / lịch sử `E` với Adam `lr=0,01`, và `M` 6 lớp):** *Thấy gì:* train đạt `99,5%` nhưng val chỉ `86,1%` (gap `+13,4` điểm), `val_loss` tăng vọt từ `1,49` lên `10,83`. *Vì sao:* `lr=0,01` quá lớn cho optimizer thích nghi Adam khiến mô hình dao động và học vẹt tập train. *Đổi gì để sửa:* giảm `lr` riêng cho Adam (cỡ `1e-3`) hoặc thêm `dropout` (như lượt I giảm gap xuống `7,7` điểm).
3. **Hình 3 — So sánh cải tiến (`L.viz.compare(tags=["A", "B", "C"])`):** *Thấy gì:* đường val accuracy bật từ `43,9%` (A) lên `89,1%` (B) rồi `91,1%` (C) ngay trong 10 epoch. *Vì sao:* chuẩn hoá giải quyết lỗi thang đo đầu vào, còn momentum tăng tốc hội tụ dọc theo thung lũng hàm loss. *Đổi gì để sửa tiếp:* thêm regularization như `dropout=0,2` (I đạt `92,33%`) để tiếp tục kéo val lên.

## 3. Cấu hình cuối
Bản nộp `final` (`submission/model.pt`, `submission/config.json`) dùng cấu hình của lượt **C**: `hidden=(128,)`, `activation="relu"`, `optimizer="sgd"`, `lr=0,01`, `momentum=0,9`, `batch_size=128`, `epochs=10`, `normalize=True`, `dropout=0,0`, `weight_decay=0,0`, `seed_offset=0`.
- **Lý do chọn:** đơn giản (chỉ 1 lớp ẩn 128, gọn và chạy rất nhanh ~4 giây), gradient ổn (`L1/L2 = 2,17`), vượt ngưỡng `>90%` (`val 91,11%`, `macro-F1 89,47%`) và biển an toàn **STOP (lớp 14)** đạt `precision 0,92`, **`recall 1,00`**.
- **Phân tích lớp yếu trên `final`:** yếu nhất là lớp `40` (*Roundabout mandatory*, F1 `0,32`, recall `0,20`) bị nhầm rải rác sang *Stop* (7) và *Speed limit 120* (6); trên `confusions` nổi bật cặp `Go straight or left (37) → Ahead only (35)` (19 ảnh), `Turn left ahead (34) → Keep right (38)` (11 ảnh) và `Speed limit 30 ↔ 50` (22 & 12 ảnh) do lớp hiếm có ít mẫu và đặc trưng HOG + màu cỡ `32×32` khó phân biệt mũi tên/chữ số nhỏ.
- **3 lần chạy tốt nhất:** `I` (`92,33%`, `dropout=0,2`), `K` (`91,32%`, `scheduler="cosine"`), `F` (`91,24%`, `batch_size=16`).
- **3 lần chạy tệ nhất:** `A` (`43,85%`, khởi điểm), `D` (`47,13%`, `lr=1e-4`), `X` (`65,84%`, `weight_decay=0,2`).

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** Chạy ô *Xổ số seed* cho thấy chỉ đổi seed cũng làm `val` dao động vài phần mười điểm phần trăm, nên chênh lệch nhỏ giữa các lượt như `C` (`91,11%`), `J` (`91,19%`) và `K` (`91,32%`) chưa chắc khẳng định cấu hình nào vượt trội hơn thật sự.
- **Giới hạn của tập `val`:** GTSRB mất cân bằng gần 11 lần; các lớp hiếm nhất (`0`, `19`, `37`, `40`…) chỉ có đúng **1 track (30 ảnh)** trong `val`. Do đó điểm trên `val` nhạy cảm với vài biển cụ thể và có thể chênh lệch so với tập `test` (`12.630` ảnh).
- **Điều chưa thử hết:** Chưa cập nhật bản nộp sang cấu hình `I` (`dropout=0,2` đạt `92,33%`), chưa dò `lr` riêng (cỡ `1e-3`) cho `Adam`/`AdamW`, chưa chạy `D` với `lr` rất lớn (`0,5`) để quan sát trực tiếp phân kỳ và chưa chạy `M` với `sigmoid` trên đúng seed cá nhân.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
1. **Lấy `I` (`dropout=0,2`, `92,33%`) làm mốc**, lần lượt thử thêm từng thay đổi một: (a) thêm `scheduler="cosine"` hoặc tăng `epochs=20`, (b) thử mạng rộng hơn `(512, 256)` kết hợp `dropout=0,3` → **dự đoán:** `val` tăng lên khoảng **92,8%–93,2%** nhờ giảm overfit mà vẫn đủ dung lượng tách các biển gần giống nhau.
2. **Dò lại `lr` cho `AdamW`** (từ mốc `E`, thử `lr=1e-3` và `3e-4` kèm `weight_decay=1e-2`) → **dự đoán:** chấm dứt hiện tượng `val_loss` bùng lên ở `E` và đạt `val` quanh **92,0%–92,5%**.
3. **Chạy thêm 2 thí nghiệm minh hoạ hiện tượng:** `D` với `lr=0,5` (dự đoán **phân kỳ / gradient nổ**) và `M` với `activation="sigmoid"` (dự đoán **gradient biến mất**, `val ≈ 5,4%`).
