# Báo Cáo Thực Hành Tuần 7 (Buổi 8 - UET.AI2010)
## AI Hoạt Động Như Thế Nào? — Từ Hệ Chuyên Gia Đến Học Máy Và Học Sâu

- **Học phần:** Nhập môn Trí tuệ nhân tạo (`UET.AI2010`) — Viện Trí tuệ nhân tạo, Trường ĐH Công nghệ, ĐHQGHN
- **Notebook đầy đủ câu lệnh, kết quả chạy & biểu đồ:** [`Bai_Tap_Week7_AI2010.ipynb`](./Bai_Tap_Week7_AI2010.ipynb)

---

## 1. Cấu trúc kho mã nguồn (Repository Structure)

```text
AI2010_Week7/
├── Bai_Tap_Week7_AI2010.ipynb   # Jupyter Notebook tổng hợp toàn bộ code, kết quả chạy, biểu đồ & phân tích
├── README.md                    # Báo cáo tổng hợp kết quả thực nghiệm & trả lời câu hỏi thảo luận
├── requirements.txt             # Danh sách thư viện Python cần thiết
├── gen_data.py                  # Script sinh dữ liệu tự tạo với seed cố định (seed=7)
├── data/                        # Dữ liệu thực nghiệm
│   ├── diem_thi.csv             # 60 mẫu: gio_hoc, so_buoi_vang -> diem, dau
│   ├── iris.csv                 # 150 mẫu hoa Iris: 4 đặc trưng hình thái -> 3 loài
│   └── khach_hang.csv           # 150 mẫu khách hàng: thu_nhap, diem_chi_tieu (không nhãn)
├── code/                        # 14 tệp mã nguồn chạy độc lập theo thứ tự bài giảng
│   ├── 01_linreg.py             # Hồi quy tuyến tính đa biến (scikit-learn)
│   ├── 02_gradient_descent.py   # Hồi quy tuyến tính bằng hạ gradient viết từ đầu
│   ├── 03_logistic.py           # Hồi quy Logistic dự đoán xác suất thi đậu
│   ├── 04_knn_scratch.py        # Thuật toán k-NN viết từ đầu bằng NumPy
│   ├── 05_tree.py               # Cây quyết định & trích xuất luật NẾU–THÌ
│   ├── 06_kmeans_scratch.py     # Phân cụm k-Means viết từ đầu trên khach_hang.csv
│   ├── 07_qlearning.py          # Học tăng cường Q-Learning trên lưới 4x4
│   ├── 08_perceptron.py         # Perceptron trên bảng chân trị AND, OR, XOR
│   ├── 09_forward_backward.py   # Kiểm chứng số lan truyền tới & lan truyền ngược (2-2-1)
│   ├── 10_mlp_scratch.py        # Mạng nơ-ron 2-4-1 viết từ đầu giải bài toán XOR
│   ├── 11_moons.py              # So sánh Logistic, k-NN, Cây, MLP trên make_moons
│   ├── 12_digits.py             # MLP (64, 32) nhận dạng chữ số viết tay 8x8
│   ├── 13_conv.py               # Phép tích chập 2D bằng NumPy với bộ lọc Sobel dọc
│   └── 14_regularization.py     # Thử nghiệm quá khớp & điều chuẩn (Weight decay, Early stopping)
└── figures/                     # 15 biểu đồ trực quan hóa kết quả thực nghiệm
```

---

## 2. Hướng dẫn cài đặt và Câu lệnh thực thi

```bash
# 1. Tạo môi trường ảo và cài đặt thư viện
python -m venv .venv
# Trên Windows:
.venv\Scripts\pip install -r requirements.txt
# Trên macOS/Linux:
# .venv/bin/pip install -r requirements.txt

# 2. (Tùy chọn) Sinh lại dữ liệu CSV với seed cố định
python gen_data.py

# 3. Chạy lần lượt 14 tệp thực nghiệm từ thư mục gốc
python code/01_linreg.py
python code/02_gradient_descent.py
python code/03_logistic.py
python code/04_knn_scratch.py
python code/05_tree.py
python code/06_kmeans_scratch.py
python code/07_qlearning.py
python code/08_perceptron.py
python code/09_forward_backward.py
python code/10_mlp_scratch.py
python code/11_moons.py
python code/12_digits.py
python code/13_conv.py
python code/14_regularization.py
```

---

## 3. Tổng hợp Kết quả Thực nghiệm (Report Kết Quả)

### 3.1. Hệ chuyên gia — Suy luận tiến (Slide 10)
- **Sự kiện ban đầu:** `{"dau_hong", "ho", "met_moi", "sot"}`
- **Kết quả chạy suy luận tiến:**
  - Bước 1: Kích hoạt luật `{"sot", "ho", "dau_hong"} -> nghi_cum`
  - Bước 2: Kích hoạt luật `{"nghi_cum", "met_moi"} -> nen_nghi_ngoi`
  - Luật `{"sot", "phat_ban"} -> nghi_soi` không kích hoạt do thiếu `phat_ban`.

---

### 3.2. Học có giám sát (Supervised Learning — `01` đến `05`)

| Tệp / Mô hình | Bộ dữ liệu | Cấu hình chính | Kết quả thực thi chính |
| :--- | :--- | :--- | :--- |
| `02_gradient_descent.py` | `diem_thi.csv` | 1 đặc trưng (`gio_hoc`), `lr=0.01`, `2000` epochs | `MSE`: `30.053` → `0.652`; nghiệm `w = 0.873, b = 0.915` |
| `01_linreg.py` | `diem_thi.csv` | 2 đặc trưng (`gio_hoc`, `so_buoi_vang`), split `75/25` | Hệ số `[0.88, -0.27]`, chắn `1.6`; `RMSE = 0.71`, `R² = 0.897`; dự đoán `(6h, vắng 1) = 6.6` |
| `03_logistic.py` | `diem_thi.csv` | Dự đoán `dau` theo `gio_hoc`, split `75/25` | `Test Accuracy = 0.867`; `P(đậu)` tại `(1,2,3,4,6)h` = `(0.004, 0.023, 0.131, 0.492, 0.976)` |
| `04_knn_scratch.py` | `iris.csv` | `k-NN (k=5)` tự cài đặt bằng khoảng cách Euclid, split `70/30` | `Test Accuracy = 0.978` (`44/45` mẫu kiểm tra đúng) |
| `05_tree.py` | `iris.csv` | `DecisionTreeClassifier(max_depth=3)`, split `70/30` | `Test Accuracy = 0.933`; tự động sinh luật `rong_canh <= 0.70 -> setosa` |

![Hồi quy tuyến tính hạ gradient](./figures/01_linreg_gd.png)
![Hồi quy Logistic](./figures/03_logistic_sigmoid.png)
![k-NN trên Iris](./figures/04_knn_iris.png)
![Cây quyết định trên Iris](./figures/05_decision_tree.png)

---

### 3.3. Học không giám sát & Học tăng cường (`06` và `07`)

- **`06_kmeans_scratch.py` (`khach_hang.csv`, `k = 3`):**
  - Hội tụ sau **8 vòng lặp**, kích thước 3 cụm lần lượt là `[50, 60, 40]`, hệ số **Silhouette đạt cực đại `0.638` tại `k = 3`** (so với `0.558` ở `k = 2` và `0.520` ở `k = 4`):
    - Cụm 0 (`50` KH): Tâm `(29.0, 73.5)` — Thu nhập thấp, chi tiêu cao.
    - Cụm 1 (`60` KH): Tâm `(60.3, 49.0)` — Thu nhập và chi tiêu trung bình.
    - Cụm 2 (`40` KH): Tâm `(88.3, 24.9)` — Thu nhập cao, chi tiêu thấp.
- **`07_qlearning.py` (Lưới `4×4`, đích `(3,3)` thưởng `+10`, bẫy `(1,2)` phạt `-10`, bước đi `-1`):**
  - Sau `2000` tập huấn luyện (`α=0.5, γ=0.9, ε=0.2`), bảng chính sách hội tụ:
    ```text
    v v > v
    v v X v
    v v v v
    > > > G
    ```
  - Tác tử tự động vòng tránh ô bẫy `X = (1, 2)` và đi tới đích `G = (3, 3)` theo đường ngắn nhất 6 bước.

![Phân cụm k-Means](./figures/06_kmeans_clustering.png)
![Chính sách Q-Learning](./figures/07_qlearning_grid.png)

---

### 3.4. Mạng nơ-ron nhân tạo & Học sâu (`08` đến `14`)

- **Tính toán một nơ-ron đơn (Slide 45):** Với `x = [2, 1, 3]`, `w = [0.5, -1, 0.2]`, `b = 0.3` → `z = 0.9`, `ReLU(z) = 0.9`, `sigmoid(z) = 0.711`.
- **`08_perceptron.py`:** Học đúng tuyệt đối hai cổng tuyến tính `AND` (`w=[0.2, 0.1], b=-0.2, acc=1.00`) và `OR` (`w=[0.1, 0.1], b=0.0, acc=1.00`), nhưng chỉ đạt `acc=0.50` trên `XOR` do `XOR` không khả tách tuyến tính.
- **`09_forward_backward.py`:** Kiểm chứng mạng `2–2–1` khớp hoàn toàn với tính tay theo quy tắc chuỗi: `h = [0.646, 0.668]`, `p = 0.542`, `L = 0.21`, `dL/dW2 = [-0.147, -0.152]`, `dL/dW1 = [[-0.036, 0.025], [-0.0, 0.0]]`.
- **`10_mlp_scratch.py`:** Mạng `2–4–1` huấn luyện từ đầu giảm MSE trên `XOR` từ `0.2749` xuống `0.0006` sau `5000` epoch, dự đoán `[0.02, 0.98, 0.98, 0.03]` (đạt `100%` accuracy).
- **`11_moons.py` (So sánh mô hình trên `make_moons` phi tuyến):**
  - `Logistic`: `train = 0.854 | test = 0.908`
  - `k-NN (k=5)`: `train = 0.929 | test = 0.950`
  - `Cây (depth=4)`: `train = 0.904 | test = 0.908`
  - `MLP (16, 16)`: `train = 0.925 | test = 0.942`
- **`12_digits.py` & `13_conv.py`:**
  - `MLP (64, 32)` trên `1797` ảnh chữ số `8×8`: `Train acc = 1.0`, `Test acc = 0.976`.
  - Tích chập ảnh chữ số `3` (`8×8`) với bộ lọc Sobel dọc `3×3` sinh bản đồ đặc trưng `6×6` làm nổi bật biên dọc của nét chữ.
- **`14_regularization.py` (`MLP (100, 100)` trên `make_moons` nhiễu `0.35`):**
  - `Không điều chuẩn (alpha=0)`: `train = 0.906 | test = 0.850` (chênh lệch quá khớp `5.6%`)
  - `Weight decay L2 (alpha=1)`: `train = 0.883 | test = 0.858` (giảm quá khớp còn `2.5%`, **tăng test accuracy cao nhất**)
  - `Early stopping`: `train = 0.778 | test = 0.800`

![Perceptron trên cổng logic](./figures/09_perceptron_logic.png)
![Mạng MLP giải XOR](./figures/11_mlp_xor.png)
![So sánh ranh giới quyết định trên make_moons](./figures/12_moons_boundaries.png)
![Nhận dạng chữ số và tích chập Sobel](./figures/13_digits_and_conv.png)
![Hiệu quả điều chuẩn](./figures/14_regularization.png)

---

### 3.5. Hoạt động thực hành phân loại hoa Iris & Đánh giá mô hình (Slide 62, 79, 81–83)

Thực hiện quy trình chuẩn hóa chống rò rỉ dữ liệu (`sc = StandardScaler().fit(X_tr)`) trên tập `Iris` (`70% train / 30% test`, `stratify=y`, `random_state=42`) và kiểm tra chéo 5 phần (`5-Fold Cross-Validation`):

| Mô hình | Test Accuracy (30% = 45 mẫu) | 5-Fold CV (Mean ± Std) | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Cây quyết định (`max_depth=3`)** | `0.933` (`42/45`) | `0.960 ± 0.025` | Luật tường minh dễ đọc, ranh giới song song trục |
| **k-NN (`k=5`, có chuẩn hóa)** | `0.911` (`41/45`)* | `0.960 ± 0.025` | Không cần huấn luyện; đạt `0.978` nếu giữ nguyên thang đo gốc |
| **MLP (`hidden=(16, 8)`)** | **`0.956` (`43/45`)** | **`0.967 ± 0.030`** | Độ chính xác cao nhất; chỉ nhầm 2 mẫu `virginica` sang `versicolor` |

![Ma trận nhầm lẫn trên Iris](./figures/15_iris_evaluation_cm.png)

---

## 4. Trả lời Câu hỏi Thảo luận và Kết quả Học tập (Slide 3 & Slide 83)

### Câu 1: Khi nào nên dùng hệ chuyên gia thay vì học máy?
- Khi **tri thức miền đã rõ ràng, ổn định, phạm vi hẹp** và có thể mã hóa chính xác thành các luật `NẾU–THÌ` (ví dụ: xét duyệt quy chế học vụ, tính thuế, kiểm tra an toàn quy trình công nghiệp).
- Khi **dữ liệu gán nhãn rất khan hiếm hoặc không có sẵn**, không đủ để huấn luyện mô hình thống kê.
- Khi yêu cầu **khả năng giải thích minh bạch 100%** và kiểm soát chặt chẽ hành vi quyết định (chỉ rõ chính xác luật nào đã kích hoạt kết luận).

### Câu 2: Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?
- **Về dữ liệu:** Mạng học sâu có hàng triệu đến hàng tỷ trọng số và tự học đặc trưng trực tiếp từ dữ liệu thô (ảnh, âm thanh, văn bản). Nếu ít dữ liệu, mạng dễ học thuộc lòng nhiễu (*overfitting*), làm giảm khả năng khái quát hóa trên dữ liệu mới.
- **Về năng lực tính toán:** Quá trình huấn luyện thực hiện lặp đi lặp lại lan truyền tới và lan truyền ngược qua nhiều lớp ẩn trên hàng vạn/triệu mẫu dữ liệu, đòi hỏi khối lượng khổng lồ các phép nhân ma trận–vectơ, do đó cần phần cứng xử lý song song chuyên dụng như **GPU/TPU**.

### Câu 3: Phân biệt Hệ chuyên gia, Học máy và Học sâu (LLO15) & Kiến trúc mạng nơ-ron (LLO16)
- **Hệ chuyên gia:** Con người cung cấp luật + máy suy luận từ sự kiện → kết luận. Ít cần dữ liệu, dễ giải thích nhưng tốn công bảo trì thủ công và không xử lý tốt dữ liệu phi cấu trúc.
- **Học máy (Machine Learning):** Máy tự học tham số mô hình từ dữ liệu để cực tiểu hóa sai số (gồm học có giám sát, không giám sát, tăng cường); phù hợp với dữ liệu dạng bảng có đặc trưng rõ ràng.
- **Học sâu (Deep Learning):** Một nhánh của học máy sử dụng **mạng nơ-ron nhân tạo nhiều lớp** (*Lớp đầu vào → Nhiều lớp ẩn → Lớp đầu ra*). Mỗi nơ-ron tính tổng có trọng số $z = \sum w_i x_i + b$ rồi đi qua hàm kích hoạt phi tuyến (`ReLU`, `Sigmoid`, `Tanh`), sau đó tự động cập nhật trọng số nhờ **lan truyền ngược (quy tắc chuỗi)** và **hạ gradient**, cho phép tự trích xuất đặc trưng phân cấp từ mức thấp (cạnh, nét) đến mức cao (hình dạng, đối tượng).
