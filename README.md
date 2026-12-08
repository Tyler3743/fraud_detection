# Phát hiện Giao dịch Rửa tiền (Anti-Money Laundering) bằng Kết hợp Đặc trưng Nhân quả và Học sâu Đồ thị (Hybrid SSL EdgeSAGE+LSTM + GBDT & Late Fusion)

Dự án xây dựng hệ thống phát hiện giao dịch rửa tiền (cấp độ cạnh / giao dịch) trên bộ dữ liệu tổng hợp quy mô lớn **IBM AMLworld (`HI-Small`)** gồm **5.078.345 giao dịch**, **515.088 tài khoản** thuộc **30.470 ngân hàng**, với tỷ lệ nhãn positive chỉ **0,102%** (5.177 giao dịch rửa tiền).

Bài toán thực hiện 4 lần chạy seed để thu kết quả, thuật toán kết hợp **90 đặc trưng bảng nhân quả (`as-of`)**, **tiền huấn luyện tự giám sát trên đồ thị đa cạnh có hướng tích hợp chuỗi thời gian (`EdgeSAGE + 2-layer LSTM`)**, **GBDT được tinh chỉnh qua Successive Halving + quy tắc 1-SE**, và **Late Fusion Stacking trên không gian log-odds**, hệ thống đạt:

- **Late Fusion (`V0_lgb + V1e_lgb + V0_xgb + sage_lstm`)**: **F1-minority = 71,83 ± 0,60%** | **F1@0.5 = 69,63 ± 0,89%** | **PR-AUC = 70,83 ± 0,52%** (4 seed trên tập `test` của `HI-Small`).
- **Mô hình Hybrid đơn lẻ tốt nhất (`edge_emb_xgb`, `emb_dim=16`)**: **F1-minority = 70,57 ± 0,53%** | **PR-AUC = 70,79 ± 0,48%** | **Recall@FPR=1% = 86,94%** | **Precision@1000 = 92,48%**.
- **Mô hình bảng Nhóm 1 (`lgb` trên 90 cột nhân quả)**: **F1-minority = 69,79 ± 0,50%** | **F1@0.5 = 66,31 ± 0,33%** | **PR-AUC = 67,98 ± 0,24%** | thời gian huấn luyện ~47,3 giây trên CPU.

Kết quả này vượt qua các mô hình nền tảng mạnh của IBM trên cùng tập `HI-Small` (như `GFP + XGBoost` 64,77%, `GFP + LightGBM` 62,86%, `Multi-GIN+EU` 64,79%, `Multi-PNA+EU` 68,16%) đồng thời vẫn chạy được trên phần cứng phổ thông (`Intel Core i5-13420H` / `RTX 2050 4GB` kết hợp `Kaggle GPU T4`).

---

## Mục lục

1. [Cấu trúc thư mục](#1-cấu-trúc-thư-mục)
2. [Cài đặt & Chuẩn bị dữ liệu (Setup)](#2-cài-đặt--chuẩn-bị-dữ-liệu-setup)
3. [Cách thiết kế thuật toán & Kiến trúc hệ thống](#3-cách-thiết-kế-thuật-toán--kiến-trúc-hệ-thống)
4. [Hướng dẫn sử dụng từng nhóm mô hình](#4-hướng-dẫn-sử-dụng-từng-nhóm-mô-hình)
5. [Kết quả thực nghiệm các mô hình](#5-kết-quả-thực-nghiệm-các-mô-hình)
6. [So sánh với các bài báo nghiên cứu](#6-so-sánh-với-các-bài-báo-nghiên-cứu)
7. [Thuật toán giúp đánh bại các baseline của IBM](#7-thuật-toán-giúp-đánh-bại-các-baseline-của-ibm)
8. [Lưu ý kỹ thuật & Giới hạn hiện tại](#8-lưu-ý-kỹ-thuật--giới-hạn-hiện-tại)

---

## 1. Cấu trúc thư mục

```text
ct551_v2/
├── paths.py                    # Tự động nhận diện môi trường (Local / Kaggle) và định nghĩa đường dẫn I/O
├── temporal_split_index.py     # Chia tập train/val/test 60/20/20 theo mốc thời gian
├── feature_transaction.py      # Tạo 30 đặc trưng cấp giao dịch (log1p, chu kỳ thời gian, one-hot)
├── feature_node.py             # Tạo 60 đặc trưng as-of nhân quả cho src, dest, pair + verify chống rò rỉ
├── assemble_txn.py             # Ghép 30 + 60 = 90 đặc trưng thành txn_matrix_{train,val,test}.parquet
├── feature_edge.py             # Tạo đặc trưng cạnh đa đồ thị có hướng (bản lag-window + port numbering)
├── build_graph.py              # Xây dựng 3 đồ thị lũy tiến PyG (graphs.pt) & ánh xạ giao dịch-nút (txn_nodes.npy)
├── node_seq.py                 # Cắt train_a/train_b & dựng chuỗi 4 bucket x 90 phút cấp nút (node_seq_*.npy)
├── nodelabel.py                # Tạo nhãn cấp tài khoản AccountFraudLabel.csv
├── metrics.py                  # Các hàm đánh giá (PR-AUC, F1 tối ưu trên val, F1@0.5, Recall@FPR1%, P@1000)
│
├── train_classical.py          # Nhóm 1: Huấn luyện 5 mô hình cổ điển (lgb, xgb, rf, dt, lr) x 4 seed
├── train_gnn.py                # Nhóm 2: Huấn luyện GNN có giám sát (EdgeSAGE + 2-layer LSTM)
├── pretrain_gnn.py             # Nhóm 3 (bước 1): Tiền huấn luyện tự giám sát Link Prediction, xuất embedding
├── train_hybrid.py             # Nhóm 3 (bước 2): Huấn luyện XGBoost/LightGBM trên đặc trưng bảng + embedding SSL
├── app.py                      # Demo Streamlit + SHAP TreeExplainer + PyVis truy vết mẫu hình rửa tiền
│
├── train-gnn-lstm.ipynb        # Notebook pipeline đầy đủ trên Kaggle cho HI-Small (gồm check_emb_leak.py)
├── train-gnn-lstm-LI.ipynb     # Notebook cấu hình cho LI-Small
├── result.ipynb                # Tổng hợp kết quả và chạy Late Fusion Stacking từ thư mục scores/
├── analysis_1.ipynb, pattern_check.ipynb, check_duplicate.ipynb, gnn_check.ipynb, skew_*.ipynb
│
├── dataset_high/               # Dữ liệu HI-Small (CSV gốc + parquet/npy/graphs.pt đã xử lý)
├── dataset_small/              # Dữ liệu thô LI-Small (6.924.049 giao dịch)
├── models/                     # Trọng số đã huấn luyện (lgb joblib, xgb json, V0..V3e, baseline..no_edge)
├── scores/                     # Dự đoán xác suất val/test và embedding nút đã lưu theo từng thực nghiệm
├── figures/                    # Biểu đồ trực quan, ma trận nhầm lẫn, đường cong PR và sơ đồ 8 mẫu hình
├── results.csv, results-gnn.csv, results_lstm.csv, results-hybrid.csv, pretrain_board-v3.csv
├── tune_*.csv, variant_board*.csv, winner*.json
├── paper/ & IBM AML paper/     # Tài liệu PDF và bản markdown các công trình liên quan
└── exstraqt-main/              # Mã nguồn tham khảo bên ngoài
```

---

## 2. Cài đặt & Chuẩn bị dữ liệu (Setup)

### 2.1. Yêu cầu môi trường
- **Python**: 3.10 trở lên.
- **Phần cứng đã kiểm nghiệm**:
  - **Máy cá nhân**: `CPU Intel Core i5-13420H`, `RAM 16GB`, `GPU NVIDIA GeForce RTX 2050 (4GB VRAM)` (chạy nhóm Classical ML & Hybrid CPU).
  - **Kaggle Notebook**: `2x GPU NVIDIA Tesla T4` (`torch 2.10.0+cu128`, `torch_geometric 2.8.0.post1`) cho GNN / SSL Pretraining quy mô đầy đủ (`HID=32`).
- **Thư viện chính** (được import trong các script):
  - Xử lý dữ liệu: `numpy`, `pandas`, `pyarrow`, `joblib`, `tqdm`
  - Học máy cổ điển & XAI: `scikit-learn`, `lightgbm`, `xgboost`, `shap`
  - Học sâu đồ thị: `torch`, `torch_geometric`
  - Trực quan & Demo: `matplotlib`, `streamlit`, `pyvis`

Cài đặt nhanh toàn bộ phụ thuộc:

```bash
pip install numpy pandas pyarrow scikit-learn lightgbm xgboost joblib tqdm matplotlib streamlit pyvis shap
# Cài PyTorch theo phiên bản CUDA của máy (hoặc CPU) và PyTorch Geometric:
pip install torch torch_geometric
```

> Trên môi trường Kaggle (đã kiểm nghiệm trong notebook), `torch_geometric` chưa có sẵn nên cần chạy thêm:
> `pip install -q torch_geometric` (notebook chạy trên `torch 2.10.0+cu128`, `PyG 2.8.0.post1`, `2x GPU T4`).

### 2.2. Dữ liệu đầu vào
Tải bộ dữ liệu **IBM Transactions for Anti-Money Laundering (AMLworld)** đặt vào đúng thư mục:
- **HI-Small** (High Illicit Ratio — tập thử nghiệm chính): đặt `HI-Small_Trans.csv`, `HI-Small_accounts.csv`, `HI-Small_Patterns.txt` vào `dataset_high/`.
  - Tổng số giao dịch: `5.078.345` dòng (`5.177` giao dịch dương tính, ~`0,102%`).
  - Tổng số tài khoản trong `HI-Small_accounts.csv`: `518.573` số tài khoản duy nhất, nhưng có **8 `Account Number` bị trùng giữa các `Bank ID` khác nhau** → tương ứng `518.581` cặp khóa `(Bank ID, Account Number)` duy nhất (`515.088` nút tham gia giao dịch trên `30.470` ngân hàng).
  - Trong `HI-Small_Patterns.txt` ghi nhận `370` phi vụ rửa tiền (`attempt_id`), bao phủ `3.209` giao dịch thuộc 8 mẫu hình: `BIPARTITE` (49), `RANDOM` (41), `CYCLE` (54), `STACK` (43), `FAN-OUT` (48), `FAN-IN` (40), `SCATTER-GATHER` (44), `GATHER-SCATTER` (51). Các nhãn dương tính còn lại là giao dịch rửa tiền đơn lẻ không nằm trong file mẫu hình.
- **LI-Small** (Low Illicit Ratio — tùy chọn): đặt `LI-Small_Trans.csv` (`6.924.049` giao dịch), `LI-Small_accounts.csv`, `LI-Small_Patterns.txt` vào `dataset_small/`.

### 2.3. Cấu hình đường dẫn (`paths.py`)
[paths.py](paths.py) tự động phát hiện môi trường:
- **Trên Kaggle** (`/kaggle/working` tồn tại): tự dò `/kaggle/input/**/HI-Small_Trans.csv` làm `RAW_DIR`, ghi file trung gian ra `/kaggle/working/dataset_high`, kết quả ra `/kaggle/working/`.
- **Trên máy cá nhân**: mặc định đọc/ghi tại `dataset_high/` ở thư mục làm việc hiện tại. Có thể ghi đè bằng biến môi trường:

```powershell
# PowerShell (Windows)
$env:AML_RAW_DIR = "D:\ct551_v2\dataset_high"
$env:AML_OUT_DIR = "D:\ct551_v2\dataset_high"
```

```bash
# Bash (Linux/macOS)
export AML_RAW_DIR=/path/to/dataset_high
export AML_OUT_DIR=/path/to/dataset_high
```

---

## 3. Cách thiết kế thuật toán & Kiến trúc hệ thống

### 3.1. Sơ đồ luồng tổng thể

```mermaid
flowchart TD
    RAW["HI-Small_Trans.csv (5.078.345 giao dịch)"] --> SPLIT["temporal_split_index.py<br/>Chia 60% train / 20% val / 20% test theo Timestamp"]

    SPLIT --> TX["feature_transaction.py<br/>30 đặc trưng giao dịch"]
    SPLIT --> ASOF["feature_node.py<br/>60 đặc trưng as-of nhân quả (src, dest, pair)<br/>log1p + train-only StandardScaler + verify_asof"]
    TX --> ASM["assemble_txn.py<br/>Ma trận bảng 90 cột"]
    ASOF --> ASM

    ASM --> G1["Nhóm 1: train_classical.py<br/>LGB, XGB, RF, DT, LR (4 seeds)"]

    SPLIT --> EDGE["feature_edge.py<br/>Đặc trưng cạnh đồ thị có hướng"]
    EDGE --> GRAPH["build_graph.py<br/>3 đồ thị lũy tiến + cạnh ngược (graphs.pt)"]
    SPLIT --> SEQ["node_seq.py<br/>Cắt train_a (6h đầu) / train_b<br/>Chuỗi (515.088, 4, 8) mỗi 90 phút"]

    ASM --> G2["Nhóm 2: train_gnn.py<br/>EdgeSAGE (mean+max) + 2-layer LSTM<br/>Huấn luyện có giám sát trên train_b"]
    GRAPH --> G2
    SEQ --> G2

    GRAPH --> SSL["Nhóm 3a: pretrain_gnn.py<br/>Link Prediction tự giám sát (85/10/5)<br/>Xuất embedding h_src, h_dest"]
    SEQ --> SSL
    SSL --> GATE["check_emb_leak.py<br/>Kiểm định tỷ lệ lift holdout/test <= 20,3x"]
    GATE --> G3["Nhóm 3b: train_hybrid.py<br/>GBDT trên 90 cột + scalar/embedding SSL (train_b)"]
    ASM --> G3

    G1 --> FUSION["Late Fusion Stacking (result.ipynb)<br/>LogisticRegression trên log-odds<br/>(V0_lgb + V1e_lgb + V0_xgb + sage_lstm)"]
    G2 --> FUSION
    G3 --> FUSION
    G3 --> XAI["app.py (Streamlit)<br/>SHAP TreeExplainer + PyVis Subgraph"]
```

### 3.2. Chia tập theo thời gian & Ngăn rò rỉ dữ liệu (`Data Leakage Prevention`)
1. **Khóa định danh thực thể tổng hợp**: Thay vì dùng riêng cột `Account`, toàn bộ pipeline ghép `src = From Bank + " | " + Account` và `dest = To Bank + " | " + Account.1`, giải quyết tình trạng 8 số tài khoản bị trùng ở nhiều ngân hàng khác nhau.
2. **Sắp xếp ổn định (`mergesort`) & Chia tập nhân quả 60/20/20**:
   - Sắp xếp theo `Timestamp` kết hợp `ori_idx` (`kind="mergesort"`).
   - Chia cứng theo ranh giới thời gian `< ts1` (`60%`) và `< ts2` (`80%`), khẳng định điều kiện `max(train) < min(val)` và `max(val) < min(test)`:
     - `train`: `3.046.861` dòng (`60,00%`), `2.297` dương tính (`0,0754%`), từ `2022/09/01 00:00` đến `2022/09/06 13:35`.
     - `val`: `1.015.602` dòng (`20,00%`), `1.082` dương tính (`0,1065%`), từ `2022/09/06 13:36` đến `2022/09/08 16:11`.
     - `test`: `1.015.882` dòng (`20,00%`), `1.798` dương tính (`0,1770%`), từ `2022/09/08 16:12` đến `2022/09/18`.
3. **Phân tách `train_a` / `train_b` cho Nhóm 2 và Nhóm 3**:
   - Trong GNN/Hybrid, nếu tính đặc trưng cạnh và chuỗi nút trên toàn bộ `train` rồi huấn luyện ngay trên chính các cạnh đó, mô hình sẽ nhìn thấy chính giao dịch đích hoặc tương lai của nó.
   - `node_seq.py` (và phiên bản sliding window 6h của `feature_edge.py` trong `train-gnn-lstm.ipynb`) cắt `DELTA_H = 6` giờ đầu tiên của tập `train` (`< 2022-09-01 06:00:00`) làm **`train_a`** (`511.357` dòng, `75` dương tính) làm nguồn tính đặc trưng, và phần còn lại làm **`train_b`** (`2.535.504` dòng, `2.222` dương tính) để huấn luyện có giám sát/hybrid (lưu qua `train_b_mask.npy`). *(Ở phiên bản thử nghiệm lag-window cũ hơn trong `feature_edge.py`, `TRAIN_A_FRAC = 0.5` tương ứng `train_b = 1.523.920` dòng)*.
4. **Kiểm định rò rỉ tự động (`Leakage Verification Gates`)**:
   - `verify_asof()` trong `feature_node.py` kiểm tra toàn vẹn dòng, khớp giá trị tay và khẳng định không rò rỉ tương lai.
   - `verify()` trong `node_seq.py` hoán vị ngẫu nhiên cột tiền ở `train_b` và `val`, bắt buộc tensor `node_seq` không thay đổi bất biến.
   - `check_emb_leak.py` (trong `train-gnn-lstm.ipynb`) huấn luyện một mô hình LightGBM phụ chỉ trên embedding nút `(h_src, h_dest)` của `train_b`, so sánh tỷ lệ `lift = PR-AUC / base_rate` giữa 10% holdout cuối của `train_b` và `test`. Chỉ khi `ratio <= 20,3x` embedding mới được thông qua để tránh mô hình học vẹt cạnh quá khứ.

### 3.3. Kỹ thuật đặc trưng (Feature Engineering)

#### A. 30 đặc trưng cấp giao dịch ([feature_transaction.py](feature_transaction.py))
- **Số học & Tương tác (4)**: `amt_paid_log` (`log1p(Amount Paid)` sau đó chuẩn hóa `StandardScaler` fit **chỉ trên `train`**), `is_cross_bank`, `is_cross_currency`, `is_self_loop`.
- **Chu kỳ thời gian (4)**: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`.
- **One-hot hình thức thanh toán `pf_*` (7)**: `ACH`, `Bitcoin`, `Cash`, `Cheque`, `Credit Card`, `Reinvestment`, `Wire`.
- **One-hot loại tiền tệ `ccy_*` (15)**: `Australian Dollar`, `Bitcoin`, `Brazil Real`, `Canadian Dollar`, `Euro`, `Mexican Peso`, `Ruble`, `Rupee`, `Saudi Riyal`, `Shekel`, `Swiss Franc`, `UK Pound`, `US Dollar`, `Yen`, `Yuan`.

#### B. 60 đặc trưng `as-of` nhân quả tích lũy ([feature_node.py](feature_node.py))
Với mỗi giao dịch tại thời điểm $t$, chỉ thống kê các giao dịch **xảy ra trước đó nghiêm ngặt** (`cumsum - x`, `shift(1)`):
- **Thực thể gửi `src_` (21 cột)**:
  - Khối lượng & giá trị: `cnt`, `sum`, `mean`, `std`, `max`, `min`
  - Đa dạng đối tác & kênh: `cnt_partner`, `cnt_bank`, `cnt_curcy`
  - Tỷ lệ hành vi: `ratio_cross_bank`, `ratio_cross_curcy`, 7 tỷ lệ hình thức thanh toán `ratio_pf_*`
  - Nhịp độ thời gian: `active_time` (giây), `tx_per_day`, `first_seen` (nhị phân)
- **Thực thể nhận `dest_` (21 cột)**: cấu trúc tương đương tính theo chiều nhận (`Amount Received`).
- **Cặp giao dịch `pair_` theo hướng `(src, dest)` (18 cột)**: giống như trên nhưng bỏ 3 cột đa dạng (`cnt_partner`, `cnt_bank`, `cnt_curcy`).
- **Xử lý lệch phân phối (Skewness)**: Dữ liệu tài chính lệch phải cực mạnh (ví dụ `pair_min` có độ lệch `971,88`, `Amount Paid` là `675,24`). Toàn bộ các cột đếm, tiền và thời gian được biến đổi `log1p` rồi chuẩn hóa bằng `StandardScaler` fit duy nhất trên tập `train`, đưa độ lệch về `< 1,1`.

#### C. Đồ thị lũy tiến & Chuỗi thời gian nút ([build_graph.py](build_graph.py), [node_seq.py](node_seq.py), [feature_edge.py](feature_edge.py))
- **3 đồ thị lũy tiến không rò rỉ tương lai (`graphs.pt`)**:
  - `train`: `515.088` nút, `3.046.861` cạnh có hướng (`6.093.722` sau khi thêm cạnh ngược), `edge_attr` shape `(6093722, 19)`, `2.375` nút cô lập.
  - `val` (`train + val`): `4.062.463` cạnh có hướng → `8.124.926` cạnh (`1.192` nút cô lập).
  - `test` (`train + val + test`): `5.078.345` cạnh có hướng → `10.156.690` cạnh (`0` nút cô lập).
  - Mỗi nút lưu chỉ số `bank_code` (`30.470` ngân hàng) đi qua `nn.Embedding`. Mỗi cạnh được bổ sung cạnh ngược chiều kèm cờ nhị phân `is_reverse`.
- **Đặc trưng chuỗi nút `node_seq` (`(515088, 4, 8)`)**:
  - Mã hóa lịch sử **6 giờ gần nhất** trước điểm đánh giá, chia thành **4 bucket × 90 phút**.
  - Mỗi bucket gồm 8 đặc trưng (`out_cnt`, `out_sum`, `out_nuniq`, `in_cnt`, `in_sum`, `in_nuniq`, `ratio_cross_bank`, `ratio_cross_ccy`), áp dụng `log1p` trên 6 cột đầu + `StandardScaler` fit trên `train`.

### 3.4. Kiến trúc mô hình

1. **Nhóm 1 — Học máy cổ điển trên 90 cột (`train_classical.py`)**:
   - Huấn luyện 5 họ mô hình qua 4 seed `[0, 1, 2, 3]`: `LightGBM`, `XGBoost`, `RandomForest`, `DecisionTree`, `LogisticRegression` (chỉ áp `StandardScaler` nội bộ cho `lr`).
   - Sử dụng **Successive Halving** (256 cấu hình tại `r=0.125` → 128 tại `r=0.25` → 64 tại `r=0.5` → 32 tại `r=1.0`) → xác nhận Top-8 qua 3 seed (`tune_*_confirm.csv`) → chọn cấu hình theo **quy tắc 1-SE**.
   - `xgb` và `lgb` dùng **10% đuôi thời gian của `train`** (`ES_FRAC = 0.1`) để dừng sớm (`early_stopping_rounds`), tuyệt đối không chạm `val`.

2. **Nhóm 2 — Đồ thị có hướng + Chuỗi thời gian (`train_gnn.py`)**:
   - **Kiến trúc `Model` (`EdgeSAGE + 2-layer LSTM`)**:
     - Đầu vào nút ghép: `nn.Embedding(num_banks, emb_dim)` + đầu ra trạng thái cuối của `LSTM(8, hid, num_layers=2)` trên `node_seq` (chạy theo chunk `64.000` nút có gradient checkpointing để tiết kiệm VRAM).
     - `EdgeSAGEConv(MessagePassing)` 2 tầng với hàm tổng hợp `mean` + `max`: ở chế độ có cạnh (`use_edge=True`), thông điệp từ lân cận $j \to i$ ghép thêm `edge_attr` (`[x_j, e_{ji}]`) trước khi chiếu tuyến tính, giúp mô hình phân biệt chiều dòng tiền nhờ cờ `is_reverse` và cường độ giao dịch trên cạnh.
     - Đầu phân loại giao dịch (`MLP Head`): nhận ghép `[h_src, h_dest, x_txn]` (`2 * hid + 90` chiều) → `Linear(..., 64) → ReLU → Dropout(0.2) → Linear(64, 1)`.
   - Huấn luyện trên `train_b` với **Negative Sampling tỷ lệ 50:1** (`NEG_RATIO = 50`), `BCEWithLogitsLoss`, AMP `torch.autocast("cuda")`, `AdamW (LR=3e-3, wd=1e-4)`, chọn checkpoint theo `val/pr_auc`.
   - Hai biến thể thực nghiệm: `sage_lstm` (có `edge_attr`) và `sage_noedge_lstm` (bỏ `edge_attr` để kiểm chứng đóng góp đặc trưng cạnh).

3. **Nhóm 3 — Hybrid SSL GraphSAGE+LSTM + GBDT (`pretrain_gnn.py` & `train_hybrid.py`)**:
   - **Bước 1 (`pretrain_gnn.py`)**: Dùng chung kiến trúc `EdgeSAGE + LSTM` nhưng huấn luyện **tự giám sát hoàn toàn không dùng nhãn rửa tiền (`uses_label=False`)** theo bài toán **Link Prediction**. Tập cạnh train vô hướng hóa được chia `85%` để truyền thông điệp (`g_mp`), `10%` cạnh giám sát dương tính (`sup`), `5%` đánh giá dừng sớm (`ev`). Cạnh âm lấy mẫu tỷ lệ theo $deg(v)^{0.75}$. Đầu ra là vector embedding `h` cho mọi tài khoản trên các đồ thị `train`, `val`, `test`.
   - **Bước 2 (`train_hybrid.py`)**: Trên tập `train_b` (`2.535.504` dòng), ghép 90 đặc trưng bảng với các thông tin từ embedding `SSL` để đánh giá 5 cấp độ Ablation cho cả `LightGBM` và `XGBoost` (trong bộ model `HID=32`, các biến thể này được đặt tên tương ứng là `V0`, `V1e`, `V2e`, `V3e`, `V2n`):
     - `baseline` / `V0` (90 cột): chỉ bảng nhân quả.
     - `edge_scalar` / `V1e` (93 cột): thêm 3 đại lượng vô hướng giữa `(h_src, h_dest)` là `cosine similarity`, `L2 distance`, `dot product`.
     - `edge_emb` / `V2e` (`90 + 2 * EMB_DIM` cột = `122` với `HID=16` hoặc `154` với `HID=32`): ghép trực tiếp `[x_txn, h_src, h_dest]`.
     - `edge+scalar` / `V3e` (`90 + 2 * EMB_DIM + 3` = `125` hoặc `157` cột): ghép cả vector embedding và 3 vô hướng.
     - `no_edge` / `V2n` (`90 + 2 * EMB_DIM` cột): dùng embedding từ mô hình SSL không dùng `edge_attr` (`ssl_noedge_lstm`).

4. **Tối ưu ngưỡng & Late Fusion Stacking (`metrics.py`, `result.ipynb`)**:
   - Tìm ngưỡng tối ưu `find_best_threshold` trên đường cong Precision-Recall của tập `val`, sau đó cố định ngưỡng đó đánh giá trên `test` (không bao giờ chỉnh ngưỡng trên `test`).
   - Late Fusion huấn luyện bộ meta-learner `LogisticRegression` trên tập `val` nhận đầu vào là **log-odds** (`logit(p)`) của 4 nguồn dự đoán bổ trợ nhau ở thực nghiệm `HID=32`: `V0_lgb` (`baseline_lgb`) + `V1e_lgb` (`edge_scalar_lgb`) + `V0_xgb` (`baseline_xgb`) + `sage_lstm`.

5. **Demo giải thích mô hình XAI (`app.py`)**:
   - Nạp mô hình `models/baseline_lgb_seed0.joblib`, chỉnh ngưỡng trên `val` của `HI-Small_Trans_split_index.csv`, cho phép lọc giao dịch cảnh báo hoặc 1 trong 8 mẫu hình từ `HI-Small_Patterns.txt`, vẽ đồ thị con tương tác các giao dịch liên quan qua **PyVis**, và hiển thị **Top-10 đặc trưng đóng góp cao nhất bằng `SHAP TreeExplainer`** kèm giá trị trung bình đối chiếu trên tập `test`.

---

## 4. Hướng dẫn sử dụng từng nhóm mô hình

### 4.1. Tiền xử lý & Tạo ma trận 90 đặc trưng (bắt buộc cho mọi nhóm)

```bash
python temporal_split_index.py
python feature_transaction.py
python feature_node.py
python assemble_txn.py
```

Kết quả sinh ra `txn_matrix_{train,val,test}.parquet` (90 đặc trưng + cột nhãn `Is Laundering`).

### 4.2. Chạy Nhóm 1 — Classical ML (`lgb`, `xgb`, `rf`, `dt`, `lr`)

```bash
python train_classical.py
```

- Tự động chạy tuần tự 5 mô hình × 4 seed (`[0, 1, 2, 3]`), xuất:
  - Điểm xác suất dự đoán vào `scores/{name}_seed{s}_{val,test}.npy`
  - Mô hình đã lưu vào `models/`
  - Ma trận nhầm lẫn vào `figures/confusion_matrix_test_{name}.png`
  - Bảng điểm chi tiết theo cấu hình `metrics.py` (mặc định trong bản local là `results-LI.csv`; xem mục [Lưu ý kỹ thuật](#8-lưu-ý-kỹ-thuật--giới-hạn-hiện-tại)).

### 4.3. Chạy Nhóm 2 — End-to-End GNN (`EdgeSAGE + LSTM`)

```bash
python feature_edge.py
python build_graph.py
python node_seq.py
python train_gnn.py
```

- Sinh `graphs.pt`, `txn_nodes.npy`, `node_seq_{train,val,test}.npy`, `train_b_mask.npy`.
- `train_gnn.py` huấn luyện hai biến thể `["sage_lstm", "sage_noedge_lstm"]` qua 4 seed trên `train_b`, tự chọn mô hình tốt nhất theo `val/pr_auc` và ghi kết quả ra `variant_board-lstm.csv` / `winner-lstm.json`.

### 4.4. Chạy Nhóm 3 — Hybrid SSL GraphSAGE+LSTM + GBDT

```bash
# Bước 1: Tiền huấn luyện tự giám sát Link Prediction và xuất embedding nút
python pretrain_gnn.py

# Bước 2 (khuyến nghị, có sẵn trong train-gnn-lstm.ipynb): Kiểm tra cổng rò rỉ embedding
python check_emb_leak.py

# Bước 3: Ghép embedding SSL với 90 đặc trưng bảng và huấn luyện XGBoost / LightGBM
python train_hybrid.py
```

- Lưu ý kiểm tra đồng bộ thư mục đọc/ghi giữa `pretrain_gnn.py` (`scores/emb-ssl`), `HID` (`16` trong bản local vs `32` trong notebook), và `EMB_DIR` trong `train_hybrid.py` (`scores/emb-ssl-v3`) — chi tiết ở Mục 8.

### 4.5. Chạy trên Kaggle Notebook & Late Fusion Stacking
- Để tái lập toàn bộ quy trình 6h sliding window + `HID=32` trên GPU T4 từ đầu đến cuối, mở và chạy tuần tự các cell trong [train-gnn-lstm.ipynb](train-gnn-lstm.ipynb) (hoặc [train-gnn-lstm-LI.ipynb](train-gnn-lstm-LI.ipynb) nếu chuyển sang `LI-Small`).
- Để chạy **Late Fusion Stacking** và tổng hợp bảng so sánh toàn cục từ `scores/` đã có sẵn, mở và chạy [result.ipynb](result.ipynb).

### 4.6. Chạy ứng dụng Demo & Giải thích mô hình (XAI)

```bash
streamlit run app.py
```

- Tạo file ánh xạ tài khoản nghi vấn (tùy chọn bổ trợ phân tích nút):

```bash
python nodelabel.py
```

---

## 5. Kết quả thực nghiệm các mô hình

Tất cả các chỉ số dưới đây được tính trung bình ± độ lệch chuẩn qua **4 seed (`[0, 1, 2, 3]`)** trên tập `test` của **`HI-Small`** (`1.015.882` giao dịch, `1.798` dương tính). Ngưỡng quyết định cho `f1_minority`, `precision`, `recall` được chọn duy nhất trên tập `val` (`find_best_threshold`); `f1@0.5` đánh giá tại ngưỡng cố định `0.5`.

### 5.1. Nhóm 1 — Mô hình Học máy Cổ điển trên 90 đặc trưng nhân quả ([results.csv](results.csv))

| Mô hình | F1-minority (%) | F1@0.5 (%) | PR-AUC (%) | Precision (%) | Recall (%) | Recall@FPR1% (%) | Precision@1000 (%) | Thời gian train (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lgb` (LightGBM)** | **69,79 ± 0,50** | **66,31 ± 0,33** | **67,98 ± 0,24** | 82,74 ± 1,80 | 60,37 ± 1,29 | **86,05 ± 0,71** | 90,83 ± 0,19 | 47,3 ± 5,9 |
| **`xgb` (XGBoost)** | 68,69 ± 2,79 | 64,15 ± 5,93 | 66,38 ± 2,86 | 81,25 ± 7,51 | 59,66 ± 0,66 | 82,04 ± 2,83 | **92,20 ± 1,28** | **36,6 ± 15,7** |
| **`rf` (Random Forest)** | 65,54 ± 0,79 | 56,25 ± 0,64 | 55,79 ± 0,43 | **84,54 ± 0,70** | 53,53 ± 1,28 | 68,03 ± 1,94 | 86,10 ± 0,22 | 874,9 ± 32,3 |
| **`dt` (Decision Tree)** | 60,08 ± 0,12 | 12,33 ± 0,04 | 48,21 ± 0,10 | 82,46 ± 0,12 | 47,26 ± 0,11 | 68,66 ± 0,17 | 82,77 ± 0,10 | 164,4 ± 13,9 |
| **`lr` (Logistic Regression)** | 50,49 ± 0,00 | 51,08 ± 0,00 | 55,82 ± 0,00 | 41,66 ± 0,00 | **64,07 ± 0,00** | 81,76 ± 0,00 | 74,30 ± 0,00 | 221,1 ± 17,4 |

### 5.2. Nhóm 2 — GNN Có giám sát & Ablation kiến trúc ([results-gnn.csv](results-gnn.csv), [results_lstm.csv](results_lstm.csv))

| Mô hình / Thực nghiệm | Dữ liệu train (`train_b`) | Val F1-min (%) | Val PR-AUC (%) | Test F1-min (%) | Test F1@0.5 (%) | Test PR-AUC (%) | Test Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sage` (không LSTM) | 1.523.920 dòng | 43,04 ± 0,78 | 39,01 ± 0,76 | 47,93 ± 1,25 | — | 43,34 ± 1,28 | 42,19 ± 3,29 |
| `sage_noedge` (không LSTM, bỏ `edge_attr`) | 1.523.920 dòng | 42,91 ± 0,71 | 38,31 ± 0,50 | 48,35 ± 0,93 | — | 42,56 ± 1,49 | 42,94 ± 1,20 |
| `sage_noedge_lstm` (có LSTM, bỏ `edge_attr`) | 2.535.504 dòng | 41,04 ± 1,19 | 37,00 ± 0,94 | 46,91 ± 1,96 | 39,93 ± 2,64 | 43,07 ± 2,27 | 46,87 ± 1,28 |
| **`sage_lstm` (EdgeSAGE + 2-layer LSTM, đầy đủ)** | 2.535.504 dòng | **44,66 ± 0,62** | **40,78 ± 0,66** | **52,74 ± 1,89** | **47,90 ± 3,04** | **50,63 ± 2,33** | **49,22 ± 2,51** |

- Khi bổ sung chuỗi 90 phút qua LSTM kết hợp đặc trưng cạnh có hướng (`sage_lstm`), hiệu năng trên `test` tăng vượt trội so với `sage_noedge_lstm` (**+5,83 điểm % F1-minority** và **+7,56 điểm % PR-AUC**).
- Ở giai đoạn tiền huấn luyện tự giám sát Link Prediction ([pretrain_board-v3.csv](pretrain_board-v3.csv)), `ssl_lstm` đạt `link_ap` trung bình **0,9406** (`0,9407 / 0,9429 / 0,9383 / 0,9404` qua 4 seed) so với **0,9275** của `ssl_noedge_lstm`.

### 5.3. Nhóm 3 — Hybrid SSL GraphSAGE+LSTM + GBDT ([results-hybrid.csv](results-hybrid.csv), `emb_dim=16`, `train_b = 2.535.504` dòng)

| Biến thể | Bộ phân loại | Số cột | Test F1-min (%) | Test F1@0.5 (%) | Test PR-AUC (%) | Recall@FPR1% (%) | Precision@1000 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | LightGBM | 90 | 69,67 ± 0,39 | 65,91 ± 0,30 | 67,76 ± 0,25 | 84,57 ± 1,32 | 90,73 ± 0,13 |
| `baseline` | XGBoost | 90 | 70,46 ± 0,18 | **67,80 ± 0,49** | 68,73 ± 0,32 | 83,79 ± 1,07 | **93,25 ± 0,37** |
| `edge_scalar` | LightGBM | 93 | 69,87 ± 0,42 | 65,14 ± 1,11 | 68,74 ± 0,45 | 86,07 ± 0,64 | 91,83 ± 0,39 |
| `edge_scalar` | XGBoost | 93 | 68,86 ± 1,43 | 62,09 ± 6,40 | 67,93 ± 2,29 | 83,11 ± 2,66 | 92,58 ± 1,28 |
| `no_edge` (SSL bỏ cạnh) | LightGBM | 122 | 68,35 ± 0,83 | 63,17 ± 0,98 | 67,43 ± 0,98 | 85,50 ± 0,50 | 89,53 ± 0,59 |
| `no_edge` (SSL bỏ cạnh) | XGBoost | 122 | 69,60 ± 0,76 | 63,73 ± 3,93 | 69,26 ± 1,66 | 85,26 ± 2,74 | 91,98 ± 0,58 |
| `edge_emb` | LightGBM | 122 | 69,33 ± 0,34 | 64,54 ± 1,21 | 69,11 ± 0,49 | 86,99 ± 0,26 | 90,78 ± 0,88 |
| **`edge_emb`** | **XGBoost** | **122** | **70,57 ± 0,53** | 65,68 ± 0,85 | **70,79 ± 0,48** | 86,94 ± 0,98 | 92,48 ± 0,28 |
| `edge+scalar` | LightGBM | 125 | 69,33 ± 0,70 | 63,14 ± 2,06 | 68,89 ± 0,60 | **87,10 ± 0,68** | 91,25 ± 0,95 |
| `edge+scalar` | XGBoost | 125 | 69,67 ± 1,07 | 63,52 ± 2,86 | 70,24 ± 1,33 | 86,51 ± 2,47 | 92,70 ± 0,45 |

> **Nhận xét Ablation**: Việc nạp embedding đồ thị tự giám sát có thông tin cạnh (`edge_emb_xgb`) giúp `XGBoost` tăng **+2,06 điểm % PR-AUC** (`68,73% → 70,79%`) và **+3,15 điểm % Recall@FPR1%** (`83,79% → 86,94%`) so với `baseline_xgb`, đồng thời vượt `no_edge_xgb` (+1,53 điểm % PR-AUC), chứng minh embedding đồ thị thực sự mang lại thông tin cấu trúc đa bước mà đặc trưng `as-of` không bao quát hết.

### 5.4. Kết quả Late Fusion Stacking ([result.ipynb](result.ipynb))

Meta-learner `LogisticRegression` kết hợp log-odds từ 4 mô hình **`V0_lgb + V1e_lgb + V0_xgb + sage_lstm`** (đo trên thực nghiệm `HID=32`, khớp trên từng seed `0..3` của tập `test`):

| Seed | Test PR-AUC (%) | Test F1-minority (%) | Test F1@0.5 (%) |
| :---: | :---: | :---: | :---: |
| Seed 0 | 70,50 | 71,52 | 69,18 |
| Seed 1 | 71,04 | 72,26 | 70,16 |
| Seed 2 | 71,47 | 72,40 | 70,56 |
| Seed 3 | 70,33 | 71,15 | 68,61 |
| **Trung bình ± ĐLC** | **70,83 ± 0,52** | **71,83 ± 0,60** | **69,63 ± 0,89** |

<p align="center">
  <img src="figures/variant_bars-v3.png" alt="So sánh các biến thể Hybrid" width="48%"/>
  <img src="figures/pr_curve-v3.png" alt="Đường cong Precision-Recall" width="48%"/>
</p>
<p align="center">
  <img src="figures/confusion_matrix_test_lgb.png" alt="Ma trận nhầm lẫn LightGBM Nhóm 1" width="48%"/>
  <img src="figures/confusion_sage_lstm-v3.png" alt="Ma trận nhầm lẫn EdgeSAGE+LSTM" width="48%"/>
</p>

---

## 6. So sánh với các bài báo nghiên cứu

Bảng dưới đây đối chiếu trực tiếp với các nghiên cứu đã công bố trên **cùng tập dữ liệu IBM AMLworld `HI-Small`** (tất cả ở bài toán phân loại giao dịch / cạnh, trừ phần ghi chú riêng ở cuối bảng):

| Công trình / Tác giả | Mô hình / Phương pháp | Tỷ lệ chia (`split`) | F1-minority (%) | Ghi chú so sánh |
| :--- | :--- | :---: | :---: | :--- |
| **Altman et al. (IBM, NeurIPS 2023)** | `LightGBM` (đặc trưng thô) | 60/20/20 | 21,30 ± 0,30 | Thiếu lịch sử nhân quả thực thể |
| | `XGBoost` (đặc trưng thô) | 60/20/20 | 19,75 ± 0,89 | |
| | `GIN` / `GIN+EU` | 60/20/20 | 28,70 ± 1,13 / 47,73 ± 7,86 | GNN đơn lẻ không port/reverse |
| | `PNA` | 60/20/20 | 56,77 ± 2,41 | |
| **Ye et al. (BlazingAML)** | `Fan+Degree+Cycle+SG` | 80/20 | 46,6 | Tập trung mẫu hình đồ thị thủ công |
| **Blanuša et al. (IBM GFP, ICAIF 2024)** | `GFP + LightGBM` (batch 128 / 2048) | 60/20/20 | 62,86 ± 0,25 / 60,52 ± 0,59 | Tiền xử lý mẫu hình C++ theo batch |
| | `GFP + XGBoost` (batch 128 / 2048) | 60/20/20 | 63,23 ± 0,17 / **64,77 ± 0,47** | |
| **Egressy et al. (IBM & ETH, AAAI 2024)** | `Multi-GIN` / `Multi-GIN+EU` | 60/20/20 | 57,15 ± 4,99 / 64,79 ± 1,22 | Đa đồ thị có hướng + Ego-ID |
| | `Multi-PNA` / **`Multi-PNA+EU`** | 60/20/20 | 64,59 ± 3,60 / **68,16 ± 2,65** | Kiến trúc GNN đa bộ tổng hợp (GPU RTX 3090) |
| **Dự án này (Nhóm 1 — Bảng)** | `LightGBM` (90 cột `as-of` + `txn`) | 60/20/20 | **69,79 ± 0,50** (`66,31%` @0.5) | CPU ~47s, vượt `GFP` và `Multi-PNA+EU` |
| **Dự án này (Nhóm 3 — Hybrid)** | `edge_emb_xgb` (122 cột SSL+bảng) | 60/20/20 | **70,57 ± 0,53** (`PR-AUC 70,79%`) | Tiêm thông tin topo tự giám sát |
| **Dự án này (Late Fusion)** | **`V0_lgb + V1e_lgb + V0_xgb + sage_lstm`** | 60/20/20 | **71,83 ± 0,60** (**`69,63%` @0.5**) | **Vượt `Multi-PNA+EU` ngay cả ở ngưỡng 0.5** |
| **Lin et al. (MIT-IBM FraudGT, ICAIF 2024)** | `FraudGT` / `PE-FraudGT` / `Multi-FraudGT` | 64/19/17 | 69,68 / 76,41 / 76,13 | Graph Transformer + mã hóa vị trí (IBM AC922 + GPU V100 32GB, split 64/19/17) |
| **Tariq & Hassani (ExSTraQt, SAC 2026)** | `ExSTraQt` | 60/20/20 / 64/19/17 | 78,90 ± 0,23 / 80,89 ± 0,32 | Pipeline trích xuất đồ thị thời gian gần đây |

*Các công trình khác thiết lập bài toán (không so sánh trực tiếp số F1-minority theo cạnh trên `HI-Small`)*:
- **Di Gennaro et al. (`Amatriciana`, ICDMW 2024)**: phân loại **cấp tài khoản (node-level)** các tài khoản rửa tiền, F1 `0,7600` (Precision `0,8093`, Recall `0,7153`).
- **Lu & Wang (`GCPAL`, 2024)**: đạt F1 `0,581 ± 0,014` (40% train) và `0,658 ± 0,011` (60% train).
- **`CFDB` (`A Customer-Level Fraudulent Activity`, 2024)**: gộp giao dịch thành hồ sơ **khách hàng** trên `HI-Small`, XGBoost đạt F1 `0,20` (ROC-AUC `0,82`).

---

## 7. Thuật toán giúp đánh bại các baseline của IBM

So với các công bố nền tảng của IBM (`GFP + XGBoost` 64,77%, `Multi-GIN+EU` 64,79%, `Multi-PNA+EU` 68,16%), dự án đạt bước nhảy vọt hiệu năng mà **không cần đếm chu trình C++ đắt đỏ hay huấn luyện mạng PNA đa tầng trên cụm GPU lớn** nhờ 6 quyết định thuật toán phối hợp chặt chẽ:

1. **Tích lũy lịch sử nhân quả (`as-of`) cấp nút và cặp thay thế cho batch subgraph enumeration (`feature_node.py`)**:
   - Trong `GFP` của IBM, các đặc trưng đồ thị (fan-in, fan-out, cycle, scatter-gather) bị giới hạn trong cửa sổ các batch kích thước `128–2048` cạnh, vừa tốn chi phí dựng đồ thị C++ vừa dễ bỏ sót các mẫu hình kéo dài (`GATHER-SCATTER` có trung vị thời lượng tới `150,82 giờ`).
   - Hệ thống này giữ toàn bộ trạng thái tích lũy strictly-prior từ đầu lịch sử đến ngay trước giao dịch hiện tại (`cumsum - x`, `shift(1)`) trên cả người gửi, người nhận và cặp `(src, dest)` với chi phí $O(N \log N)$ hoàn toàn vector hóa bằng pandas/numpy.
2. **Làm sạch danh tính nút bằng khóa tổng hợp `(Bank ID, Account)`**:
   - Phát hiện `HI-Small` có 8 số tài khoản giống nhau ở các ngân hàng khác nhau (`check_duplicate.ipynb`). Dùng khóa `(Bank, Account)` loại bỏ việc gộp nhầm lịch sử hai chủ thể khác nhau.
3. **Nén độ lệch phân phối cực đoan (`log1p` + train-only `StandardScaler`)**:
   - Các cột tiền và số lượng giao dịch có độ lệch tới `675–971`. Áp dụng `log1p` đưa phân phối về gần đối xứng (`skew < 1,1`) trước khi chuẩn hóa trên `train`, giúp mô hình tuyến tính, GNN/LSTM và cây GBDT học biên quyết định sắc nét hơn hẳn dùng số liệu thô (`19,75–21,30%` ở bài báo IBM AMLworld).
4. **Tinh chỉnh siêu tham số có kỷ luật (`Successive Halving` + `1-SE rule`) & Dừng sớm tách biệt (`ES_FRAC = 0.1`)**:
   - Giảm không gian tìm kiếm 256 cấu hình qua 4 vòng và kiểm tra độ ổn định qua 3 seed theo quy tắc 1-SE để tránh chọn cấu hình may mắn trên đỉnh hẹp.
   - Dùng 10% đuôi thời gian của `train` để dừng sớm GBDT và dùng riêng `val` để hiệu chỉnh ngưỡng PR-curve (`find_best_threshold`) — nhờ vậy `Decision Tree` từ `12,33% @0.5` lên `60,08%`, còn `edge_emb_xgb` đạt `70,57%`. Đáng chú ý, ngay cả khi cố định ngưỡng `0.5` (không cần tinh chỉnh ngưỡng), **Late Fusion vẫn đạt `69,63%`**, cao hơn `GFP + XGBoost` (`64,77%`) và `Multi-PNA+EU` (`68,16%`).
5. **Dùng GNN tự giám sát (`EdgeSAGE + LSTM`) làm bộ trích xuất đặc trưng topo thay cho phân loại đầu-cuối thuần túy**:
   - Dưới tỷ lệ dương tính `0,1%`, `EdgeSAGE + LSTM` phân loại trực tiếp chỉ đạt `52,74% F1` (vì MLP đầu cuối khó cân bằng biên xác suất cực lệch). Nhưng khi chuyển sang **tiền huấn luyện Link Prediction tự giám sát** (`link_ap ~ 0,9406`) qua đồ thị đa cạnh có cờ đảo chiều `is_reverse` kết hợp `LSTM` 4 bước × 90 phút và qua cổng kiểm tra rò rỉ `check_emb_leak.py`, embedding học được bổ sung trực tiếp ngữ cảnh đa bước (`2-hop`) cho `XGBoost` (`PR-AUC` tăng `+2,06 điểm %`).
6. **Late Fusion Stacking trên không gian Log-Odds**:
   - Thay vì trung bình cộng xác suất (dễ bị chi phối bởi mô hình lệch hiệu chuẩn), meta-learner `LogisticRegression` kết hợp **log-odds** của 4 nguồn dự đoán bổ trợ nhau (`V0_lgb`, `V1e_lgb`, `V0_xgb`, `sage_lstm`), khai thác đồng thời khả năng chia nhánh sắc bén trên 90 cột nhân quả của GBDT và tín hiệu bất thường cấu trúc-thời gian của mạng đồ thị `EdgeSAGE+LSTM`, đẩy **F1-minority lên `71,83 ± 0,60%`**.

---

## 8. Lưu ý kỹ thuật & Giới hạn hiện tại

Khi chạy trực tiếp các file `.py` ở thư mục gốc trên máy cá nhân (tách khỏi notebook Kaggle [train-gnn-lstm.ipynb](train-gnn-lstm.ipynb)), cần lưu ý các điểm khác biệt cấu hình đã ghi nhận trong mã nguồn:

1. **`temporal_split_index.py` mặc định trỏ tới `LI-Small`**: Dòng đọc/ghi trong [temporal_split_index.py](temporal_split_index.py) hiện ghi cứng `dataset_high/LI-Small_Trans.csv` thay vì nhập `TRANS_CSV, SPLIT_CSV` từ [paths.py](paths.py). Khi chạy cho `HI-Small`, hãy cập nhật đường dẫn sang `HI-Small_Trans.csv` hoặc dùng cell tương ứng trong [train-gnn-lstm.ipynb](train-gnn-lstm.ipynb).
2. **Hai phiên bản `feature_edge.py` vs `node_seq.py`**: File [feature_edge.py](feature_edge.py) ở thư mục gốc đã được tái cấu trúc sang bản cửa sổ trễ kèm đánh số cổng đa đồ thị có hướng (`WINDOWS` + `port_out`/`port_in`), trong khi [node_seq.py](node_seq.py) đang `from feature_edge import DELTA_H` (hằng số `DELTA_H = 6` của phiên bản cửa sổ trượt 6 giờ tạo nên `edge_attr` 19 chiều trong `dataset_high/graphs.pt` từ [train-gnn-lstm.ipynb](train-gnn-lstm.ipynb)). Nếu chạy `node_seq.py` độc lập với `feature_edge.py` hiện tại ở thư mục gốc, cần đặt `DELTA_H = 6` trực tiếp hoặc chạy theo notebook [train-gnn-lstm.ipynb](train-gnn-lstm.ipynb).
3. **Đường dẫn ghi log trong `metrics.py`**: Bản [metrics.py](metrics.py) ở thư mục gốc mặc định `RESULTS_PATH = "results-LI.csv"` và mở ghi với `mode="w"` (ghi đè từng lần gọi), khác với phiên bản trong notebook Kaggle (`paths.RESULTS_CSV` và `mode="a"`).
4. **Cấu hình `HID` và thư mục Embedding giữa local và Kaggle**: [train_gnn.py](train_gnn.py) ở thư mục gốc đặt `HID = 16` để vừa VRAM máy cá nhân, trong khi thực nghiệm cho Late Fusion (`V0..V3e`, `sage_lstm`) dùng `HID = 32` trong notebook Kaggle. Ngoài ra [pretrain_gnn.py](pretrain_gnn.py) lưu embedding vào `scores/emb-ssl` còn [train_hybrid.py](train_hybrid.py) đọc từ `scores/emb-ssl-v3` (các kết quả đã xuất sẵn trên repo nằm trong `scores/emb-16/` và `scores/emb-lstm-32/`).
5. **Phạm vi thực nghiệm**: Toàn bộ bảng kết quả đã báo cáo trong repository thuộc bộ **`HI-Small`**. Bộ `LI-Small` đã có dữ liệu thô và notebook cấu hình riêng ([train-gnn-lstm-LI.ipynb](train-gnn-lstm-LI.ipynb)), chưa có file tổng hợp kết quả tương ứng trong thư mục gốc.
