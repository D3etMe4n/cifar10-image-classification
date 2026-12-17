# Báo cáo Thực nghiệm: Image Classification with CIFAR-10

- **Sinh viên thực hiện**: `<Họ và tên sinh viên>`
- **Mã số sinh viên / Lớp**: `<MSSV — Lớp>`
- **Ngày nộp**: `<DD/MM/2026>` (Hạn nộp: `20/12/2026`)
- **Mã nguồn & Notebook**: `notebooks/CIFAR10_Assignment.ipynb` · `src/cifar10_lab/`

---

## 1. Giới thiệu bài toán & Mục tiêu

Bài toán tập trung vào **phân loại ảnh đa lớp (multi-class image classification)** trên bộ dữ liệu chuẩn **CIFAR-10**, gồm các ảnh màu `32 × 32` RGB thuộc **10 lớp đối tượng độc quyền** (`0..9`). Với mỗi ảnh đầu vào $x$, mô hình học sâu xuất ra **10 logits thô** và nhãn dự đoán được xác định bằng $\hat{y} = \arg\max_{c \in \{0..9\}} z_c$.

**Mục tiêu thực nghiệm**:
1. Xây dựng quy trình dữ liệu phân tầng chống rò rỉ (`45,000` Train / `5,000` Validation / `10,000` Test, `seed = 42`), phân tích khám phá dữ liệu (EDA) và thiết kế pipeline tiền xử lý hợp lý.
2. Triển khai, huấn luyện từ đầu hoặc tinh chỉnh **3 mô hình bắt buộc** trên cùng bộ chia dữ liệu và ngân sách 25 epochs tương đương:
   - **Model 01 — Custom CNN (`custom_cnn`)**: Mạng CNN tự thiết kế từ các lớp PyTorch cơ bản, huấn luyện từ đầu.
   - **Model 02 — ResNet18 Scratch (`resnet18_scratch`)**: Kiến trúc `ResNet18` (`weights=None`), huấn luyện từ đầu.
   - **Model 03 — ResNet18 Pretrained Fine-tune (`resnet18_finetune`)**: Cùng kiến trúc `ResNet18` (`ResNet18_Weights.IMAGENET1K_V1`), tinh chỉnh 2 giai đoạn (đóng băng backbone 3 epochs + mở băng toàn bộ backbone 22 epochs).
3. Đánh giá công bằng trên tập Test giữ kín theo đầy đủ 10 tiêu chí, so sánh 3 cặp mô hình trọng tâm (§4.4), phân tích lỗi (§7.2) và trả lời 10 câu hỏi thảo luận (§8).

---

## 2. Dữ liệu, EDA & Phương pháp tiền xử lý

### 2.1. Đặc tả dữ liệu & Phân chia chống rò rỉ (§3.1)

Dữ liệu nguồn được tải từ HuggingFace [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10) (`50,000` ảnh train gốc, `10,000` ảnh test gốc) và lưu trữ dưới dạng Parquet xử lý bằng Polars. Bảng 10 lớp theo thứ tự ID `0..9`:

| ID | Nhãn EN | Nhãn VI | ID | Nhãn EN | Nhãn VI |
| :-: | :--- | :--- | :-: | :--- | :--- |
| 0 | `airplane` | máy bay | 5 | `dog` | chó |
| 1 | `automobile` | ô tô | 6 | `frog` | ếch |
| 2 | `bird` | chim | 7 | `horse` | ngựa |
| 3 | `cat` | mèo | 8 | `ship` | tàu thủy |
| 4 | `deer` | hươu | 9 | `truck` | xe tải |

Quy tắc chia tập cố định (`seed = 42`, lưu manifest `data/splits/cifar10_split_seed42.parquet`):
- **Train (`45,000` ảnh — `4,500`/lớp)**: Tách phân tầng từ 50,000 ảnh gốc; dùng cập nhật trọng số.
- **Validation (`5,000` ảnh — `500`/lớp)**: Tách phân tầng từ 50,000 ảnh gốc; dùng chọn siêu tham số và `best_weights.pt`.
- **Test (`10,000` ảnh — `1,000`/lớp)**: Giữ nguyên hoàn toàn tập test gốc, tuyệt đối không dùng để chọn checkpoint hay tinh chỉnh.

### 2.2. Kết quả EDA & Trực quan hóa (§3.2)

- Kiểm tra thống kê ảnh thô trên `1,000` ảnh mẫu cho thấy toàn bộ ảnh có kích thước `32 × 32`, `3` kênh RGB, kiểu dữ liệu `uint8`, dải giá trị pixel `[0, 255]`, `mean_rgb = [0.4910, 0.4809, 0.4422]`, `std_rgb = [0.2467, 0.2442, 0.2619]`, cân bằng tuyệt đối `10.00%` mỗi lớp trên cả 3 tập Train / Validation / Test.
- Nhìn trực quan cho thấy độ phân giải `32 × 32` khiến ranh giới chi tiết mờ và dễ tạo nhầm lẫn ở các cặp gần về hình dáng hoặc bối cảnh nền như `cat` ↔ `dog`, `deer` ↔ `horse`, `automobile` ↔ `truck`, `airplane` ↔ `bird`/`ship`.

![Lưới ảnh mẫu 10 lớp CIFAR-10](../results/eda_sample_grid.png)

![Phân bố nhãn trên Train, Validation và Test](../results/eda_class_distribution.png)

### 2.3. Pipeline Tiền xử lý & Tăng cường dữ liệu (Transforms)

Data augmentation ngẫu nhiên **chỉ áp dụng trên tập Train**; tập Validation và Test chỉ dùng phép biến đổi tất định (deterministic):

| Phép biến đổi | Tập áp dụng | Mục đích & Lý do thiết kế |
| :--- | :--- | :--- |
| `Resize((96, 96))` | Train, Val, Test | Phóng đồng đều kích thước ảnh lên `96 × 96` cho cả 3 mô hình nhằm phù hợp với các tầng downsampling sâu của ResNet18. *(Lưu ý: phóng to ảnh không tạo thêm chi tiết mới).* |
| `RandomCrop(96, padding=12, padding_mode='reflect')` | Chỉ Train | Tạo dịch chuyển vị trí nhẹ với viền phản chiếu tự nhiên, giúp tăng tính bất biến tịnh tiến mà không tạo viền đen nhân tạo. |
| `RandomHorizontalFlip(p=0.5)` | Chỉ Train | Lật ngang ngẫu nhiên để nhân đôi đa dạng góc nhìn trái/phải mà vẫn giữ nguyên nhãn lớp. |
| `ColorJitter(0.15, 0.15, 0.15)` | Chỉ Train | Biến thiên nhẹ độ sáng, độ tương phản và bão hòa màu nhằm giảm phụ thuộc vào điều kiện ánh sáng nền. |
| `ToTensor()` | Train, Val, Test | Chuyển ảnh `uint8 [0, 255]` (`H×W×C`) thành tensor `float32 [0.0, 1.0]` (`C×H×W`). |
| `Normalize(IMAGENET_MEAN, IMAGENET_STD)` | Train, Val, Test | Chuẩn hóa 3 kênh RGB theo `(0.485, 0.456, 0.406)` và `(0.229, 0.224, 0.225)` đồng nhất cho cả 3 mô hình để so sánh công bằng và tương thích trực tiếp với pretrained ResNet18. |

---

## 3. Kiến trúc & Phương pháp huấn luyện 3 mô hình

### 3.1. Mô hình 01 — `CustomCIFAR10CNN` (Train from Scratch, `1,207,402` tham số)

Được thiết kế hoàn toàn từ các lớp PyTorch cơ bản (`Conv2d`, `BatchNorm2d`, `ReLU`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Dropout`, `Linear`), không dùng backbone dựng sẵn hay trọng số pretrained. Mỗi stage gồm 2 lớp `Conv2d(3×3, padding=1, bias=False) -> BatchNorm2d -> ReLU` + `MaxPool2d(2, 2)`, mở rộng vùng tiếp nhận hiệu dụng thành `5×5` với chi phí tham số tiết kiệm và dùng `AdaptiveAvgPool2d((1, 1))` trước head phân loại để hạn chế overfitting:

| Tầng / Khối | Cấu trúc chính | Output Shape (`96×96` đầu vào) | Số tham số |
| :--- | :--- | :--- | :---: |
| `stage1` | `Conv(3→32)→BN→ReLU ×2 + MaxPool(2)` | `(B, 32, 48, 48)` | `10,208` |
| `stage2` | `Conv(32→64)→BN→ReLU ×2 + MaxPool(2)` | `(B, 64, 24, 24)` | `55,552` |
| `stage3` | `Conv(64→128)→BN→ReLU ×2 + MaxPool(2)` | `(B, 128, 12, 12)` | `221,696` |
| `stage4` | `Conv(128→256)→BN→ReLU ×2 + MaxPool(2)` | `(B, 256, 6, 6)` | `885,760` |
| `pool` | `AdaptiveAvgPool2d((1, 1))` | `(B, 256, 1, 1)` | `0` |
| `classifier` | `Flatten→Dropout(0.3)→Linear(256,128)→ReLU→Dropout(0.2)→Linear(128,10)` | `(B, 10)` | `34,186` |
| **Tổng cộng** | **Kaiming Normal init (`fan_out`, `relu`)** | **10 raw logits** | **`1,207,402`** |

### 3.2. Mô hình 02 — `ResNet18` (Train from Scratch, `11,181,642` tham số)

Sử dụng `torchvision.models.resnet18(weights=None)` với lớp cuối `fc = nn.Linear(512, 10)`. Khác biệt cốt lõi so với CNN tuần tự là **Residual Block** với **Skip Connection** thực hiện $y = \mathcal{F}(x) + x$: đường tắt bảo toàn tín hiệu nguyên bản khi đi thẳng và giúp gradient truyền ngược ổn định xuyên qua 18 tầng, khắc phục hiện tượng suy thoái (degradation) và triệt tiêu gradient. So với Mô hình 01, ResNet18 có số tham số gấp **~9.26 lần** (`11,181,642` vs `1,207,402`).

### 3.3. Mô hình 03 — `ResNet18` (Pretrained + Two-Stage Fine-tuning, `11,181,642` tham số)

Giữ **nguyên kiến trúc 100%** như Mô hình 02 (`backbone`: `11,176,512` tham số; `head fc`: `5,130` tham số), chỉ thay khởi tạo bằng `ResNet18_Weights.IMAGENET1K_V1`. Tuân thủ bắt buộc cập nhật toàn bộ backbone (không chỉ train head) bằng chiến lược **2 giai đoạn (25 epochs)**:
- **Giai đoạn 1 (`freeze_head_warmup`, 3 epochs)**: Đóng băng backbone, chỉ train `fc` với `head_lr = 1e-3` để ổn định lớp phân loại mới, tránh gradient lớn từ head ngẫu nhiên làm nhiễu đặc trưng tốt của ImageNet.
- **Giai đoạn 2 (`full_finetune`, 22 epochs)**: Mở băng toàn bộ backbone với **differential learning rate**: `backbone_lr = 1e-4` (điều chỉnh tinh tế bộ lọc tổng quát) và `head_lr = 3e-4`.

### 3.4. Cấu hình huấn luyện & Môi trường phần cứng

| Tham số | Giá trị áp dụng (`configs/full.yaml`) |
| :--- | :--- |
| Hàm mất mát | `nn.CrossEntropyLoss()` trực tiếp trên 10 logits thô (không Softmax trước loss) |
| Optimizer & Weight Decay | `AdamW`, `weight_decay = 1e-4` |
| LR Scheduler | `CosineAnnealingLR` cho từng giai đoạn |
| Batch size & Input size | `batch_size = 64`, kích thước đầu vào `96 × 96` RGB |
| Tổng ngân sách Epochs | `25` epochs tương đương cho cả 3 mô hình (`3 + 22` với Mô hình 03) |
| Chọn Checkpoint tốt nhất | Cao nhất theo `val_acc`; hòa thì chọn `val_loss` thấp hơn (lưu weights-only `best_weights.pt`) |
| Quy tắc tính metric | Cộng dồn theo tổng số mẫu (weighted theo batch size) |
| Phần cứng & Phần mềm | Google Colab `NVIDIA Tesla T4` (`14.56 GiB` VRAM, `CUDA 13.0`), `8` CPU threads, `50.99 GiB` RAM, `Linux-6.6.159+`, `Python 3.13.18`, `PyTorch 2.14.1+cu130`, `Polars 1.35.2`, AMP FP16, `seed=42` |

---

## 4. Kết quả thực nghiệm

### 4.1. Bảng tổng hợp kết quả theo 10 tiêu chí bắt buộc (§6.3)

| Tiêu chí | Model 01: `custom_cnn` | Model 02: `resnet18_scratch` | Model 03: `resnet18_finetune` |
| :--- | :---: | :---: | :---: |
| **Model identifier** | `custom_cnn` | `resnet18_scratch` | `resnet18_finetune` |
| **Best validation Accuracy** | `89.90%` | `91.38%` | **`95.86%`** |
| **Test Accuracy** | `89.55%` | `91.06%` | **`95.37%`** |
| **Test Macro Precision** | `89.49%` | `91.04%` | **`95.36%`** |
| **Test Macro Recall** | `89.55%` | `91.06%` | **`95.37%`** |
| **Test Macro F1-score** | `89.49%` | `91.04%` | **`95.36%`** |
| **Tổng số parameters** | `1,207,402` | `11,181,642` | `11,181,642` |
| **Trainable parameters** | `1,207,402` | `11,181,642` | `11,181,642` |
| **Training time (phút)** | `10.93` | `9.44` | **`9.29`** |
| **Best epoch** | `23` | `25` | `23` |
| **Model size (MB)** | **`4.63`** | `42.73` | `42.73` |

### 4.2. Đường cong học tập & Ma trận nhầm lẫn

![Đường cong huấn luyện và kiểm định của 3 mô hình](../results/learning_curves.png)

![Ma trận nhầm lẫn trên tập Test của 3 mô hình](../results/confusion_matrices.png)

- **Nhận xét chi tiết theo từng lớp (`per_class_report_<model>.csv`)**:
  - Trên mô hình tốt nhất **`resnet18_finetune`**, 6/10 lớp vượt mốc `96%` F1-score gồm: `ship` (**97.65%**), `frog` (**97.36%**), `automobile` (**97.17%**), `truck` (**96.56%**), `horse` (**96.54%**) và `airplane` (**96.29%**).
  - Hai lớp khó nhất trên cả 3 mô hình là **`cat`** (`79.18%` -> `80.87%` -> `89.95%` F1) và **`dog`** (`84.58%` -> `84.87%` -> `91.63%` F1). Trong khi đó, lớp `bird` được hưởng lợi rõ rệt từ trọng số ImageNet khi tăng từ `84.49%` (`Custom CNN`) và `88.13%` (`ResNet18 Scratch`) lên **`95.24%` F1** (`ResNet18 Fine-tune`).

---

## 5. So sánh & Phân tích chuyên sâu (§4.4)

1. **Cặp 01 vs 02 (`custom_cnn` vs `resnet18_scratch` — Ảnh hưởng của kiến trúc khi cùng train from scratch)**:
   - Cùng khởi tạo ngẫu nhiên và huấn luyện 25 epochs, `ResNet18 Scratch` vượt `Custom CNN` **`+1.51%` Test Accuracy** (`91.06%` vs `89.55%`) và **`+1.55%` Macro F1** (`91.04%` vs `89.49%`). Kết nối dư (Skip Connection) giúp mạng 18 tầng trích xuất đặc trưng sâu hiệu quả hơn (đặc biệt ở `bird` `+3.64%` F1 và `horse` `+2.65%` F1), với chi phí dung lượng gấp `9.26×` (`42.73 MB` vs `4.63 MB`). Trên Tesla T4 (FP16), `ResNet18 Scratch` huấn luyện nhanh hơn `1.49` phút (`9.44` vs `10.93 phút`) do stem `7×7 stride 2 + MaxPool` giảm kích thước không gian xuống `24×24` ngay đầu mạng, trong khi `Custom CNN` thực hiện 2 lớp `Conv 3×3` đầy đủ ở `96×96` và `48×48`.
2. **Cặp 02 vs 03 (`resnet18_scratch` vs `resnet18_finetune` — Lợi ích của Pretrained Weights trên cùng kiến trúc)**:
   - Trên **cùng một kiến trúc** (`11,181,642` tham số, `42.73 MB`), khởi tạo từ `IMAGENET1K_V1` kết hợp two-stage fine-tuning (`3 + 22` epochs) giúp `resnet18_finetune` tăng **`+4.31%` Test Accuracy** (`95.37%` vs `91.06%`) và **`+4.32%` Macro F1** (`95.36%` vs `91.04%`), giảm Train–Val gap từ `5.78%` xuống `3.94%`, đồng thời hoàn thành nhanh hơn `0.14` phút (`9.29` vs `9.44 phút`).
3. **Cặp 01 vs 03 (`custom_cnn` vs `resnet18_finetune` — Đánh đổi Chất lượng vs Chi phí)**:
   - `resnet18_finetune` nâng chất lượng toàn diện **`+5.82%` Test Accuracy** và **`+5.87%` Macro F1** (cắt giảm hơn một nửa số lỗi Test từ `1,045` xuống `463` mẫu), đổi lại kích thước trọng số và số tham số lớn gấp **`9.26×`** (`42.73 MB` vs `4.63 MB`).

---

## 6. Phân tích lỗi & Đề xuất cải thiện (§7.2)

*(Phân tích lỗi được thực hiện độc lập sau khi đã chốt mô hình, tuyệt đối không dùng để chỉnh lại mô hình trên Test.)*

Trên `10,000` ảnh Test, mô hình tốt nhất `resnet18_finetune` chỉ còn **463 ảnh sai**. Bảng top cặp nhầm lẫn trích xuất từ `results/top_confused_pairs_resnet18_finetune.csv`:

| Nhãn thật (`true_class`) | Nhãn dự đoán (`pred_class`) | Số mẫu sai | Tỷ lệ lỗi trên lớp thật (%) |
| :--- | :--- | :---: | :---: |
| `cat` (mèo) | `dog` (chó) | `61` | `6.10%` |
| `dog` (chó) | `cat` (mèo) | `51` | `5.10%` |
| `truck` (xe tải) | `automobile` (ô tô) | `32` | `3.20%` |
| `automobile` (ô tô) | `truck` (xe tải) | `15` | `1.50%` |
| `cat` (mèo) | `frog` (ếch) | `15` | `1.50%` |

![Tối thiểu 20 ảnh Test bị phân loại sai bởi mô hình tốt nhất](../results/misclassified_best_model.png)

- **Phân tích các mẫu sai tiêu biểu**:
  1. **Nhóm `cat` ↔ `dog` (`112/463 = 24.2%` tổng số lỗi)**: Ảnh chụp cận mặt hoặc ảnh ít sắc màu/mờ nét (`sample_idx=7099`, `5229`, `5426`) làm mờ ranh giới đặc trưng tai và mõm ở kích thước gốc `32 × 32`.
  2. **Nhóm `truck` ↔ `automobile` (`47` lỗi)**: Xe bán tải/cứu thương hoặc chụp góc chính diện, rơ-moóc che mất phần thùng xe (`sample_idx=3450`, `1727`, `3560`).
  3. **Ngữ cảnh nền & Nhiễu nhãn gốc**: `sample_idx=2511` là thuyền đặt trên rơ-moóc bánh xe trên đường nhựa nên bị đoán thành `automobile` (`p=1.00`); `sample_idx=1495` (chim sải cánh nền trời xanh) và `5548` (thuyền buồm ngược sáng) bị đoán là `airplane`; `sample_idx=7107` (vẹt xanh chụp cận mờ) bị đoán là `frog`; đáng chú ý `sample_idx=2405` mang nhãn thật `cat` nhưng ảnh thực chất là con ếch xanh (nhiễu nhãn gốc CIFAR-10).
- **Đề xuất cải thiện trong tương lai**:
  - Áp dụng tăng cường dữ liệu nâng cao (`RandAugment`, `MixUp` / `CutMix`, `RandomErasing`) và `Label Smoothing = 0.1` để giảm tự tin sai (`p=0.99–1.00`).
  - Thử nghiệm stem ResNet tùy biến cho ảnh nhỏ (`Conv 3×3 stride 1`, bỏ `MaxPool` đầu) hoặc kiến trúc hiện đại hơn như `ConvNeXt-Tiny` / `WideResNet`.
  - Áp dụng `Test-Time Augmentation (TTA)` (lấy trung bình logits ảnh gốc và ảnh lật ngang) hoặc `Model EMA`.

---

## 7. Trả lời 10 câu hỏi thảo luận (§8)

1. **Tại sao CNN phù hợp với xử lý ảnh? Convolution và Pooling có vai trò gì?**
   Ảnh có cấu trúc lưới 2D/3D với tương quan không gian cục bộ cao; CNN khai thác kết nối cục bộ, chia sẻ trọng số và tính đẳng biến tịnh tiến nên giữ nguyên cấu trúc hình học với số tham số gọn nhẹ hơn nhiều so với MLP thuần. Trong đó, **Convolution** dùng bộ lọc khả học để trích xuất đặc trưng phân cấp từ cạnh/kết cấu đến ngữ nghĩa vật thể; **Pooling** (`MaxPool2d`, `AdaptiveAvgPool2d`) giảm kích thước không gian, mở rộng trường tiếp nhận, giảm chi phí tính toán và tạo tính bất biến cục bộ trước dịch chuyển nhỏ.

2. **Tại sao dùng CrossEntropyLoss? Vì sao không cần Softmax trước loss?**
   `CrossEntropyLoss` đo độ sai lệch phân phối xác suất cho bài toán phân loại đơn nhãn đa lớp ($-\log p_{y_{\text{true}}}$) và tạo gradient tỷ lệ với sai số dự đoán (`p - y`). Trong PyTorch, `nn.CrossEntropyLoss` tích hợp sẵn `LogSoftmax + NLLLoss` bằng Log-Sum-Exp trên raw logits nên vừa ổn định số học vừa tránh áp dụng Softmax hai lần làm sai lệch gradient.

3. **Tại sao phải tách Train, Validation và Test?**
   **Train** (`45,000`) dùng để tối ưu trọng số; **Validation** (`5,000`) dùng để theo dõi quá trình hội tụ, chỉnh siêu tham số và chọn `best_weights.pt`; **Test** (`10,000`) phải tách biệt hoàn toàn để ước lượng khách quan khả năng tổng quát hóa trên dữ liệu mới, ngăn chặn rò rỉ dữ liệu và đánh giá lạc quan giả tạo.

4. **Skip Connection trong ResNet hoạt động như thế nào?**
   Khối Residual tính $y = \mathcal{F}(x) + x$, cộng trực tiếp đầu vào $x$ vào phần dư $\mathcal{F}(x)$. Khi lan truyền ngược, gradient có nhánh truyền thẳng $+1$ không đi qua chuỗi trọng số phức tạp nên giảm suy biến gradient và giải quyết hiệu quả vấn đề suy thoái ở mạng sâu.

5. **Training from Scratch khác Fine-tuning ra sao?**
   **Training from Scratch** khởi tạo trọng số ngẫu nhiên và học toàn bộ bộ lọc từ đầu trên `45,000` ảnh CIFAR-10; **Fine-tuning** khởi tạo từ trọng số pretrained ImageNet-1K và tinh chỉnh theo 2 giai đoạn (`freeze` head warmup `head_lr=1e-3`, rồi `unfreeze` toàn mạng với `backbone_lr=1e-4` nhỏ hơn `head_lr=3e-4`) để vừa tận dụng tri thức thị giác tổng quát vừa thích nghi miền CIFAR-10.

6. **Pretrained weights có giúp hội tụ nhanh hơn không? Dẫn chứng từ thực nghiệm.**
   **Có, rất rõ rệt.** Ngay ở **Epoch 1** khi chỉ train head, `ResNet18 Fine-tune` đã đạt **`74.52%` Val Acc** (`val_loss=0.7483`), vượt xa **`59.44%`** của `ResNet18 Scratch` (`val_loss=1.1200`) và **`47.34%`** của `Custom CNN` (`val_loss=1.4426`). Tại mốc mở băng backbone ở **Epoch 4** trên `results/learning_curves.png`, `Val Acc` nhảy vọt từ `76.14%` lên **`91.20%` (`+15.06%`)** và `Val Loss` rơi từ `0.7051` xuống `0.2534` — chỉ sau 4 epochs đã tiệm cận đỉnh 25 epochs của `ResNet18 Scratch` (`91.38%`), rồi đạt đỉnh **`95.86%`** tại Epoch 23.

7. **Mô hình nào tốt nhất về Accuracy và Macro F1? Có đánh đổi về chi phí không?**
   Mô hình tốt nhất là **`resnet18_finetune`** với **`95.37%` Test Accuracy** và **`95.36%` Macro F1-score**. Có sự đánh đổi rõ rệt về dung lượng: `ResNet18` (`11.18M` tham số, `42.73 MB`) lớn gấp **9.26 lần** `Custom CNN` (`1.21M` tham số, `4.63 MB`). Tuy nhiên trên GPU Tesla T4, `ResNet18 Fine-tune` hoàn thành trong **`9.29 phút`**, nhanh hơn `Custom CNN` (`10.93 phút`) và `ResNet18 Scratch` (`9.44 phút`) nhờ stem `stride=2` giảm chiều sớm và 3 epoch đầu đóng băng backbone; ngoài bước tải trọng số pretrained (~`44.7 MB`), mô hình không tốn thêm chi phí suy luận so với `ResNet18 Scratch`.

8. **Mô hình nào có dấu hiệu overfitting hoặc underfitting? Dựa trên biểu đồ nào?**
   Quan sát trực tiếp trên biểu đồ `results/learning_curves.png`: **`ResNet18 Scratch` có dấu hiệu overfitting rõ nhất** khi khoảng cách `Train Acc - Val Acc` cuối epoch 25 lên tới **`5.78%`** (`97.16%` vs `91.38%`) và `Val Loss` chững lại quanh `0.313–0.328` trong 10 epoch cuối dù `Train Loss` giảm xuống `0.0808`. **`ResNet18 Fine-tune`** có độ chênh nhẹ **`3.94%`** (`99.74%` vs `95.80%`) nhưng `Val Loss` giảm đều ổn định tới `0.1677`. **`Custom CNN`** có độ chênh thấp nhất **`2.90%`** (`92.54%` vs `89.64%`, `Val Loss 0.3066`), không bị underfitting nặng song đạt trần thấp hơn (`89.55%`) do giới hạn `1.21M` tham số.

9. **Những lớp nào hay bị nhầm lẫn? Nguyên nhân có thể là gì?**
   Dựa vào `results/confusion_matrices.png`, `top_confused_pairs` và `results/misclassified_best_model.png`, các cặp nhầm lẫn nhiều nhất trên mô hình tốt nhất là **`cat → dog` (`61`)**, **`dog → cat` (`51`)**, **`truck → automobile` (`32`)**, **`automobile → truck` (`15`)**, và **`cat → frog` (`15`)**. Nguyên nhân chính do độ phân giải gốc `32 × 32` làm mờ chi tiết mịn, tương đồng hình thái giữa cặp gần họ, góc chụp chính diện/che khuất (`sample_idx=3450, 3560`), bối cảnh nền chi phối (`sample_idx=2511` thuyền trên rơ-moóc đoán thành ô tô), và nhiễu nhãn gốc (`sample_idx=2405`).

10. **Nếu có thêm thời gian, sẽ thử thêm phương pháp nào để cải thiện?**
    Bổ sung `RandAugment` / `MixUp` / `CutMix` / `RandomErasing` và `Label Smoothing` để chống overfitting; điều chỉnh lớp đầu vào ResNet (`conv 3×3 stride 1`, bỏ `MaxPool` đầu) cho ảnh nhỏ hoặc thử `ConvNeXt-Tiny` / `WideResNet`; kết hợp `Test-Time Augmentation (TTA)` và `EMA` trọng số khi đánh giá cuối cùng.

---

## 8. Kết luận & Tài liệu tham khảo

Thực nghiệm hoàn chỉnh trên GPU Tesla T4 đã kiểm chứng toàn bộ quy trình chuẩn hóa học sâu thị giác máy tính từ xử lý dữ liệu Polars chống rò rỉ đến đánh giá đa tiêu chí. Kết quả cho thấy kiến trúc kết nối dư (`ResNet18 Scratch`: `91.06%`) vượt mô hình tự xây (`Custom CNN`: `89.55%`), và đặc biệt chiến lược **Fine-tuning hai giai đoạn từ trọng số pretrained ImageNet (`ResNet18 Fine-tune`: `95.37%` Test Acc, `95.36%` Macro F1)** hội tụ nhanh vượt trội trong cùng 25 epochs, đồng thời làm rõ sự đánh đổi `9.26×` về dung lượng lưu trữ (`42.73 MB` vs `4.63 MB`) so với `Custom CNN`.

**Tài liệu tham khảo**:
1. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. University of Toronto.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
3. PyTorch & Torchvision Documentation (`torch.nn.CrossEntropyLoss`, `ResNet18_Weights.IMAGENET1K_V1`).
4. HuggingFace Dataset [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10).
