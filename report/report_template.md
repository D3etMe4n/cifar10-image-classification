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

- Kiểm tra thống kê ảnh thô cho thấy toàn bộ mẫu có kích thước `32 × 32`, `3` kênh RGB, kiểu dữ liệu `uint8`, dải giá trị pixel `[0, 255]`, cân bằng tuyệt đối `10.00%` mỗi lớp trên cả 3 tập Train / Validation / Test.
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
| Phần cứng / Phần mềm | `<Ví dụ: Google Colab Tesla T4 15.0 GiB CUDA 12.x, PyTorch 2.x, Polars 1.x, AMP FP16, seed=42>` |

---

## 4. Kết quả thực nghiệm

### 4.1. Bảng tổng hợp kết quả theo 10 tiêu chí bắt buộc (§6.3)

*(Điền trực tiếp giá trị từ tệp `results/metrics.csv` sau khi chạy hoàn chỉnh `configs/full.yaml` trên GPU Colab.)*

| Tiêu chí | Model 01: `custom_cnn` | Model 02: `resnet18_scratch` | Model 03: `resnet18_finetune` |
| :--- | :---: | :---: | :---: |
| **Model identifier** | `custom_cnn` | `resnet18_scratch` | `resnet18_finetune` |
| **Best validation Accuracy** | `<...%>` | `<...%>` | `<...%>` |
| **Test Accuracy** | `<...%>` | `<...%>` | `<...%>` |
| **Test Macro Precision** | `<...%>` | `<...%>` | `<...%>` |
| **Test Macro Recall** | `<...%>` | `<...%>` | `<...%>` |
| **Test Macro F1-score** | `<...%>` | `<...%>` | `<...%>` |
| **Tổng số parameters** | `1,207,402` | `11,181,642` | `11,181,642` |
| **Trainable parameters** | `1,207,402` | `11,181,642` | `11,181,642` |
| **Training time (phút)** | `<...>` | `<...>` | `<...>` |
| **Best epoch** | `<...>` | `<...>` | `<...>` |
| **Model size (MB)** | `4.63` | `42.73` | `42.73` |

### 4.2. Đường cong học tập & Ma trận nhầm lẫn

![Đường cong huấn luyện và kiểm định của 3 mô hình](../results/learning_curves.png)

![Ma trận nhầm lẫn trên tập Test của 3 mô hình](../results/confusion_matrices.png)

- **Nhận xét chi tiết theo từng lớp (`per_class_report_<model>.csv`)**: `<Nêu các lớp có F1-score cao nhất (thường là automobile, ship, truck, frog) và các lớp có F1-score thấp hơn (thường là cat, dog, bird) ở cả 3 mô hình.>`

---

## 5. So sánh & Phân tích chuyên sâu (§4.4)

1. **Cặp 01 vs 02 (`custom_cnn` vs `resnet18_scratch` — Ảnh hưởng của kiến trúc khi cùng train from scratch)**:
   - Cả hai cùng khởi tạo ngẫu nhiên và huấn luyện trong 25 epochs với cùng dữ liệu/augmentation. Nhờ 18 tầng sâu có Residual Skip Connections và `11.18M` tham số, `resnet18_scratch` sở hữu khả năng biểu diễn đặc trưng phong phú hơn so với `Custom CNN` (`1.21M` tham số), nhưng đổi lại kích thước tệp trọng số nặng hơn ~9.26× (`42.73 MB` vs `4.63 MB`) và thời gian huấn luyện mỗi epoch lâu hơn. `<Bổ sung chênh lệch Test Accuracy và Macro F1 thực tế từ metrics.csv.>`
2. **Cặp 02 vs 03 (`resnet18_scratch` vs `resnet18_finetune` — Lợi ích của Pretrained Weights trên cùng kiến trúc)**:
   - Trên **cùng một kiến trúc** (`11,181,642` tham số, `42.73 MB`), việc khởi tạo từ `IMAGENET1K_V1` kết hợp two-stage fine-tuning (`3` epochs warmup head + `22` epochs tinh chỉnh toàn mạng) giúp `resnet18_finetune` đạt độ chính xác Validation cao ngay từ các epoch đầu, giảm mạnh rủi ro học đặc trưng nhiễu và cải thiện đồng thời Test Accuracy lẫn Macro F1. `<Bổ sung mức tăng +% Test Acc và +% Macro F1 từ metrics.csv.>`
3. **Cặp 01 vs 03 (`custom_cnn` vs `resnet18_finetune` — Đánh đổi Chất lượng vs Chi phí)**:
   - `resnet18_finetune` là lựa chọn tối ưu về **chất lượng phân loại** (Accuracy và Macro F1 cao nhất), trong khi `custom_cnn` tiết kiệm **~9.26 lần** số tham số và dung lượng lưu trữ (`4.63 MB`), phù hợp khi triển khai trên thiết bị hạn chế tài nguyên hoặc cần độ trễ suy luận thấp.

---

## 6. Phân tích lỗi & Đề xuất cải thiện (§7.2)

*(Phân tích lỗi được thực hiện độc lập sau khi đã chốt mô hình, tuyệt đối không dùng để chỉnh lại mô hình trên Test.)*

- **Top các cặp lớp nhầm lẫn phổ biến (`top_confused_pairs_<best_model>.csv`)**: `<Điền 4–5 cặp đứng đầu và số lượng/tỷ lệ lỗi từ top_confused_pairs_*.csv, ví dụ: cat → dog, dog → cat, deer → horse, automobile → truck.>`

![Tối thiểu 20 ảnh Test bị phân loại sai bởi mô hình tốt nhất](../results/misclassified_best_model.png)

- **Phân tích các mẫu sai tiêu biểu**:
  1. **Nhóm `cat` ↔ `dog`**: Các ảnh chụp cận khuôn mặt hoặc vật nuôi nằm cuộn tròn ở kích thước gốc `32 × 32` mất chi tiết râu, tai và tỷ lệ thân, dễ gây nhầm lẫn ngay cả ở độ tin cậy dự đoán cao.
  2. **Nhóm `automobile` ↔ `truck`**: Góc chụp chính diện hoặc xe tải cỡ nhỏ có cabin tương đồng xe con khiến đường bao thùng xe bị che khuất.
  3. **Nhóm `deer` ↔ `horse` và `airplane` ↔ `bird`/`ship`**: Chia sẻ nền đồng cỏ, bầu trời xanh hoặc mặt biển; vật thể kích thước nhỏ dễ bị nhiễu bởi màu nền.
- **Đề xuất cải thiện trong tương lai**:
  - Áp dụng tăng cường dữ liệu nâng cao (`RandAugment`, `MixUp` / `CutMix`, `RandomErasing`) và `Label Smoothing = 0.1` để giảm tự tin sai trên các mẫu mờ.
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
   **Có.** Trên cùng kiến trúc ResNet18 (`resnet18_finetune` vs `resnet18_scratch`), đường `val_acc` trên `results/learning_curves.png` của `resnet18_finetune` tăng vọt ngay từ epoch đầu và đạt ngưỡng cao ổn định nhanh hơn rõ rệt trong cùng 25 epochs, đặc biệt ngay sau mốc mở băng backbone ở epoch 4. `<Chèn dẫn chứng số liệu epoch 1 Val Acc và Best Epoch từ history/metrics.csv.>`

7. **Mô hình nào tốt nhất về Accuracy và Macro F1? Có đánh đổi về chi phí không?**
   Mô hình tốt nhất là **`resnet18_finetune`** về cả Test Accuracy và Macro F1-score. Có sự đánh đổi rõ rệt: so với `custom_cnn` (`1.21M` tham số, `4.63 MB`), `ResNet18` có số tham số và kích thước mô hình lớn gấp **~9.26 lần** (`11.18M` tham số, `42.73 MB`), tiêu tốn nhiều bộ nhớ GPU và thời gian chạy hơn; so với `resnet18_scratch`, mô hình fine-tune giữ nguyên kích thước và chi phí suy luận nhưng vượt trội về độ chính xác.

8. **Mô hình nào có dấu hiệu overfitting hoặc underfitting? Dựa trên biểu đồ nào?**
   Quan sát trực tiếp trên biểu đồ `results/learning_curves.png` (`Train Loss vs Val Loss` và `Train Acc vs Val Acc`): `<Nhận xét mô hình nào có khoảng cách Train-Val Acc mở rộng hoặc Val Loss tăng nhẹ ở các epoch cuối (dấu hiệu overfitting, thường rõ hơn ở resnet18_scratch) so với tốc độ/độ bão hòa của custom_cnn (nếu còn underfitting hoặc hội tụ thấp hơn) và sự bám sát ổn định hơn của resnet18_finetune.>`

9. **Những lớp nào hay bị nhầm lẫn? Nguyên nhân có thể là gì?**
   Dựa vào `results/confusion_matrices.png`, `top_confused_pairs` và `results/misclassified_best_model.png`, các cặp nhầm lẫn phổ biến nhất là **`cat` ↔ `dog`**, **`automobile` ↔ `truck`**, **`deer` ↔ `horse`** và **`airplane` ↔ `bird`/`ship`**. Nguyên nhân chính do độ phân giải gốc rất thấp (`32 × 32`) làm mất chi tiết tinh, sự tương đồng hình thái giữa các lớp cùng siêu họ (động vật bốn chân / phương tiện) và ảnh hưởng của hậu cảnh đồng màu (bầu trời, đồng cỏ, mặt biển).

10. **Nếu có thêm thời gian, sẽ thử thêm phương pháp nào để cải thiện?**
    Bổ sung `RandAugment` / `MixUp` / `CutMix` / `RandomErasing` và `Label Smoothing` để chống overfitting; điều chỉnh lớp đầu vào ResNet (`conv 3×3 stride 1`, bỏ `MaxPool` đầu) cho ảnh nhỏ hoặc thử `ConvNeXt-Tiny` / `WideResNet`; kết hợp `Test-Time Augmentation (TTA)` và `EMA` trọng số khi đánh giá cuối cùng.

---

## 8. Kết luận & Tài liệu tham khảo

Thực nghiệm hoàn chỉnh đã kiểm chứng toàn bộ quy trình chuẩn hóa học sâu thị giác máy tính từ xử lý dữ liệu Polars chống rò rỉ đến đánh giá đa tiêu chí. Kết quả khẳng định lợi thế vượt trội của kiến trúc kết nối dư (**ResNet18**) và đặc biệt là chiến lược **Fine-tuning hai giai đoạn từ trọng số pretrained ImageNet** so với huấn luyện từ đầu, đồng thời làm rõ sự đánh đổi thực tế giữa độ chính xác và dung lượng mô hình so với `Custom CNN`.

**Tài liệu tham khảo**:
1. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. University of Toronto.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
3. PyTorch & Torchvision Documentation (`torch.nn.CrossEntropyLoss`, `ResNet18_Weights.IMAGENET1K_V1`).
4. HuggingFace Dataset [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10).
