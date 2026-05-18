# Unijobs

Hệ thống học máy gợi ý **độ phù hợp giữa CV và tin tuyển dụng**, kết hợp mô hình embedding đa ngôn ngữ và bộ phân loại LightGBM trên các đặc trưng có cấu trúc.

## Tổng quan

Pipeline gồm ba notebook chạy tuần tự (hoặc độc lập tùy mục tiêu):

| Notebook | Mục đích |
|----------|----------|
| `pharaphrase_multilingual.ipynb` | Huấn luyện **Dual Encoder** với backbone `paraphrase-multilingual-mpnet-base-v2`, tối ưu cosine similarity theo `match_score` |
| `xml_robert_base.ipynb` | Huấn luyện **CrossCross Encoder** với `xlm-roberta-base`, loss Multiple Negatives Ranking; đánh giá retrieval (Recall@10) |
| `train_lightgbm.ipynb` | Huấn luyện **LightGBM** phân loại nhị phân trên vector đặc trưng đã trích xuất |


## Cấu trúc dự án

```
Unijobs/
├── pharaphrase_multilingual.ipynb   # Dual encoder (MPNet đa ngôn ngữ)
├── xml_robert_base.ipynb            # Cross encoder (XLM-RoBERTa)
├── train_lightgbm.ipynb             # Phân loại LightGBM
└── README.md
```

## Yêu cầu

- **Python** 3.10+
- **GPU** (khuyến nghị cho notebook embedding; LightGBM chạy được trên CPU)
- Jupyter / Google Colab

### Thư viện chính

```bash
pip install torch sentence-transformers pandas numpy matplotlib lightgbm scikit-learn scipy accelerate faiss-cpu datasets transformers tqdm
```

## Dữ liệu

Các notebook giả định file CSV với các cột sau (điều chỉnh đường dẫn trong từng notebook):

| File | Cột chính | Ghi chú |
|------|-----------|---------|
| `pharaphrase-multilingual.csv` | `job_text`, `cv_text`, `label`, `match_score` | ~600k cặp; dùng cho cả hai notebook embedding |
| `jds.csv` | Mô tả job (tùy chọn) | Dùng trong `xml_robert_base.ipynb` |
| `light_gbm.csv` | 10 feature + `label` (+ `match_score`) | ~750k dòng; cho LightGBM |

### Đặc trưng LightGBM (`train_lightgbm.ipynb`)

- `sim_title`, `sim_skills`, `languages_sim` — độ tương đồng ngữ nghĩa
- `cv_skill_count`, `job_skill_count`
- `cv_level_rank`, `job_level_rank`, `level_gap`
- `is_same_location`, `is_same_industry`

**Nhãn:** `label` (0/1). Tùy chọn so khớp với `match_score` (Pearson correlation sau huấn luyện).

## Cách chạy

### 1. Chuẩn bị môi trường

Trên Colab, mount Google Drive (nếu dùng) và đặt dữ liệu theo đường dẫn trong notebook, ví dụ:

- `/Data/pharaphrase-multilingual.csv`
- `/data/light_gbm.csv`

Trên máy local, sửa biến `DATA_PATH`, `SAVE_DIR`, `ARTEFACT_DIR` cho phù hợp.

### 2. Huấn luyện embedding

**Paraphrase Multilingual** (`pharaphrase_multilingual.ipynb`):

- Warm-up: 400k mẫu cân bằng (50% label 0 / 50% label 1), 4 epoch
- Full train: toàn bộ dataset, 1 epoch
- Loss: MSE giữa cosine similarity và `match_score`
- Checkpoint: `warmup.pt`, `final.pt`, `loss_history.json`

**XLM-RoBERTa** (`xml_robert_base.ipynb`):

- Streaming `IterableDataset` (tránh load hết CSV vào RAM)
- Loss: `MultipleNegativesRankingLoss`
- Lưu model tại `ARTEFACT_DIR/dual_encoder`
- Đánh giá Recall@10 trên tập mẫu 50k dòng

### 3. Huấn luyện LightGBM

Chạy tuần tự các cell trong `train_lightgbm.ipynb`:

1. Load & validate dữ liệu  
2. Chia train / val / test (80% / 10% / 10%)  
3. `lgb.train` với early stopping (50 vòng)  
4. Đánh giá trên test set  
5. Feature importance & sanity check  

Model lưu tại: `{SAVE_DIR}/model.txt`

## Kết quả tham khảo

Các số liệu dưới đây lấy từ output đã chạy trong notebook (có thể khác khi train lại):

### LightGBM (test set)

| Metric | Giá trị |
|--------|---------|
| Accuracy | ~0.88 |
| F1 | ~0.88 |
| ROC AUC | ~0.96 |
| Pearson (pred vs `match_score`) | ~0.83 |

Feature quan trọng nhất (gain): `level_gap`, `sim_title`, `cv_skill_count`, `is_same_location`.

### XLM-RoBERTa retrieval

- Recall@10 (manual, 200 query): **1.000** trên tập eval mẫu trong notebook

## Cấu hình mặc định

### Paraphrase Multilingual

| Tham số | Giá trị |
|---------|---------|
| `MODEL_NAME` | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` |
| `BATCH_SIZE` | 64 |
| `LR` | 2e-5 |
| `SEED` | 42 |

### XLM-RoBERTa

| Tham số | Giá trị |
|---------|---------|
| `MODEL_NAME` | `xlm-roberta-base` |
| `MAX_SEQ_LENGTH` | 192 |
| `BATCH_SIZE` | 16 |
| `EPOCHS` | 2 |
| `MAX_TRAIN_ROWS` | 200_000 |

### LightGBM

| Tham số | Giá trị |
|---------|---------|
| `objective` | `binary` |
| `metric` | `auc` |
| `num_leaves` | 31 |
| `learning_rate` | 0.05 |
| `NUM_BOOST_ROUND` | 500 |

## Lưu ý

- Tên file `pharaphrase_multilingual.ipynb` viết theo tên trong repo (paraphrase → pharaphrase).
- Trên **Windows**, đặt `NUM_WORKERS = 0` trong DataLoader để tránh lỗi multiprocessing.
- Notebook embedding cài package tự động qua `pip` nếu thiếu; nên dùng môi trường ảo cố định khi deploy production.
- Dữ liệu và checkpoint **không** có trong repo — cần tự chuẩn bị hoặc mount Drive/đường dẫn nội bộ.

## Giấy phép

Chưa khai báo. Thêm file `LICENSE` nếu bạn công bố mã nguồn.
