## BTL DL CO3133
### Link drive chứa dữ liệu: https://drive.google.com/drive/folders/1UeX2VH0UGuzjLXitib8KuXWA9mZ_mGKq?usp=sharing

## Cấu trúc

```text
src/                    engine.py (dữ liệu, loss, huấn luyện, đánh giá), figs.py (hình, bảng LaTeX)
notebooks/
  CO3133_final.ipynb    notebook chính: chạy từ trên xuống, mặc định không train, không mở test
  archive/              DL_TV1, DL_TV2, DL_TV2 (modified): chỉ để truy vết
splits/                 bộ chia chuẩn 7145/1429/1441 + manifest SHA-256
results/
  final/                kết quả dùng cho báo cáo (registry run, bảng, hình)
  archive/              mixed_split (KHÔNG hợp lệ), tv1_tables, draft_figures
docs/                   DECISION.md, logs/ (nhật ký theo mốc)
report/                 mã LaTeX báo cáo LNCS
requirements.txt        Python 3.11
```

Thư mục cục bộ, không commit: `images/` (ảnh HAM10000), `runs/` (run train trên máy), `DL_HAM10000/` (bản tải từ Drive), `data/` (script, log train), `.venv311/`.

## Cài đặt và chạy

```bat
py -3.11 -m venv .venv311
.venv311\Scripts\python -m pip install -r requirements.txt
```

Mở `notebooks/CO3133_final.ipynb` và chạy từ trên xuống. Các cờ ở mục 1 (`DOWNLOAD_IMAGES`, `RUN_TRAIN`, `EVAL_TEST`...) mặc định tắt.

Notebook Colab cũ: upload `src/engine.py` và `src/figs.py` vào thư mục `DL_HAM10000/` trên Drive.
