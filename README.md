## BTL DL CO3133
### Link drive chứa dữ liệu: https://drive.google.com/drive/folders/1UeX2VH0UGuzjLXitib8KuXWA9mZ_mGKq?usp=sharing

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `src/engine.py` | Dữ liệu, loss, huấn luyện, đánh giá |
| `src/figs.py` | Hình và bảng LaTeX |
| `notebooks/DL_TV1.ipynb` | EDA, chia dữ liệu, so sánh rò rỉ |
| `notebooks/DL_TV2.ipynb` | Thí nghiệm trên Colab + Drive |
| `notebooks/DL_TV2 (modified ...).ipynb` | Bản chạy local; **còn tự chia lại dữ liệu, cần sửa để đọc `splits/` trước khi chạy** |
| `splits/` | Bộ chia chuẩn 7145/1429/1441 + manifest SHA-256 |
| `results/report/` | Nhật ký và quyết định theo mốc |
| `results/archive_mixed_split/` | Kết quả không hợp lệ, chỉ lưu truy vết |
| `docs/`, `report/` | Tài liệu; báo cáo LNCS |
| `DL_HAM10000/`, `images/`, `runs/` | Dữ liệu/checkpoint cục bộ (không commit) |

Notebook Colab: upload `src/engine.py` và `src/figs.py` vào thư mục `DL_HAM10000/` trên Drive.
