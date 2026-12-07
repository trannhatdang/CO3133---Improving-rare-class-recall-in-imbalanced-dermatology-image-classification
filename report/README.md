Mã nguồn báo cáo LNCS (LaTeX). Chưa biên dịch; cần thêm `llncs.cls`, `splncs04.bst` của Springer.

- `main.tex` gọi các file trong `sections/`; `references.bib` (phải đối chiếu lại từng mục).
- **Quy tắc số liệu:** mọi con số chép từ `results/final/tables/*.csv` hoặc `splits/`; chỗ chưa có nguồn đánh dấu `\todo{}`. Không thêm số không có trong repo.
- Bảng test chính được `\input` trực tiếp từ `results/final/tables/table_main_test.tex`.
