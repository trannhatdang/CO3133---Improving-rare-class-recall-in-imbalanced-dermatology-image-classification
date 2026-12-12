Mã nguồn báo cáo LNCS (LaTeX), tự chứa để upload nguyên thư mục `report/` lên Overleaf (pdfLaTeX, file chính `main.tex`).

- `llncs.cls` v2.26, `splncs04.bst`: lấy từ CTAN (Springer).
- `sections/`: từng phần báo cáo; `references.bib` (phải đối chiếu lại từng mục).
- `figures/`, `tables/`: **bản sao** từ `results/final/`; nếu chạy lại notebook thì chép lại.
- **Quy tắc số liệu:** mọi con số lấy từ `results/final/` hoặc `splits/`; chỗ chưa có nguồn đánh dấu `\todo{}`. Không thêm số không có trong repo.
