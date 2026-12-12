## [W3-6] Quyết định giữ/sửa method (27/11/2026)

- **Quyết định:** Tiếp tục giữ DH-LA, chưa chốt Dynamic là cấu hình cuối
- **Lý do:** Trên validation seed 42, DH-LA confidence dynamic đạt Macro-F1 60.70% và Rare-3 Recall 78.13%. Phương pháp cải thiện Rare-3 Recall so với Logit Adjustment (74.17%), nhưng chưa vượt Weighted CE (Macro-F1 68.23%, Rare-3 82.33%). Ablation Static đạt Macro-F1 61.91% và Rare-3 Recall 79.92%, nhỉnh hơn Dynamic trên seed hiện tại. Tuy nhiên, mỗi biến thể mới có một seed nên chưa đủ bằng chứng để kết luận cấu hình nào ổn định và tốt hơn.
- **Việc tiếp theo:** Hoàn tất ablation Confidence vs Loss; chạy robustness với 3 seeds cho các phương pháp chính và 2 seeds cho ablation. So sánh mean ± std trên validation trước khi khóa phương pháp và đánh giá test.
- **Người quyết định:** TV2

---

## [W4-1] Khóa phương pháp và quy trình trước khi mở test (02/12/2026)

**Trạng thái: ĐÃ KHÓA.** Mọi lựa chọn dưới đây dựa **chỉ trên validation**. Sau khi mở test, không thay đổi phương pháp, siêu tham số, run, chỉ số hay cách tổng hợp.

### Quyết định
- **Phương pháp đề xuất:** DH-LA, hardness `conf`, chế độ `dynamic`, τ = 1,0, γ = 1,0, đúng như proposal.
  Lý do giữ `dynamic` dù `static` nhỉnh hơn trên validation: `dynamic` là cấu hình khai báo từ đầu và có đủ 3 seed; `static` chỉ có 2 seed và khoảng tin cậy của chênh lệch chứa 0. Đổi sang `static` sau khi đã xem kết quả là chọn theo dữ liệu. `static` được báo cáo như một ablation, **không tuyên bố** `dynamic` tốt hơn.
- **Bảng chính (3 seed: 42, 43, 44):** CE, Weighted CE, Focal (γ = 2), LA (τ = 1), LDAM-style DRW, DH-LA, cùng CE + post-hoc LA (không cần train thêm).
- **Ablation (2 seed: 42, 43):** DH-LA `static`, DH-LA hardness `loss`. Dò τ của LA và γ của Focal chỉ có seed 42, chỉ báo cáo trên validation.
- **Chỉ số chính:** Macro-F1 và Rare-3 recall (`df`, `vasc`, `akiec`). **Phụ:** Rare-3 F1, Rare-3 precision, recall từng lớp, Balanced Accuracy, ECE (10 bin). Accuracy chỉ tham khảo.
- **Tổng hợp:** mean ± std (ddof = 1) theo seed; chênh lệch theo cặp trong cùng seed, kèm bootstrap theo `lesion_id` (dùng chung mẫu cho hai phương pháp). Không bỏ run nào; không chọn seed.
- **Checkpoint:** epoch có Macro-F1 validation cao nhất trong 15 epoch, đã lưu sẵn.

### Kết quả validation tại thời điểm khóa (mean ± std, %)

| Phương pháp | Macro-F1 | Rare-3 recall | Rare-3 F1 | ECE×100 |
|---|---|---|---|---|
| CE | 58,51 ± 1,35 | 45,34 ± 2,04 | 45,32 ± 2,30 | 5,48 ± 0,29 |
| Weighted CE | **68,12 ± 0,94** | **80,11 ± 1,99** | **70,44 ± 1,78** | 2,97 ± 0,94 |
| Focal | 63,93 ± 0,48 | 56,46 ± 1,80 | 58,74 ± 2,56 | 6,05 ± 0,53 |
| LA | 61,80 ± 1,98 | 73,52 ± 1,25 | 50,95 ± 3,23 | **2,57 ± 0,58** |
| LDAM-style DRW | 62,09 ± 1,15 | 58,64 ± 2,74 | 53,85 ± 1,24 | 4,46 ± 0,32 |
| DH-LA | 60,22 ± 0,41 | 76,77 ± 2,14 | 49,32 ± 1,71 | 4,45 ± 0,41 |
| CE + post-hoc LA | 58,89 ± 1,83 | 71,11 ± 6,75 | 48,67 ± 5,45 | 2,90 ± 0,49 |

- DH-LA − LA: Rare-3 +3,25 (bootstrap 95% [−0,25; +7,36]); Macro-F1 −1,58 ([−3,05; −0,06]).
- DH-LA − Weighted CE: Macro-F1 −7,90 ([−10,83; −5,03]); Rare-3 −3,34 ([−9,94; +2,30]).
- H1 chỉ đúng một phần (vế Rare-3, không đúng ở Macro-F1); kết luận về DH-LA chưa ổn định với 3 seed.
- Nguồn: `results/final/tables/main_val.csv`, `paired_val.csv` (commit `0bb94c7`).

### Điều kiện đã kiểm tra trước khi mở test
- 25/25 run bắt buộc hợp lệ (cấu hình, split, đủ 15 epoch, chỉ số tính lại khớp `result.json`).
- 24/25 checkpoint tái tạo 100% dự đoán validation đã lưu. CE seed 44 không có checkpoint: dùng logit test đã lưu trong run gốc, kèm kiểm tra nhãn khớp test chuẩn.
- Hai run có checkpoint hỏng (WCE s44 0 byte, DH-LA s43 lưu nhầm epoch 1) đã được **train lại** ngày 02/12 và giữ kết quả mới dù xấu hơn.

### Minh bạch
- Nhóm **đã từng xem** kết quả test: bảng test trộn bộ chia (không hợp lệ, `results/archive/mixed_split/`) và điểm test của một số run CE/WCE. Quyết định ở trên không dựa vào các số đó; lần mở test tới là **đánh giá sửa lỗi**, không phải lần đầu nhìn test.
- Các run đến từ hai GPU (17 run Tesla T4, 8 run GTX 1050 Ti); một số so sánh theo cặp lẫn yếu tố phần cứng.
- 12/25 run đạt tốt nhất ở epoch 14–15, có thể chưa hội tụ.

### Quy trình mở test
1. Bật `EVAL_TEST = True` trong `notebooks/CO3133_final.ipynb`, chạy **một lần** toàn bộ notebook.
2. Lưu dự đoán vào `results/final/test_predictions/`, bảng vào `results/final/tables/*_test.*`; commit ngay, không chỉnh sửa.
3. Báo cáo mọi kết quả test, kể cả khi trái với validation.

- **Người quyết định:** cả nhóm; đã thông báo cho nhóm ngày 07/12/2026, trước khi mở test. Mở test theo quy trình trên ngày 07/12/2026.
