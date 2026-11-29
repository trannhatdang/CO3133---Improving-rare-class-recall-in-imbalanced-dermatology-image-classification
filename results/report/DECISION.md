## [W3-6] Quyết định giữ/sửa method (27/11/2026)

- **Quyết định:** Tiếp tục giữ DH-LA, chưa chốt Dynamic là cấu hình cuối
- **Lý do:** Trên validation seed 42, DH-LA confidence dynamic đạt Macro-F1 60.70% và Rare-3 Recall 78.13%. Phương pháp cải thiện Rare-3 Recall so với Logit Adjustment (74.17%), nhưng chưa vượt Weighted CE (Macro-F1 68.23%, Rare-3 82.33%). Ablation Static đạt Macro-F1 61.91% và Rare-3 Recall 79.92%, nhỉnh hơn Dynamic trên seed hiện tại. Tuy nhiên, mỗi biến thể mới có một seed nên chưa đủ bằng chứng để kết luận cấu hình nào ổn định và tốt hơn.
- **Việc tiếp theo:** Hoàn tất ablation Confidence vs Loss; chạy robustness với 3 seeds cho các phương pháp chính và 2 seeds cho ablation. So sánh mean ± std trên validation trước khi khóa phương pháp và đánh giá test.
- **Người quyết định:** TV2
