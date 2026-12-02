# Không dùng cho báo cáo

Các bảng/hình ở đây trộn hai bộ chia: phần lớn run seed 42/43 train trên bộ cũ
(7145/1429/1441) nhưng được test trên bộ mới (7153/1431/1431), còn seed 44 train trên bộ mới.
Điểm test seed 42/43 bị rò rỉ; mean±std val cũng trộn hai bộ ảnh. Giữ lại chỉ để truy vết.
Kết quả thay thế sẽ được tạo từ `splits/` và ghi vào `results/`.
