# Kết quả M1 và M2 (cập nhật 15/12/2026)

Detector: YOLOv3-SPP của JKU (kết quả có sẵn, không AHE, không lọc confidence). Đơn vị khoảng cách là
đơn vị COLMAP của từng chuyến bay, **chưa phải mét**. Bán kính khớp R = 0.5 đơn vị.

## Quy trình đánh giá
- Mặt đất của từng chuyến bay được hiệu chỉnh từ **nhãn thật** (các tia từ nhãn của nhiều ảnh gặp nhau
  tại cùng một chỗ trên mặt đất). Hiệu chỉnh trên nửa ảnh có chỉ số chẵn cho kết quả gần như trùng
  với hiệu chỉnh trên toàn bộ (sai khác dưới 0.01 ở F0-F6), nên mặt đất xác định ổn định.
- Mô hình trọng số của M2 và tham số (beta, rho) được học/chỉnh trên ảnh chẵn. Đánh giá chỉ dùng
  ảnh lẻ (held-out).
- Người thật (ground truth) = cụm các điểm nhãn trên mặt đất, giữ cụm thấy trong ít nhất 2 ảnh.
- F7 (31 ảnh) và F9, F11 (không có người) không tham gia hiệu chỉnh.

## AP trên ảnh lẻ (held-out)

| Scene | Số người | M1 (cộng confidence) | M2 (bộ lọc Bayes) |
|---|---|---|---|
| F0 | 3 | 1.000 | 1.000 |
| F1 | 10 | 1.000 | 1.000 |
| F2 | 10 | 0.900 | 1.000 |
| F3 | 6 | 0.833 | 0.853 |
| F4 | 6 | 0.433 | 0.505 |
| F5 | 10 | 0.900 | 1.000 |
| F6 | 10 | 0.800 | 1.000 |
| **Trung bình** | | **0.838** | **0.908** |

So với không fusion (AP từng ảnh, cùng bán kính): F0 0.04, F1 0.57, F2 0.24, F3 0.14, F4 0.03, F5 0.55, F6 0.71.
Hai cách đo khác đơn vị nên chỉ so sánh định tính.

Điểm vận hành (ngưỡng tối ưu F1 gộp F0-F6, ảnh lẻ, 55 người):
M1 precision 0.94, recall 0.80. M2 precision 0.93, recall 0.91.

## Báo nhầm trên scene không có người (F9, F11)
Không có nhãn nên mặt đất chưa biết: giả định pháp tuyến thẳng đứng và camera cách đất 8, 10, 12 đơn vị.
Ngưỡng lấy từ F0-F6. Số đỉnh vượt ngưỡng (đáng lẽ bằng 0):

| Scene | h=8 (M1 / M2) | h=10 | h=12 |
|---|---|---|---|
| F9 (222 khung, 1585 detection) | 4 / 3 | 3 / 2 | 2 / 1 |
| F11 (413 khung, 17197 detection) | 17 / 33 | 19 / 37 | 29 / 61 |

**M2 chưa giảm được báo nhầm trên F11, mà còn tăng.** Có thể do điểm số của M2 cộng dồn theo số khung,
F11 có nhiều khung hơn hẳn các scene dùng để chọn ngưỡng nên ngưỡng không chuyển sang được. Cần chuẩn hóa
điểm theo số ảnh nhìn thấy mỗi ô trước khi kết luận. Chưa làm.

## Hạn chế cần ghi trong báo cáo
1. Thang mét chưa xác định (giả định camera cao 35 m cho ra 2.7 đến 3.7 m mỗi đơn vị, kiểm tra bằng kích thước người không nhất quán ở F1).
2. Số người mỗi scene ít (3 đến 10), nên AP dao động mạnh.
3. Mặt đất của F3 nghiêng khoảng 38°, chưa kiểm tra xem do địa hình hay do hiệu chỉnh.
4. Hệ số trọng số của M2 không đơn điệu theo confidence (ô 0.6-1.0 thấp hơn ô 0.3-0.6).
5. Scene validation O6 không có detection JKU ảnh đơn, nên tham số được chỉnh trên ảnh chẵn của F0-F6 thay vì O6.
