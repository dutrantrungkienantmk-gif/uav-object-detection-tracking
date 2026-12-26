# Hướng dẫn Tắt / Bật CVAT Docker Không Mất Dữ Liệu

Tài liệu này hướng dẫn quy trình **tắt, bật và sao lưu an toàn** hạ tầng **CVAT Local Docker** trên Windows (PowerShell 5.1) nhằm đảm bảo toàn bộ nhãn Ground Truth (`tracks`, `shapes`, `keyframes`, `tasks`, `jobs`) không bị mất khi đóng Docker hoặc tắt máy tính.

---

## 1. Vì sao tắt Docker đúng cách không bị mất dữ liệu?

Toàn bộ dữ liệu gán nhãn của CVAT **không nằm bên trong container** mà được lưu cố định trên các **Docker Named Volumes** thuộc project Compose tên **`cvat`**:

| Docker Volume | Dữ liệu lưu trữ |
| :--- | :--- |
| **`cvat_cvat_db`** | Cơ sở dữ liệu PostgreSQL chứa toàn bộ Task, Job, tài khoản và nhãn (bounding box, track, keyframe) |
| **`cvat_cvat_data`** | Dữ liệu khung hình, ảnh chunk đã nén và tệp import/export |
| `cvat_cvat_keys` | Khóa bảo mật & phiên đăng nhập |
| `cvat_cvat_cache_db`, `cvat_cvat_inmem_db`, `cvat_cvat_events_db`, `cvat_cvat_logs` | Bộ nhớ đệm Redis, sự kiện và nhật ký hệ thống |

Ngoài ra, tệp `.cvat/docker-compose.override.yml` ánh xạ thư mục ảnh nguồn cục bộ (`../data/processed/visdrone_custom`) vào đường dẫn `/home/django/share` (chỉ đọc `:ro`) trong các container CVAT.

> **Quy tắc vàng:** Miễn là bạn **không xóa các Docker Volume** ở bảng trên và luôn khởi chạy đúng project `-p cvat` trong thư mục `.cvat`, dữ liệu gán nhãn sẽ còn nguyên vẹn 100% sau khi tắt Docker hoặc khởi động lại máy.

---

## 2. Bước bắt buộc trước khi tắt CVAT (10 giây)

1. Trên giao diện web CVAT (`http://localhost:8080`), nhấn nút **Save** (hoặc tổ hợp phím **`Ctrl + S`**).
2. Chờ đến khi nút **Save** hết trạng thái thay đổi chưa lưu (không còn dấu hiệu đang đồng bộ).
3. *(Khuyến nghị sau mỗi buổi gán nhãn dài)*: xuất thêm bản dự phòng ra ổ cứng cục bộ (xem Mục 6) để luôn có 2 lớp bảo vệ.

---

## 3. Cách TẮT CVAT Docker an toàn (Không mất dữ liệu)

### Cách 1 — Tạm dừng nhanh *(Khuyên dùng hàng ngày)*

Giữ nguyên cả container lẫn volume, giải phóng toàn bộ RAM/CPU, sáng hôm sau mở lại chỉ mất ~5–10 giây:

- **Trong Command Prompt (CMD — dấu nhắc `C:\Users\...>`):** *(phải có `/d` để chuyển sang ổ `D:`)*
  ```cmd
  cd /d d:\object_dectection_tracking\.cvat
  docker compose -p cvat stop
  ```
- **Trong PowerShell:**
  ```powershell
  cd d:\object_dectection_tracking\.cvat
  docker compose -p cvat stop
  ```

### Cách 2 — Tắt và gỡ container, vẫn giữ 100% dữ liệu Volume

Dùng khi cần làm mới container hoặc áp dụng thay đổi trong `docker-compose.override.yml`:

- **CMD:** `cd /d d:\object_dectection_tracking\.cvat` rồi chạy `docker compose -p cvat down`
- **PowerShell:**
  ```powershell
  cd d:\object_dectection_tracking\.cvat
  docker compose -p cvat down
  ```

> **Lưu ý:** Lệnh `docker compose -p cvat down` **KHÔNG có cờ `-v`** chỉ gỡ container và mạng ảo, **giữ nguyên toàn bộ Docker Volumes**.

### Đóng Docker Desktop & Tắt máy tính

Sau khi chạy xong Cách 1 hoặc Cách 2:
- Chuột phải vào biểu tượng **Docker Desktop** dưới góc phải thanh Taskbar → chọn **Quit Docker Desktop**.
- Tắt máy tính bình thường.

---

## 4. Cách BẬT LẠI CVAT Docker

1. **Mở Docker Desktop** và chờ góc dưới bên trái hiện **`Engine running`** (màu xanh).
2. **Khởi động lại các container CVAT:**

   - **Trong Command Prompt (CMD — dấu nhắc `C:\Users\...>`):** *(bắt buộc có `/d` để đổi từ ổ `C:` sang ổ `D:`)*
     ```cmd
     cd /d d:\object_dectection_tracking\.cvat
     docker compose -p cvat up -d
     ```
   - **Trong PowerShell:**
     ```powershell
     cd d:\object_dectection_tracking\.cvat
     docker compose -p cvat up -d
     ```
   - **Hoặc lệnh 1 dòng chạy từ bất kỳ thư mục nào (dùng chung cho cả CMD & PowerShell):**
     ```cmd
     docker compose -p cvat -f d:\object_dectection_tracking\.cvat\docker-compose.yml -f d:\object_dectection_tracking\.cvat\docker-compose.override.yml up -d
     ```

   *(Nếu trước đó tắt bằng `docker compose -p cvat stop`, bạn dùng `docker compose -p cvat start` hoặc `docker compose -p cvat up -d` đều an toàn — `up -d` luôn tự nạp đúng cả `docker-compose.yml` lẫn `docker-compose.override.yml` với cùng project `cvat`.)*

3. **Kiểm tra trạng thái dịch vụ:**

   ```powershell
   docker compose -p cvat ps
   ```

   *(Thêm `-a` nếu muốn xem cả container đang ở trạng thái tắt `Exited`.)* Chờ đến khi `cvat_db`, `cvat_server`, `cvat_ui`, `traefik` đều ở trạng thái **`Up`** (`cvat_redis_ondisk` là `healthy`).

4. **Mở trình duyệt truy cập** `http://localhost:8080`, đăng nhập bằng tài khoản cục bộ đã tạo và tiếp tục công việc gán nhãn.

---

## 5. CẢNH BÁO — Các thao tác TUYỆT ĐỐI TRÁNH (Gây mất dữ liệu!)

| Thao tác / Lệnh nguy hiểm | Hậu quả |
| :--- | :--- |
| `docker compose down -v` hoặc `docker compose down --volumes` | **Xóa sạch** `cvat_cvat_db` và `cvat_cvat_data` — mất toàn bộ nhãn chưa export! |
| `docker volume rm ...` / `docker volume prune --all` / `docker system prune --volumes` | **Xóa mất** volume chứa cơ sở dữ liệu CVAT. |
| Chọn **Clean / Purge data** hoặc **Factory Reset** trong Docker Desktop | **Xóa trắng** toàn bộ phân vùng dữ liệu WSL2 chứa mọi volume Docker. |
| Chạy `docker compose up -d` với tên project khác (`-p <tên_khác>`) hoặc sai thư mục | Docker tạo bộ volume mới rỗng khiến CVAT trông như bị mất hết Task *(dữ liệu cũ vẫn còn trong `cvat_cvat_db` — chỉ cần `down` project mới rồi chạy lại đúng `-p cvat` tại `.cvat`)*. |

---

## 6. Sao lưu dự phòng & Kiểm tra nhanh

### 6.1 Kiểm tra các Volume dữ liệu còn nguyên vẹn

```powershell
docker volume ls --filter "name=cvat"
```

Kết quả bắt buộc phải có đủ `cvat_cvat_db` và `cvat_cvat_data`.

### 6.2 Kiểm tra thư mục ảnh mount vào container

```powershell
docker exec cvat_server ls /home/django/share
```

### 6.3 Sao lưu nóng cơ sở dữ liệu PostgreSQL ra ổ đĩa cục bộ (PowerShell 5.1)

Sử dụng `pg_dump` bên trong container rồi `docker cp` ra máy (tránh dùng dấu `>` trực tiếp trong PowerShell 5.1 vì có thể ghi sai mã hóa UTF-16):

```powershell
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$outDir = "d:\object_dectection_tracking\data\processed\visdrone_custom\cvat_backups"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
docker exec cvat_db pg_dump -U root -d cvat -F c -f /tmp/cvat_db_backup.dump
docker cp cvat_db:/tmp/cvat_db_backup.dump "$outDir\cvat_db_$ts.dump"
docker exec cvat_db rm -f /tmp/cvat_db_backup.dump
```

Ngoài ra, có thể sao lưu trực tiếp từng Task ngay trên web CVAT: vào **Tasks → chọn dấu 3 chấm (`Actions`) → Backup Task** (tải file `.zip` chứa đủ cấu hình và nhãn).

---

## 7. Xử lý sự cố thường gặp

- **Gặp lỗi `no configuration file provided: not found` khi chạy trong CMD (`C:\Users\...>`):**
  Trong Command Prompt (CMD), lệnh `cd d:\...` thiếu cờ `/d` sẽ không đổi ổ đĩa. Hãy chạy `cd /d d:\object_dectection_tracking\.cvat` trước, rồi mới chạy `docker compose -p cvat up -d`.
- **Vào `http://localhost:8080` báo `502 Bad Gateway` hoặc `404` ngay sau khi bật:**
  `cvat_server` thường cần 20–40 giây để khởi động Django & kết nối PostgreSQL sau khi container báo `Up`. Chờ thêm vài chục giây rồi nhấn `F5`, hoặc kiểm tra nhật ký khởi động:
  ```powershell
  docker logs --tail 50 cvat_server
  ```
- **Chưa khởi động được Docker Engine:** Mở ứng dụng **Docker Desktop**, chờ trạng thái chuyển sang `Engine running` rồi chạy lại `docker compose -p cvat up -d`.

---

## 8. Quy ước Git

- Thư mục `.cvat/` và toàn bộ ảnh/bản sao lưu trong `data/processed/` đã được cấu hình bỏ qua trong [`.gitignore`](../../.gitignore) để không đẩy mã nguồn ngoài, dữ liệu nặng hoặc thông tin đăng nhập cục bộ lên GitHub.
- Chỉ tài liệu hướng dẫn này (`docs/cvat/README.md`) và các script công cụ trong `tools/` được theo dõi trên Git.
