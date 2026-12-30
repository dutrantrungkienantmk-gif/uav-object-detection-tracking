# Hướng dẫn Tắt / Bật & Sao lưu CVAT Docker (Windows)

Ghi chú ngắn gọn các lệnh tắt, bật và sao lưu **CVAT Local Docker** trên Windows để không mất nhãn đã gán khi tắt máy.

---

## 1. Dữ liệu CVAT lưu ở đâu?

Nhãn (`tasks`, `jobs`, `tracks`, `shapes`) không nằm trong container mà nằm cố định trong các **Docker Volumes** thuộc project `-p cvat`:

| Volume | Nội dung |
| :--- | :--- |
| **`cvat_cvat_db`** | Database PostgreSQL chứa toàn bộ Task, Job, tài khoản và nhãn |
| **`cvat_cvat_data`** | Ảnh chunk và file import/export |
| `cvat_cvat_keys`, `cvat_cvat_cache_db`, `cvat_cvat_inmem_db`, `cvat_cvat_events_db`, `cvat_cvat_logs` | Khóa phiên đăng nhập, Redis và log |

File `.cvat/docker-compose.override.yml` mount sẵn thư mục `data/processed/visdrone_custom` vào `/home/django/share` (chỉ đọc) bên trong container. Miễn không xóa các Volume trên và luôn chạy đúng `-p cvat` trong thư mục `.cvat`, dữ liệu không bị mất khi tắt máy.

---

## 2. Trước khi tắt (nhớ bấm Save)

1. Trên web CVAT (`http://localhost:8080`), bấm **Save** (hoặc `Ctrl + S`) và chờ lưu xong.
2. Sau các buổi gán nhãn dài, chạy thêm bước sao lưu PostgreSQL ở Mục 6.

---

## 3. Tắt CVAT an toàn

### Cách 1 — Tạm dừng nhanh (dùng hàng ngày)
Giải phóng RAM/CPU, hôm sau bật lại mất ~5–10 giây:
- **CMD** *(cần `/d` để đổi ổ đĩa sang `D:`)*:
  ```cmd
  cd /d d:\object_dectection_tracking\.cvat
  docker compose -p cvat stop
  ```
- **PowerShell:**
  ```powershell
  cd d:\object_dectection_tracking\.cvat
  docker compose -p cvat stop
  ```

### Cách 2 — Dừng và gỡ container (vẫn giữ nguyên Volume)
Dùng khi sửa `docker-compose.override.yml`:
```powershell
cd d:\object_dectection_tracking\.cvat
docker compose -p cvat down
```
*(Không thêm cờ `-v`, các Volume vẫn còn nguyên.)*

Sau đó chuột phải biểu tượng **Docker Desktop** ở góc khay hệ thống → **Quit Docker Desktop** rồi tắt máy.

---

## 4. Bật lại CVAT

1. Mở **Docker Desktop**, chờ góc trái dưới hiện **`Engine running`** (màu xanh).
2. Khởi động container:
   - **CMD:**
     ```cmd
     cd /d d:\object_dectection_tracking\.cvat
     docker compose -p cvat up -d
     ```
   - **PowerShell:**
     ```powershell
     cd d:\object_dectection_tracking\.cvat
     docker compose -p cvat up -d
     ```
   - **Hoặc chạy 1 dòng từ bất kỳ thư mục nào:**
     ```cmd
     docker compose -p cvat -f d:\object_dectection_tracking\.cvat\docker-compose.yml -f d:\object_dectection_tracking\.cvat\docker-compose.override.yml up -d
     ```
   *(Nếu hôm trước tắt bằng `stop`, chạy `docker compose -p cvat start` hoặc `up -d` đều được.)*
3. Kiểm tra trạng thái:
   ```powershell
   docker compose -p cvat ps
   ```
   Chờ `cvat_db`, `cvat_server`, `cvat_ui`, `traefik` báo **`Up`**.
4. Mở `http://localhost:8080` và đăng nhập lại.

---

## 5. Các lệnh KHÔNG ĐƯỢC CHẠY (sẽ mất dữ liệu)

| Lệnh / Thao tác | Hậu quả |
| :--- | :--- |
| `docker compose down -v` hoặc `--volumes` | Xóa sạch `cvat_cvat_db` và `cvat_cvat_data` |
| `docker volume rm` / `docker volume prune --all` / `docker system prune --volumes` | Xóa mất Volume chứa database CVAT |
| **Clean / Purge data** hoặc **Factory Reset** trong Docker Desktop | Xóa toàn bộ dữ liệu WSL2 chứa mọi Volume |
| Chạy `up -d` sai tên project (`-p <tên_khác>`) | Tạo bộ Volume mới rỗng khiến CVAT trông như mất hết Task *(dữ liệu cũ vẫn còn trong `cvat_cvat_db`, chỉ cần `down` project mới rồi chạy lại đúng `-p cvat`)* |

---

## 6. Kiểm tra nhanh & sao lưu dự phòng

### Kiểm tra Volume và thư mục mount
```powershell
docker volume ls --filter "name=cvat"
docker exec cvat_server ls /home/django/share
```

### Sao lưu database PostgreSQL ra ổ cứng (PowerShell 5.1)
Dump ngay trong container rồi `docker cp` ra máy (không dùng `>` trực tiếp trong PowerShell 5.1 để tránh lỗi mã hóa UTF-16):

```powershell
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$outDir = "d:\object_dectection_tracking\data\annotations\cvat_backups"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
docker exec cvat_db pg_dump -U root -d cvat -F c -f /tmp/cvat_db_backup.dump
docker cp cvat_db:/tmp/cvat_db_backup.dump "$outDir\cvat_db_$ts.dump"
docker exec cvat_db rm -f /tmp/cvat_db_backup.dump
```

Ngoài ra có thể sao lưu từng Task ngay trên web CVAT: **Tasks → dấu 3 chấm (`Actions`) → Backup Task** (tải file `.zip`).

---

## 7. Lỗi hay gặp

- **CMD báo `no configuration file provided: not found`:** thiếu `/d` khi chuyển sang ổ `D:`. Chạy `cd /d d:\object_dectection_tracking\.cvat` trước.
- **Vào `http://localhost:8080` báo `502 Bad Gateway` hoặc `404`:** `cvat_server` cần khoảng 20–40 giây sau khi `Up` để khởi động Django; chờ một chút rồi `F5`, hoặc xem log bằng `docker logs --tail 50 cvat_server`.
- **Docker Engine chưa chạy:** mở Docker Desktop và chờ `Engine running`.

---

## 8. Quy ước Git

Thư mục `.cvat/` và các bản sao lưu CVAT (`data/annotations/cvat_backups/`, `data/processed/visdrone_custom/cvat_backups/`) được bỏ qua trong [`.gitignore`](../../.gitignore). Chỉ giữ file hướng dẫn này, ảnh/nhãn đã xuất và các script trong `tools/` trên Git.
