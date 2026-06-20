"""
QR Finder - Tìm QR giống/tương tự ảnh mẫu qua Camera
=====================================================
Chức năng:
  - Chọn thư mục chứa ảnh QR mẫu (để "học")
  - Chọn camera đang kết nối với máy
  - Quét QR trực tiếp từ camera
  - So sánh QR quét được với các ảnh mẫu theo % giống
  - Chỉnh mức độ giống (ngưỡng) bằng thanh trượt
  - Khi tìm thấy QR khớp -> hiển thị khung xanh + thông báo
    (đây là bước nền cho việc gắn hành động auto-click sau này)

Cài thư viện cần thiết (mở Command Prompt / Terminal và chạy):
    pip install opencv-python pillow imagehash numpy pyzbar

Chạy chương trình:
    python qr_finder.py
"""

import os
import json
import threading
import time
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    import imagehash
except ImportError:
    imagehash = None

try:
    from pyzbar.pyzbar import decode as zbar_decode
except Exception:
    zbar_decode = None

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qr_finder_config.json")


def load_config():
    """Đọc file cấu hình đã lưu (nếu có)."""
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_config(data):
    """Ghi cấu hình hiện tại ra file."""
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


# ----------------------------------------------------------------------
# Phần xử lý logic (không liên quan giao diện)
# ----------------------------------------------------------------------

class ReferenceLibrary:
    """Lưu trữ và so sánh các ảnh QR mẫu (thư mục train)."""

    def __init__(self):
        self.entries = []  # list of dict: {path, hash, text}

    def clear(self):
        self.entries.clear()

    def load_folder(self, folder_path, log_callback=None):
        """Đọc toàn bộ ảnh trong thư mục, tính hash & (nếu có) giải mã QR."""
        self.clear()
        valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_ext)]

        if not files:
            if log_callback:
                log_callback("Không tìm thấy ảnh nào trong thư mục đã chọn.")
            return 0

        detector = cv2.QRCodeDetector()
        for fname in files:
            fpath = os.path.join(folder_path, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue

            text = ""
            crop = img
            try:
                dets = detect_qr_codes(img, detector)
                if dets:
                    pts, text = dets[0]
                    crop = warp_qr_region(img, pts)
            except Exception:
                pass

            h = compute_hash(crop)
            self.entries.append({"path": fpath, "name": fname, "hash": h, "text": text})

            if log_callback:
                tag = f"(giải mã: {text[:30]})" if text else "(không giải mã được nội dung, chỉ so ảnh)"
                log_callback(f"  + Đã học: {fname} {tag}")

        return len(self.entries)

    def best_match(self, query_hash, query_text=""):
        """Trả về (entry, similarity_percent) khớp tốt nhất, hoặc (None, 0)."""
        if not self.entries or query_hash is None:
            return None, 0.0

        best_entry = None
        best_sim = -1.0
        for entry in self.entries:
            sim = hash_similarity_percent(query_hash, entry["hash"])
            # Nếu nội dung QR giải mã được trùng nhau tuyệt đối -> ưu tiên 100%
            if query_text and entry["text"] and query_text == entry["text"]:
                sim = 100.0
            if sim > best_sim:
                best_sim = sim
                best_entry = entry
        return best_entry, best_sim


def compute_hash(cv_img):
    """Tính perceptual hash (phash) của ảnh OpenCV (BGR)."""
    if imagehash is None:
        return None
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    return imagehash.phash(pil_img, hash_size=16)


def hash_similarity_percent(h1, h2):
    """Chuyển khoảng cách Hamming giữa 2 hash thành % giống nhau."""
    if h1 is None or h2 is None:
        return 0.0
    max_bits = len(h1.hash) ** 2  # phash hash_size=16 -> 256 bits
    dist = h1 - h2
    sim = (1 - dist / max_bits) * 100
    return max(0.0, min(100.0, sim))


def warp_qr_region(img, points):
    """Cắt và làm phẳng (perspective warp) vùng QR theo 4 góc points."""
    pts = points.astype(np.float32)
    side = 300
    dst = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(img, M, (side, side))
    return warped


def detect_qr_codes(frame, cv2_detector):
    """Tìm VỊ TRÍ của tất cả các ô QR trong khung hình, BẤT KỂ có giải mã
    được nội dung hay không (mã bị mờ/rách góc/che một phần vẫn được khoanh
    vùng). Nội dung text (nếu đọc được) chỉ dùng thêm để so khớp chính xác
    hơn, không bắt buộc phải có.

    Trả về list các (4 điểm góc, text hoặc "" nếu không đọc được).
    """
    detections = []  # list[ [pts(4x2 float32), text] ]

    # Bước 1: tìm vị trí mọi ô QR bằng cv2.detectMulti - hàm này chỉ dựa vào
    # hình dạng 3 ô vuông góc đặc trưng của QR để định vị, KHÔNG cần giải mã
    # được mới nhận diện, nên QR lỗi/mờ/che vẫn được khoanh vùng bình thường.
    try:
        ok, points = cv2_detector.detectMulti(frame)
    except Exception:
        ok, points = False, None

    if ok and points is not None:
        for pts in points:
            detections.append([pts.astype(np.float32), ""])

    # Bước 2: cố gắng đọc thêm nội dung text bằng pyzbar (đọc tốt hơn cv2),
    # gán vào vị trí gần nhất đã tìm được ở bước 1; nếu pyzbar thấy 1 mã mà
    # bước 1 lại bỏ sót vị trí thì vẫn thêm vào danh sách luôn.
    if zbar_decode is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        try:
            results = zbar_decode(gray)
        except Exception:
            results = []
        for r in results:
            try:
                text = r.data.decode("utf-8", errors="ignore")
            except Exception:
                text = ""
            poly = r.polygon
            if poly and len(poly) == 4:
                pts = np.array([[p.x, p.y] for p in poly], dtype=np.float32)
            else:
                x, y, w, h = r.rect
                pts = np.array(
                    [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32
                )
            center = pts.reshape(-1, 2).mean(axis=0)
            matched = False
            for det in detections:
                d_center = det[0].reshape(-1, 2).mean(axis=0)
                if float(np.linalg.norm(d_center - center)) < 60:
                    det[1] = text  # gán nội dung vào vị trí đã có
                    matched = True
                    break
            if not matched:
                detections.append([pts, text])

    # Dự phòng: nếu cv2 không hỗ trợ detectMulti hoặc không thấy gì cả,
    # quay lại detectAndDecodeMulti như phương án cuối.
    if not detections:
        try:
            ok2, decoded_info, points2, _ = cv2_detector.detectAndDecodeMulti(frame)
        except Exception:
            ok2, decoded_info, points2 = False, [], None
        if ok2 and points2 is not None:
            for i, pts in enumerate(points2):
                text = decoded_info[i] if decoded_info and i < len(decoded_info) else ""
                detections.append([pts.astype(np.float32), text])

    return [(pts, text) for pts, text in detections]


def list_available_cameras(max_check=5):
    """Dò các camera index khả dụng (0..max_check-1)."""
    available = []
    for idx in range(max_check):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW if os.name == "nt" else 0)
        if cap is not None and cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(idx)
            cap.release()
    if not available:
        available = [0]
    return available


# ----------------------------------------------------------------------
# Luồng quét camera (chạy nền, không làm đơ giao diện)
# ----------------------------------------------------------------------

class CameraWorker(threading.Thread):
    # Khoảng thời gian (giây) giữ lại khung cuối cùng khi mất dấu QR tạm thời,
    # giúp khung không bị nhấp nháy liên tục.
    PERSIST_SECONDS = 0.4
    # Hệ số làm mượt vị trí khung (0 = không đổi, 1 = nhảy ngay theo khung mới).
    # Tăng lên để khung bám sát vị trí thật nhanh hơn (đỡ trễ/lệch).
    SMOOTH_ALPHA = 0.7
    # Khoảng cách tâm tối đa (pixel) để coi 2 lần phát hiện là cùng 1 mã QR.
    MAX_CENTER_JUMP = 120
    # Giảm khung hình về độ rộng này trước khi quét QR để tăng tốc xử lý
    # (vẫn hiển thị video gốc đầy đủ, chỉ phần dò QR chạy trên ảnh nhỏ hơn).
    DETECT_WIDTH = 640
    # Chỉ tính lại % giống mỗi N khung hình (việc này tốn CPU nhất), còn vị
    # trí khung vẫn cập nhật MỖI khung hình nên không bị trễ/giật.
    HASH_REFRESH_EVERY = 3

    def __init__(self, cam_index, ref_lib: ReferenceLibrary, threshold_getter, frame_queue: queue.Queue):
        super().__init__(daemon=True)
        self.cam_index = cam_index
        self.ref_lib = ref_lib
        self.threshold_getter = threshold_getter
        self.frame_queue = frame_queue
        self._stop_flag = threading.Event()
        self.detector = cv2.QRCodeDetector()

        # Danh sách các "track" - mỗi track theo dõi 1 mã QR riêng biệt,
        # cho phép bám nhiều mã QR song song cùng lúc trong khung hình.
        # Mỗi track: {smoothed_pts, last_seen_ts, sim, entry, text}
        self._tracks = []

    def stop(self):
        self._stop_flag.set()

    @staticmethod
    def _center(pts):
        return pts.reshape(-1, 2).mean(axis=0)

    def _match_tracks_to_detections(self, detections, now):
        """Gán từng QR phát hiện được trong khung hình hiện tại vào track gần
        nhất (nếu có), tạo track mới nếu là mã QR chưa từng thấy, để có thể
        theo dõi NHIỀU mã QR song song ổn định qua từng khung hình."""
        unmatched_tracks = list(range(len(self._tracks)))
        unmatched_dets = list(range(len(detections)))
        pairs = []  # (dist, track_idx, det_idx)

        for ti in unmatched_tracks:
            t_center = self._center(self._tracks[ti]["smoothed_pts"])
            for di in unmatched_dets:
                d_center = self._center(detections[di][0])
                dist = float(np.linalg.norm(t_center - d_center))
                if dist <= self.MAX_CENTER_JUMP:
                    pairs.append((dist, ti, di))

        pairs.sort(key=lambda p: p[0])
        assigned_tracks = set()
        assigned_dets = set()
        for dist, ti, di in pairs:
            if ti in assigned_tracks or di in assigned_dets:
                continue
            assigned_tracks.add(ti)
            assigned_dets.add(di)
            pts, text = detections[di]
            track = self._tracks[ti]
            a = self.SMOOTH_ALPHA
            track["smoothed_pts"] = a * pts + (1 - a) * track["smoothed_pts"]
            track["last_seen_ts"] = now
            track["text"] = text

        # Mã QR mới chưa khớp với track nào -> tạo track mới
        for di in unmatched_dets:
            if di in assigned_dets:
                continue
            pts, text = detections[di]
            self._tracks.append({
                "smoothed_pts": pts,
                "last_seen_ts": now,
                "sim": 0.0,
                "entry": None,
                "text": text,
                "frame_count": 0,
            })

        # Dọn các track quá lâu không thấy lại (mất dấu hẳn)
        self._tracks = [t for t in self._tracks if (now - t["last_seen_ts"]) <= self.PERSIST_SECONDS]

    def run(self):
        cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW if os.name == "nt" else 0)
        if not cap.isOpened():
            self.frame_queue.put(("error", "Không mở được camera đã chọn."))
            return

        # Yêu cầu camera tự trả khung hình nhỏ & FPS cao ngay từ đầu, thay vì
        # capture full HD rồi mới thu nhỏ bằng phần mềm (rất tốn) -> nhanh hơn.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # giảm độ trễ (không phải camera nào cũng hỗ trợ)
        except Exception:
            pass

        while not self._stop_flag.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            display_frame = frame.copy()
            matches = []
            now = time.time()

            # Quét trên bản thu nhỏ để tăng tốc, rồi quy đổi toạ độ về ảnh gốc
            h0, w0 = frame.shape[:2]
            if w0 > self.DETECT_WIDTH:
                scale = self.DETECT_WIDTH / w0
                small = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
            else:
                scale = 1.0
                small = frame

            raw_detections = detect_qr_codes(small, self.detector)
            detections = [(pts / scale, text) for pts, text in raw_detections] if scale != 1.0 else raw_detections

            self._match_tracks_to_detections(detections, now)

            threshold = self.threshold_getter()
            for track in self._tracks:
                
                if track["last_seen_ts"] == now:
                    track["frame_count"] += 1
                    need_refresh = (track["entry"] is None and track["sim"] == 0.0) or \
                        (track["frame_count"] % self.HASH_REFRESH_EVERY == 0)
                    if need_refresh:
                        try:
                            crop = warp_qr_region(frame, track["smoothed_pts"])
                            q_hash = compute_hash(crop)
                            entry, sim = self.ref_lib.best_match(q_hash, track["text"])
                            track["entry"], track["sim"] = entry, sim
                        except Exception:
                            pass

                is_match = track["entry"] is not None and track["sim"] >= threshold
                color = (0, 200, 0) if is_match else (0, 165, 255)
                poly = track["smoothed_pts"].astype(int)
                cv2.polylines(display_frame, [poly], True, color, 3)
                label = f"{track['sim']:.0f}%"
                if track["entry"]:
                    label += f" - {track['entry']['name']}"
                x, y = poly[0]
                cv2.putText(display_frame, label, (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if is_match:
                    matches.append({
                        "name": track["entry"]["name"],
                        "similarity": track["sim"],
                        "text": track["text"],
                    })

            self.frame_queue.put(("frame", display_frame, matches))

        cap.release()


# ----------------------------------------------------------------------
# Giao diện chính
# ----------------------------------------------------------------------

class QRFinderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("QR Finder")
        self.root.geometry("980x680")
        self.root.minsize(860, 600)

        self.ref_lib = ReferenceLibrary()
        self.cam_worker = None
        self.frame_queue = queue.Queue(maxsize=2)
        self.config_data = load_config()
        self.threshold_var = tk.IntVar(value=self.config_data.get("threshold", 85))
        self.train_folder = tk.StringVar(value=self.config_data.get("train_folder") or "(chưa chọn)")
        self.cam_choices = []
        self.last_match_time = 0

        self._build_ui()
        self._apply_saved_config()
        self._poll_queue()

    # ---------------- UI layout ----------------
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(side=tk.TOP, fill=tk.X)

        # Hàng 1: chọn thư mục train
        row1 = ttk.Frame(top)
        row1.pack(fill=tk.X, pady=4)
        ttk.Button(row1, text="1. Chọn thư mục ảnh mẫu", command=self.choose_folder).pack(side=tk.LEFT)
        ttk.Label(row1, textvariable=self.train_folder, foreground="#0a5").pack(side=tk.LEFT, padx=10)

        # Hàng 2: chọn camera + nút start/stop
        row2 = ttk.Frame(top)
        row2.pack(fill=tk.X, pady=4)
        ttk.Label(row2, text="2. Camera:").pack(side=tk.LEFT)
        self.cam_combo = ttk.Combobox(row2, state="readonly", width=10)
        self.cam_combo.pack(side=tk.LEFT, padx=6)
        self.cam_combo.bind("<<ComboboxSelected>>", lambda e: self._save_current_config())
        ttk.Button(row2, text="Dò camera", command=self.refresh_cameras).pack(side=tk.LEFT, padx=4)

        self.start_btn = ttk.Button(row2, text="▶ Bắt đầu quét", command=self.start_scan)
        self.start_btn.pack(side=tk.LEFT, padx=20)
        self.stop_btn = ttk.Button(row2, text="■ Dừng", command=self.stop_scan, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT)

        # Hàng 3: mức độ giống
        row3 = ttk.Frame(top)
        row3.pack(fill=tk.X, pady=4)
        ttk.Label(row3, text="3. Mức độ giống yêu cầu:").pack(side=tk.LEFT)
        self.threshold_label = ttk.Label(row3, text="85%")
        scale = ttk.Scale(row3, from_=0, to=100, orient=tk.HORIZONTAL,
                           variable=self.threshold_var, command=self._on_threshold_change, length=250)
        scale.pack(side=tk.LEFT, padx=8)
        self.threshold_label.pack(side=tk.LEFT)
        

        # Khu vực video
        mid = ttk.Frame(self.root)
        mid.pack(fill=tk.BOTH, expand=True, padx=10)
        self.video_label = ttk.Label(mid, background="#222")
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Trạng thái khớp
        self.status_var = tk.StringVar(value="Chưa quét.")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, font=("Segoe UI", 12, "bold"),
                                foreground="#c00", padding=8)
        status_bar.pack(fill=tk.X)

        # Log
        log_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        log_frame.pack(fill=tk.BOTH, expand=False)
        ttk.Label(log_frame, text="Nhật ký:").pack(anchor=tk.W)
        self.log_text = tk.Text(log_frame, height=6, state=tk.DISABLED)
        self.log_text.pack(fill=tk.X)

        self.refresh_cameras()

    def _on_threshold_change(self, _evt=None):
        self.threshold_label.config(text=f"{self.threshold_var.get()}%")
        self._save_current_config()

    def log(self, msg):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    # ---------------- Cấu hình đã lưu ----------------
    def _apply_saved_config(self):
        """Nạp lại lựa chọn lần trước: thư mục mẫu + camera."""
        folder = self.config_data.get("train_folder")
        if folder and os.path.isdir(folder):
            self.log(f"Tự động nạp lại thư mục ảnh mẫu đã lưu: {folder}")
            self.ref_lib.load_folder(folder, log_callback=self.log)
            self.log(f"=> Đã học xong {len(self.ref_lib.entries)} ảnh mẫu.")

        saved_cam = self.config_data.get("camera_index")
        if saved_cam is not None and saved_cam in self.cam_choices:
            pos = self.cam_choices.index(saved_cam)
            self.cam_combo.current(pos)

    def _save_current_config(self):
        idx_in_list = self.cam_combo.current()
        cam_index = self.cam_choices[idx_in_list] if 0 <= idx_in_list < len(self.cam_choices) else None
        folder = self.train_folder.get()
        save_config({
            "train_folder": folder if folder and folder != "(chưa chọn)" else None,
            "camera_index": cam_index,
            "threshold": self.threshold_var.get(),
        })

    # ---------------- Hành động ----------------
    def choose_folder(self):
        folder = filedialog.askdirectory(title="Chọn thư mục chứa ảnh QR mẫu")
        if not folder:
            return
        self.train_folder.set(folder)
        self.log(f"Đang học từ thư mục: {folder}")
        count = self.ref_lib.load_folder(folder, log_callback=self.log)
        self.log(f"=> Đã học xong {count} ảnh mẫu.")
        self._save_current_config()
        if imagehash is None:
            messagebox.showwarning(
                "Thiếu thư viện",
                "Chưa cài thư viện 'imagehash'.\nChạy lệnh: pip install imagehash"
            )

    def refresh_cameras(self):
        self.log("Đang dò camera...")
        self.cam_choices = list_available_cameras()
        self.cam_combo["values"] = [f"Camera {i}" for i in self.cam_choices]
        if self.cam_choices:
            self.cam_combo.current(0)
        self.log(f"Tìm thấy camera: {self.cam_choices}")

    def start_scan(self):
        if not self.ref_lib.entries:
            if not messagebox.askyesno("Chưa có ảnh mẫu",
                                        "Bạn chưa chọn thư mục ảnh mẫu, vẫn muốn quét thử không?"):
                return
        if not self.cam_choices:
            messagebox.showerror("Lỗi", "Không có camera nào khả dụng.")
            return

        idx_in_list = self.cam_combo.current()
        cam_index = self.cam_choices[idx_in_list if idx_in_list >= 0 else 0]

        self.cam_worker = CameraWorker(
            cam_index=cam_index,
            ref_lib=self.ref_lib,
            threshold_getter=lambda: self.threshold_var.get(),
            frame_queue=self.frame_queue,
        )
        self.cam_worker.start()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set("Đang quét...")
        self.log(f"Bắt đầu quét với Camera {cam_index}")

    def stop_scan(self):
        if self.cam_worker:
            self.cam_worker.stop()
            self.cam_worker = None
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("Đã dừng.")
        self.log("Đã dừng quét.")

    # ---------------- Vòng lặp cập nhật giao diện ----------------
    def _poll_queue(self):
        try:
            while True:
                item = self.frame_queue.get_nowait()
                if item[0] == "error":
                    messagebox.showerror("Lỗi camera", item[1])
                    self.stop_scan()
                elif item[0] == "frame":
                    _, frame, matches = item
                    self._show_frame(frame)
                    if matches:
                        parts = []
                        for m in matches:
                            p = f"{m['name']} ({m['similarity']:.0f}%)"
                            if m["text"]:
                                p += f" [{m['text']}]"
                            parts.append(p)
                        self.status_var.set("✔ KHỚP " + str(len(matches)) + " mã: " + "  |  ".join(parts))
                    else:
                        self.status_var.set("Đang quét... chưa tìm thấy QR khớp.")
        except queue.Empty:
            pass
        finally:
            self.root.after(20, self._poll_queue)

    def _show_frame(self, cv_frame):
        rgb = cv2.cvtColor(cv_frame, cv2.COLOR_BGR2RGB)
        # scale to fit label width while keeping aspect ratio
        label_w = max(self.video_label.winfo_width(), 480)
        h, w = rgb.shape[:2]
        scale = label_w / w
        new_size = (label_w, int(h * scale))
        try:
            rgb = cv2.resize(rgb, new_size)
        except Exception:
            pass
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk  # giữ tham chiếu, tránh bị garbage-collected
        self.video_label.configure(image=imgtk)

    def on_close(self):
        self.stop_scan()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = QRFinderApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()