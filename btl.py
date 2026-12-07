import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog


# ============================================================
# 0. CHỌN ẢNH TỪ MÁY
# ============================================================
def chon_anh():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Chọn ảnh",
        filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Tất cả", "*.*")],
    )
    root.destroy()
    return path


# ============================================================
# 1. ĐỌC ẢNH -> THU NHỎ -> ẢNH XÁM
# ============================================================
def doc_anh_xam(path, size=(256, 256)):
    img = plt.imread(path).astype(np.float64)
    if img.max() <= 1.0:
        img = img * 255.0
    if img.ndim == 2:
        img = np.stack((img, img, img), axis=-1)
    img = img[:, :, :3]

    nh, nw = size
    oh, ow, _ = img.shape
    nho = np.zeros((nh, nw, 3))
    for y in range(nh):
        for x in range(nw):
            nho[y, x] = img[int(y * oh / nh), int(x * ow / nw)]

    h, w, _ = nho.shape
    xam = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            r, g, b = nho[y, x]
            xam[y, x] = 0.299 * r + 0.587 * g + 0.114 * b
    return nho.astype(np.uint8), xam


# ============================================================
# 2. DFT / IDFT 2D DẠNG MA TRẬN:  F = W_h @ f @ W_w^T
# ============================================================
def dft2d(f, nghich=False):
    h, w = f.shape
    dau = 1j if nghich else -1j
    k_h = np.arange(h).reshape(h, 1)
    n_h = np.arange(h).reshape(1, h)
    W_h = np.exp(dau * 2 * np.pi * k_h * n_h / h)
    k_w = np.arange(w).reshape(w, 1)
    n_w = np.arange(w).reshape(1, w)
    W_w = np.exp(dau * 2 * np.pi * k_w * n_w / w)
    F = W_h @ f @ W_w.T
    return F / (h * w) if nghich else F


# ============================================================
# 3. DỊCH TÂM PHỔ (fftshift / ifftshift)
# ============================================================
def dich_tam(F, nghich=False):
    h, w = F.shape
    sy = (h + 1) // 2 if nghich else h // 2
    sx = (w + 1) // 2 if nghich else w // 2
    out = np.zeros_like(F)
    for y in range(h):
        for x in range(w):
            out[(y + sy) % h, (x + sx) % w] = F[y, x]
    return out


# ============================================================
# 4. BỘ LỌC THÔNG CAO IDEAL
#    H = 0 nếu D <= D0 ; H = 1 nếu D > D0
# ============================================================
def tao_ideal_hpf(h, w, d0):
    H = np.zeros((h, w))
    cy, cx = h // 2, w // 2
    for u in range(h):
        for v in range(w):
            D = np.sqrt((u - cy) ** 2 + (v - cx) ** 2)
            H[u, v] = 1.0 if D > d0 else 0.0
    return H


def ideal_hpf_dap_ung(xam, d0):
    h, w = xam.shape
    F = dich_tam(dft2d(xam))
    H = tao_ideal_hpf(h, w, d0)
    G = F * H
    g = dft2d(dich_tam(G, nghich=True), nghich=True)
    dap_ung = np.abs(np.real(g))
    pho_log = np.log1p(np.abs(F))
    return H, pho_log, dap_ung


# ============================================================
# 5. SOBEL: độ lớn gradient = sqrt(Gx^2 + Gy^2)
#    Mép ảnh: giới hạn chỉ số (lặp lại pixel mép) để không sinh biên giả
# ============================================================
def sobel_dap_ung(xam):
    h, w = xam.shape
    Kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    Ky = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    mag = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            gx = gy = 0.0
            for i in range(3):
                for j in range(3):
                    yy = min(max(y + i - 1, 0), h - 1)
                    xx = min(max(x + j - 1, 0), w - 1)
                    p = xam[yy, xx]
                    gx += p * Kx[i][j]
                    gy += p * Ky[i][j]
            mag[y, x] = np.sqrt(gx * gx + gy * gy)
    return mag


# ============================================================
# 6. NGƯỠNG HÓA
# ============================================================
def nguong_hoa(dap_ung, T):
    h, w = dap_ung.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            if dap_ung[y, x] >= T:
                out[y, x] = 255
    return out


def chon_nguong_theo_ti_le(dap_ung, ti_le):
    """Chọn T sao cho ~ti_le% pixel là biên (dùng chung cho cả 2 phương pháp)."""
    v = np.sort(dap_ung.flatten())
    vi_tri = int(len(v) * (1 - ti_le / 100.0))
    return v[min(vi_tri, len(v) - 1)]


# ============================================================
# 7. NHIỄU GAUSSIAN (Box-Muller)
# ============================================================
def them_nhieu(xam, sigma, seed=42):
    rng = np.random.default_rng(seed)
    h, w = xam.shape
    out = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            u1 = max(rng.random(), 1e-12)
            u2 = rng.random()
            z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
            out[y, x] = min(max(xam[y, x] + sigma * z, 0.0), 255.0)
    return out


# ============================================================
# 8. ĐỘ RÕ ĐƯỜNG BIÊN: đếm thành phần liên thông (8 láng giềng)
#    - Ít thành phần + mỗi thành phần lớn  => biên liền nét
#    - Nhiều thành phần nhỏ                => biên đứt đoạn / lẫn điểm rời rạc
# ============================================================
def do_ro_bien(bien):
    h, w = bien.shape
    da_tham = np.zeros((h, w), dtype=bool)
    so_tp = 0
    for y in range(h):
        for x in range(w):
            if bien[y, x] > 0 and not da_tham[y, x]:
                so_tp += 1
                ngan_xep = [(y, x)]
                da_tham[y, x] = True
                while ngan_xep:
                    cy, cx = ngan_xep.pop()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w:
                                if bien[ny, nx] > 0 and not da_tham[ny, nx]:
                                    da_tham[ny, nx] = True
                                    ngan_xep.append((ny, nx))
    so_pixel = int(np.count_nonzero(bien))
    kich_thuoc_tb = so_pixel / max(so_tp, 1)
    return so_tp, kich_thuoc_tb


# ============================================================
# 9. ĐỘ NHẠY NHIỄU: so biên ảnh nhiễu với biên ảnh sạch
# ============================================================
def danh_gia(sach, nhieu):
    a = sach > 0
    b = nhieu > 0
    TP = np.count_nonzero(a & b)
    FP = np.count_nonzero(~a & b)
    FN = np.count_nonzero(a & ~b)
    P = TP / max(TP + FP, 1)
    R = TP / max(TP + FN, 1)
    F1 = 2 * P * R / max(P + R, 1e-12)
    return P, R, F1


# ============================================================
# CHƯƠNG TRÌNH CHÍNH
# ============================================================
if __name__ == "__main__":
    SIZE = (256, 256)
    D0 = 30.0                  # bán kính cắt của Ideal HPF
    TI_LE_BIEN = 10.0          # % pixel biên trên ảnh sạch (cùng cho 2 phương pháp)
    SIGMAS = [10, 18, 30]      # các mức nhiễu Gaussian
    SIGMA_HIEN_THI = 18        # mức nhiễu dùng để vẽ hình

    path = chon_anh()
    if not path:
        raise SystemExit("Bạn chưa chọn ảnh.")
    print("Ảnh:", path)

    rgb, xam = doc_anh_xam(path, SIZE)

    # ---- Ảnh sạch ----
    H, pho, ih_c = ideal_hpf_dap_ung(xam, D0)
    sb_c = sobel_dap_ung(xam)
    T_ih = chon_nguong_theo_ti_le(ih_c, TI_LE_BIEN)
    T_sb = chon_nguong_theo_ti_le(sb_c, TI_LE_BIEN)
    bien_ih_sach = nguong_hoa(ih_c, T_ih)
    bien_sb_sach = nguong_hoa(sb_c, T_sb)

    print(f"\nNgưỡng: Ideal = {T_ih:.1f} | Sobel = {T_sb:.1f} (cùng ~{TI_LE_BIEN}% pixel biên)")

    # ---- Độ rõ đường biên (ảnh sạch) ----
    tp_i, kt_i = do_ro_bien(bien_ih_sach)
    tp_s, kt_s = do_ro_bien(bien_sb_sach)
    print("\n=== ĐỘ RÕ ĐƯỜNG BIÊN (ảnh sạch) ===")
    print(f"{'':8s}{'Số đoạn biên':>14s}{'Pixel/đoạn TB':>16s}")
    print(f"{'Ideal':8s}{tp_i:14d}{kt_i:16.1f}")
    print(f"{'Sobel':8s}{tp_s:14d}{kt_s:16.1f}")

    # ---- Độ nhạy nhiễu: GIỮ NGUYÊN ngưỡng của ảnh sạch ----
    print("\n=== ĐỘ NHẠY NHIỄU (so với biên ảnh sạch) ===")
    print(f"{'sigma':>6s} | {'Ideal P':>8s}{'R':>7s}{'F1':>7s} | {'Sobel P':>8s}{'R':>7s}{'F1':>7s}")
    hien_thi = {}
    for s in SIGMAS:
        xam_n = them_nhieu(xam, s)
        _, _, ih_n = ideal_hpf_dap_ung(xam_n, D0)
        sb_n = sobel_dap_ung(xam_n)
        b_ih = nguong_hoa(ih_n, T_ih)
        b_sb = nguong_hoa(sb_n, T_sb)
        Pi, Ri, Fi = danh_gia(bien_ih_sach, b_ih)
        Ps, Rs, Fs = danh_gia(bien_sb_sach, b_sb)
        print(f"{s:6d} | {Pi:8.3f}{Ri:7.3f}{Fi:7.3f} | {Ps:8.3f}{Rs:7.3f}{Fs:7.3f}")
        if s == SIGMA_HIEN_THI:
            hien_thi = dict(xam_n=xam_n, b_ih=b_ih, b_sb=b_sb, Fi=Fi, Fs=Fs)

    # ---- Hình ----
    ds_hinh = [
        (rgb, "1. Ảnh gốc", None),
        (pho, "2. Phổ Fourier (log)", "gray"),
        (H, f"3. Bộ lọc Ideal HPF (D0={D0:g})", "gray"),
        (ih_c, "4. Sau lọc & IDFT", "gray"),
        (bien_ih_sach, f"5. Biên Ideal ({tp_i} đoạn)", "gray"),
        (bien_sb_sach, f"6. Biên Sobel ({tp_s} đoạn)", "gray"),
        (hien_thi["xam_n"], f"7. Ảnh nhiễu (σ={SIGMA_HIEN_THI})", "gray"),
        (hien_thi["b_ih"], f"8. Ideal + nhiễu (F1={hien_thi['Fi']:.2f})", "gray"),
        (hien_thi["b_sb"], f"9. Sobel + nhiễu (F1={hien_thi['Fs']:.2f})", "gray"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, (im, tieu_de, cmap) in zip(axes.flat, ds_hinh):
        ax.imshow(im, cmap=cmap)
        ax.set_title(tieu_de)
        ax.axis("off")
    plt.tight_layout()
    plt.show()