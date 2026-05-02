import tkinter as tk
from tkinter import filedialog, messagebox
import math
import random
import os
try:
    from PIL import Image, ImageTk
except ImportError:
    messagebox.showerror("Erreur", "Installez Pillow : pip install pillow")
    raise SystemExit

# ═══════════════════════════════════════════════════════════
#  IMAGE FLOTTANTE  [0.0, 1.0]  - structure de base
# ═══════════════════════════════════════════════════════════

def img_from_pil(pil_img):
    """PIL Image -> liste 2D de float [0,1] en niveaux de gris"""
    pil_img = pil_img.convert("RGB")
    w, h = pil_img.width, pil_img.height
    data = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = pil_img.getpixel((x, y))
            data[y][x] = 0.2989*(r/255.0) + 0.5870*(g/255.0) + 0.1140*(b/255.0)
    return data, w, h

def img_to_pil(data, w, h):
    """liste 2D float -> PIL Image gris"""
    pil = Image.new("L", (w, h))
    pixels = []
    for y in range(h):
        for x in range(w):
            v = data[y][x]
            v = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
            pixels.append(int(v * 255))
    pil.putdata(pixels)
    return pil

def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else (hi if v > hi else v)

def copy_img(data, w, h):
    return [[data[y][x] for x in range(w)] for y in range(h)]

def new_img(w, h, val=0.0):
    return [[val] * w for _ in range(h)]

# ── Normalisation manuelle ──────────────────────────────────
def normalize(data, w, h):
    mn = data[0][0]; mx = data[0][0]
    for y in range(h):
        for x in range(w):
            if data[y][x] < mn: mn = data[y][x]
            if data[y][x] > mx: mx = data[y][x]
    if mx > mn:
        for y in range(h):
            for x in range(w):
                data[y][x] = (data[y][x] - mn) / (mx - mn)
    return data

# ── Padding par réplication ─────────────────────────────────
def pad_replicate(data, w, h, r):
    pw, ph = w + 2*r, h + 2*r
    out = [[0.0]*pw for _ in range(ph)]
    # Copier le centre
    for y in range(h):
        for x in range(w):
            out[y+r][x+r] = data[y][x]
    # Bords haut / bas
    for i in range(r):
        for x in range(w):
            out[i][x+r]       = data[0][x]
            out[h+r+i][x+r]   = data[h-1][x]
    # Bords gauche / droite
    for y in range(ph):
        for j in range(r):
            out[y][j]       = out[y][r]
            out[y][w+r+j]   = out[y][w+r-1]
    return out

# ── Convolution 2D manuelle ─────────────────────────────────
def conv2d(data, w, h, kernel, kh, kw):
    r = max(kh, kw) // 2
    pad = pad_replicate(data, w, h, r)
    out = new_img(w, h)
    for y in range(h):
        for x in range(w):
            s = 0.0
            for ky in range(kh):
                for kx in range(kw):
                    s += kernel[ky][kx] * pad[y+ky][x+kx]
            out[y][x] = s
    return out

# ── FFT 1D Cooley-Tukey ────────────────────────────────────
def fft1d(a, inv=False):
    n = len(a)
    # Bit-reversal
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    # Butterfly
    length = 2
    while length <= n:
        ang = 2 * math.pi / length * (-1 if inv else 1)
        wlen = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = complex(1, 0)
            for jj in range(length // 2):
                u = a[i + jj]
                v = a[i + jj + length//2] * w
                a[i + jj]             = u + v
                a[i + jj + length//2] = u - v
                w *= wlen
        length <<= 1
    if inv:
        for i in range(n):
            a[i] /= n

def next_pow2(n):
    p = 1
    while p < n: p <<= 1
    return p

# ── FFT 2D + fftshift ──────────────────────────────────────
def fft2d_shift(data, w, h):
    fw = next_pow2(w)
    fh = next_pow2(h)
    # Remplir le tableau complexe
    F = [[complex(0) for _ in range(fw)] for _ in range(fh)]
    for y in range(h):
        for x in range(w):
            F[y][x] = complex(data[y][x], 0)
    # FFT par lignes
    for y in range(fh):
        fft1d(F[y])
    # FFT par colonnes
    for x in range(fw):
        col = [F[y][x] for y in range(fh)]
        fft1d(col)
        for y in range(fh):
            F[y][x] = col[y]
    # fftshift
    hy, hx = fh//2, fw//2
    Fs = [[complex(0) for _ in range(fw)] for _ in range(fh)]
    for y in range(fh):
        for x in range(fw):
            Fs[(y+hy)%fh][(x+hx)%fw] = F[y][x]
    return Fs, fw, fh

def ifft2d_shift(F, fw, fh, ow, oh):
    # ifftshift
    hy, hx = fh//2, fw//2
    Fu = [[complex(0) for _ in range(fw)] for _ in range(fh)]
    for y in range(fh):
        for x in range(fw):
            Fu[(y+hy)%fh][(x+hx)%fw] = F[y][x]
    # IFFT par lignes
    for y in range(fh):
        fft1d(Fu[y], inv=True)
    # IFFT par colonnes
    for x in range(fw):
        col = [Fu[y][x] for y in range(fh)]
        fft1d(col, inv=True)
        for y in range(fh):
            Fu[y][x] = col[y]
    # Extraire partie réelle
    out = new_img(ow, oh)
    for y in range(oh):
        for x in range(ow):
            out[y][x] = Fu[y][x].real
    return out

def freq_filter(data, w, h, H_func, *args):
    F, fw, fh = fft2d_shift(data, w, h)
    for y in range(fh):
        for x in range(fw):
            dx = x - fw/2.0
            dy = y - fh/2.0
            d  = math.sqrt(dx*dx + dy*dy)
            F[y][x] *= H_func(d, *args)
    out = ifft2d_shift(F, fw, fh, w, h)
    return normalize(out, w, h)

# ── Morphologie manuelle ────────────────────────────────────
def morph_erode(data, w, h, r):
    sz = 2*r+1
    pad = pad_replicate(data, w, h, r)
    out = new_img(w, h)
    for y in range(h):
        for x in range(w):
            mn = 1e9
            for ky in range(sz):
                for kx in range(sz):
                    v = pad[y+ky][x+kx]
                    if v < mn: mn = v
            out[y][x] = mn
    return out

def morph_dilate(data, w, h, r):
    sz = 2*r+1
    pad = pad_replicate(data, w, h, r)
    out = new_img(w, h)
    for y in range(h):
        for x in range(w):
            mx = -1e9
            for ky in range(sz):
                for kx in range(sz):
                    v = pad[y+ky][x+kx]
                    if v > mx: mx = v
            out[y][x] = mx
    return out

# ── Gaussien lissage ────────────────────────────────────────
def build_gauss_kernel(sigma):
    r  = int(math.ceil(3.0 * sigma))
    kn = 2*r+1
    kern = [[0.0]*kn for _ in range(kn)]
    s = 0.0
    for ky in range(-r, r+1):
        for kx in range(-r, r+1):
            v = math.exp(-(ky*ky + kx*kx) / (2.0*sigma*sigma))
            kern[ky+r][kx+r] = v
            s += v
    for ky in range(kn):
        for kx in range(kn):
            kern[ky][kx] /= s
    return kern, kn

def gauss_smooth(data, w, h, sigma):
    kern, kn = build_gauss_kernel(sigma)
    return conv2d(data, w, h, kern, kn, kn)

# ── Log (Marr-Hildreth) ─────────────────────────────────────
def log_filter(data, w, h, sigma, seuil):
    r  = int(math.ceil(3.0*sigma))
    kn = 2*r+1
    kern = [[0.0]*kn for _ in range(kn)]
    sk = 0.0
    for ky in range(-r, r+1):
        for kx in range(-r, r+1):
            r2 = float(ky*ky + kx*kx)
            v  = (r2 - 2.0*sigma*sigma) / (sigma**4) * math.exp(-r2/(2.0*sigma*sigma))
            kern[ky+r][kx+r] = v
            sk += v
    mk = sk / (kn*kn)
    for ky in range(kn):
        for kx in range(kn):
            kern[ky][kx] -= mk
    ilog = conv2d(data, w, h, kern, kn, kn)
    out  = new_img(w, h)
    for y in range(1, h-1):
        for x in range(1, w-1):
            mx = -1e9; mn = 1e9
            for ky in range(-1, 2):
                for kx in range(-1, 2):
                    v = ilog[y+ky][x+kx]
                    if v > mx: mx = v
                    if v < mn: mn = v
            out[y][x] = 1.0 if (mx > seuil and mn < -seuil) else 0.0
    return out

# ── Generateur normal Box-Muller ────────────────────────────
def randn():
    u = (random.random() * (1 - 1e-10)) + 1e-10
    v = (random.random() * (1 - 1e-10)) + 1e-10
    return math.sqrt(-2.0*math.log(u)) * math.cos(2.0*math.pi*v)

# ═══════════════════════════════════════════════════════════
#  INTERFACE GRAPHIQUE
# ═══════════════════════════════════════════════════════════

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("TP Traitement d'Images")
        self.root.configure(bg="#1a1a2e")
        self.root.geometry("1120x660")

        self.img_orig   = None  # liste 2D float
        self.img_trt    = None
        self.w_orig = self.h_orig = 0
        self.w_trt  = self.h_trt  = 0
        self.pil_orig = None
        self.pil_trt  = None

        self._build_ui()
        self._build_menus()

    # ── UI ────────────────────────────────────────────────
    def _build_ui(self):
        # Barre titre
        tb = tk.Frame(self.root, bg="#0f3460", height=46)
        tb.pack(fill='x')
        tk.Label(tb, text="TP Traitement d'Images  |  Implémentation 100% Manuelle",
                 bg="#0f3460", fg="#e0e0e0",
                 font=("Consolas", 11, "bold")).pack(side='left', padx=16, pady=10)

        # Zone images
        main = tk.Frame(self.root, bg="#1a1a2e")
        main.pack(fill='both', expand=True, padx=10, pady=6)

        def make_panel(parent, title, color):
            f = tk.Frame(parent, bg="#16213e",
                         relief='flat', bd=1, highlightbackground=color,
                         highlightthickness=1)
            f.pack(side='left', fill='both', expand=True, padx=4)
            tk.Label(f, text=title, bg="#0f3460", fg=color,
                     font=("Consolas", 9, "bold"),
                     anchor='w').pack(fill='x', padx=0, pady=0)
            lbl = tk.Label(f, bg="#0d1b2a", text="Aucune image",
                           fg="#2a3a5e", font=("Consolas", 11))
            lbl.pack(fill='both', expand=True)
            return lbl

        self.lbl_orig = make_panel(main, "  Image Originale", "#90caf9")
        self.lbl_trt  = make_panel(main, "  Image Traitée",   "#a5d6a7")

        # Barre statut
        self.status = tk.StringVar(value="Prêt — Fichier > Ouvrir")
        tk.Label(self.root, textvariable=self.status,
                 bg="#0f3460", fg="#b0bec5",
                 font=("Consolas", 8), anchor='w', padx=10
                 ).pack(fill='x', side='bottom')

    def _build_menus(self):
        mb = tk.Menu(self.root, bg="#0f3460", fg="white",
                     activebackground="#1565c0", activeforeground="white",
                     font=("Segoe UI", 9))
        self.root.config(menu=mb)

        def m(parent):
            return tk.Menu(parent, tearoff=0, bg="#16213e", fg="white",
                           activebackground="#1565c0", activeforeground="white",
                           font=("Segoe UI", 9))

        # Fichier
        mF = m(mb); mb.add_cascade(label="Fichier", menu=mF)
        mF.add_command(label="Ouvrir",      command=self.ouvrir)
        mF.add_command(label="Enregistrer", command=self.enregistrer)
        mF.add_separator()
        mF.add_command(label="Quitter",     command=self.root.quit)

        # Opérations ponctuelles
        mOp = m(mb); mb.add_cascade(label="Opération ponctuelle", menu=mOp)
        mOp.add_command(label="Contraste",               command=self.contraste)
        mOp.add_command(label="Histogramme",             command=self.histogramme)
        mOp.add_command(label="Décalage Additif",        command=self.decalage)
        mOp.add_command(label="Inversion",               command=self.inversion)
        mOp.add_command(label="Seuillage",               command=self.seuillage)
        mOp.add_command(label="Mise à l'échelle",        command=self.echelle)

        # Bruit
        mBr = m(mb); mb.add_cascade(label="Bruit", menu=mBr)
        mBr.add_command(label="Gaussien",    command=self.bruit_gauss)
        mBr.add_command(label="Poivre & Sel",command=self.bruit_sp)

        # Filtres passe-bas
        mPB = m(mb); mb.add_cascade(label="Filtres passe-bas", menu=mPB)
        mLin = m(mPB); mPB.add_cascade(label="Filtres linéaires", menu=mLin)
        mMoy = m(mLin); mLin.add_cascade(label="Filtre Moyenneur", menu=mMoy)
        mMoy.add_command(label="Moyenneur 3×3", command=self.moy33)
        mMoy.add_command(label="Moyenneur 5×5", command=self.moy55)
        mGF = m(mLin); mLin.add_cascade(label="Filtre Gaussien", menu=mGF)
        mGF.add_command(label="Gaussien 3×3", command=self.gauss33)
        mGF.add_command(label="Gaussien 5×5", command=self.gauss55)
        mLin.add_command(label="Conique",     command=self.conique)
        mNL = m(mPB); mPB.add_cascade(label="Filtres non-linéaires", menu=mNL)
        mNL.add_command(label="Médian",    command=self.median)
        mNL.add_command(label="Adaptatif", command=self.adaptatif)

        # Filtres passe-haut
        mPH = m(mb); mb.add_cascade(label="Filtres passe-haut", menu=mPH)
        mPH.add_command(label="Gradient",              command=self.gradient)
        mPH.add_command(label="Sobel",                 command=self.sobel)
        mPH.add_command(label="Prewitt",               command=self.prewitt)
        mPH.add_command(label="Roberts",               command=self.roberts)
        mPH.add_command(label="Laplacien",             command=self.laplacien)
        mPH.add_command(label="Kirsch",                command=self.kirsch)
        mPH.add_command(label="Marr-Hildreth",         command=self.marr)
        mPH.add_command(label="Marr-Hildreth vs Sobel",command=self.marr_sobel)
        mPH.add_command(label="Canny",                 command=self.canny)

        # Filtrage fréquentiel
        mFF = m(mb); mb.add_cascade(label="Filtrage fréquentiel", menu=mFF)
        mFPB = m(mFF); mFF.add_cascade(label="Filtre Passe-Bas", menu=mFPB)
        mFPB.add_command(label="Idéal",       command=self.pb_ideal)
        mFPB.add_command(label="Butterworth", command=self.pb_butt)
        mFPH = m(mFF); mFF.add_cascade(label="Filtre Passe-Haut", menu=mFPH)
        mFPH.add_command(label="Idéal",       command=self.ph_ideal)
        mFPH.add_command(label="Butterworth", command=self.ph_butt)
        mFF.add_command(label="Rehaussement des HF",   command=self.rehausse)
        mFF.add_command(label="Filtre Passe-Bande",    command=self.passe_bande)
        mFF.add_command(label="Filtre Spectral Local", command=self.spectral)
        mFF.add_command(label="Filtre Rejet de Bande", command=self.rejet_bande)
        mFF.add_command(label="Filtre Homomorphique",  command=self.homomorphique)

        # Morphologie
        mMo = m(mb); mb.add_cascade(label="Morphologie", menu=mMo)
        mMo.add_command(label="Érosion",                command=self.erosion)
        mMo.add_command(label="Dilatation",             command=self.dilatation)
        mMo.add_command(label="Ouverture",              command=self.ouverture)
        mMo.add_command(label="Fermeture",              command=self.fermeture)
        mMo.add_command(label="Gradient Interne",       command=self.grad_int)
        mMo.add_command(label="Gradient Externe",       command=self.grad_ext)
        mMo.add_command(label="Gradient Morphologique", command=self.grad_morph)

    # ── Affichage ─────────────────────────────────────────
    def _show_lbl(self, lbl, pil_img):
        lbl.update_idletasks()
        W = lbl.winfo_width()  or 500
        H = lbl.winfo_height() or 420
        pil_img.thumbnail((W, H), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil_img)
        lbl.configure(image=tk_img, text="")
        lbl._img = tk_img  # garder référence

    def show_orig(self, pil_img):
        self.pil_orig = pil_img
        self._show_lbl(self.lbl_orig, pil_img.copy())

    def show_trt(self, data, w, h, title=""):
        self.img_trt = data
        self.w_trt = w; self.h_trt = h
        self.pil_trt = img_to_pil(data, w, h)
        self._show_lbl(self.lbl_trt, self.pil_trt.copy())
        self.status.set(title)

    def _check(self):
        if self.img_orig is None:
            messagebox.showerror("Erreur", "Veuillez ouvrir une image d'abord.")
            return False
        return True

    def ask(self, title, labels, defaults):
        dlg = tk.Toplevel(self.root)
        dlg.title(title)
        dlg.resizable(False, False)
        dlg.grab_set()
        dlg.configure(bg="#1a1a2e")
        entries = []
        for i, (lbl, dflt) in enumerate(zip(labels, defaults)):
            tk.Label(dlg, text=lbl, bg="#1a1a2e", fg="#e0e0e0",
                     font=("Segoe UI", 10)).grid(row=i, column=0,
                     padx=14, pady=6, sticky='w')
            e = tk.Entry(dlg, width=14, font=("Consolas", 10),
                         bg="#16213e", fg="#e0e0e0",
                         insertbackground="white")
            e.insert(0, str(dflt))
            e.grid(row=i, column=1, padx=14, pady=6)
            entries.append(e)
        result = []
        def ok():
            for e in entries: result.append(e.get())
            dlg.destroy()
        def cancel():
            dlg.destroy()
        bf = tk.Frame(dlg, bg="#1a1a2e")
        bf.grid(row=len(labels), column=0, columnspan=2, pady=10)
        tk.Button(bf, text="OK", width=8, command=ok,
                  bg="#1565c0", fg="white",
                  font=("Segoe UI", 9, "bold")).pack(side='left', padx=6)
        tk.Button(bf, text="Annuler", width=8, command=cancel,
                  bg="#333", fg="white",
                  font=("Segoe UI", 9)).pack(side='left', padx=6)
        dlg.wait_window()
        if not result: return None
        try:
            return [float(v) for v in result]
        except:
            return None

    # ── FICHIER ───────────────────────────────────────────
    def ouvrir(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("Tous", "*.*")])
        if not path: return
        try:
            pil = Image.open(path)
        except Exception as e:
            messagebox.showerror("Erreur", str(e)); return
        self.img_orig, self.w_orig, self.h_orig = img_from_pil(pil)
        self.show_orig(pil.convert("L"))
        self.status.set(f"Chargé : {os.path.basename(path)}  "
                        f"({self.w_orig}×{self.h_orig})")

    def enregistrer(self):
        if self.img_trt is None:
            messagebox.showerror("Erreur", "Aucune image traitée."); return
        path = filedialog.asksaveasfilename(defaultextension=".png",
            filetypes=[("PNG","*.png"),("JPEG","*.jpg"),("BMP","*.bmp")])
        if not path: return
        img_to_pil(self.img_trt, self.w_trt, self.h_trt).save(path)
        self.status.set("Enregistré : " + os.path.basename(path))

    # ── OPÉRATIONS PONCTUELLES ────────────────────────────
    def contraste(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        mn = d[0][0]; mx = d[0][0]
        for y in range(h):
            for x in range(w):
                if d[y][x] < mn: mn = d[y][x]
                if d[y][x] > mx: mx = d[y][x]
        p = self.ask("Contraste",
                     ["Valeur min (0-1) :", "Valeur max (0-1) :"],
                     [round(mn,4), round(mx,4)])
        if not p: return
        lo, hi = p
        if hi <= lo: messagebox.showerror("Erreur","Max > Min requis"); return
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                out[y][x] = clamp((d[y][x] - lo) / (hi - lo))
        self.show_trt(out, w, h, f"Contraste [{lo:.3f},{hi:.3f}]")

    def histogramme(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        # Calcul manuel de l'histogramme
        hist = [0] * 256
        for y in range(h):
            for x in range(w):
                idx = int(clamp(d[y][x]) * 255)
                hist[idx] += 1
        mh = max(hist)
        HW, HH = 512, 200
        out = new_img(HW, HH)
        for i in range(HW*HH):
            y2 = i // HW; x2 = i % HW
            out[y2][x2] = 0.95
        for bx in range(256):
            bar_h = int(hist[bx] / mh * (HH - 10)) if mh > 0 else 0
            for y2 in range(HH - bar_h, HH):
                if bx*2   < HW: out[y2][bx*2]   = 0.15
                if bx*2+1 < HW: out[y2][bx*2+1] = 0.15
        self.show_trt(out, HW, HH, "Histogramme")

    def decalage(self):
        if not self._check(): return
        p = self.ask("Décalage Additif", ["Valeur additive :"], [0.1])
        if not p: return
        val = p[0]; d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                out[y][x] = clamp(d[y][x] + val)
        self.show_trt(out, w, h, f"Décalage Additif = {val}")

    def inversion(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                out[y][x] = 1.0 - d[y][x]
        self.show_trt(out, w, h, "Inversion (Négatif)")

    def seuillage(self):
        if not self._check(): return
        p = self.ask("Seuillage", ["Seuil (0 à 1) :"], [0.5])
        if not p: return
        s = p[0]; d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                out[y][x] = 1.0 if d[y][x] >= s else 0.0
        self.show_trt(out, w, h, f"Seuillage (seuil={s})")

    def echelle(self):
        if not self._check(): return
        p = self.ask("Mise à l'échelle", ["Facteur :"], [1.5])
        if not p: return
        fv = p[0]; d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                out[y][x] = clamp(d[y][x] * fv)
        self.show_trt(out, w, h, f"Échelle ×{fv}")

    # ── BRUIT ─────────────────────────────────────────────
    def bruit_gauss(self):
        if not self._check(): return
        p = self.ask("Bruit Gaussien", ["Moyenne :", "Variance :"], [0, 0.01])
        if not p: return
        mu, sig = p; d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                out[y][x] = clamp(d[y][x] + mu + math.sqrt(sig) * randn())
        self.show_trt(out, w, h, f"Bruit Gaussien (m={mu},v={sig})")

    def bruit_sp(self):
        if not self._check(): return
        p = self.ask("Bruit Poivre & Sel", ["Densité (0-1) :"], [0.05])
        if not p: return
        dens = p[0]; d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = [[d[y][x] for x in range(w)] for y in range(h)]
        n = w * h
        nb = int(dens / 2 * n)
        pixels = [(random.randint(0,h-1), random.randint(0,w-1)) for _ in range(nb*2)]
        for i in range(nb):  out[pixels[i][0]][pixels[i][1]] = 0.0
        for i in range(nb, nb*2): out[pixels[i][0]][pixels[i][1]] = 1.0
        self.show_trt(out, w, h, f"Bruit Poivre & Sel (d={dens})")

    # ── FILTRES PASSE-BAS ─────────────────────────────────
    def _conv_and_show(self, kernel, kn, title):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = conv2d(d, w, h, kernel, kn, kn)
        for y in range(h):
            for x in range(w):
                out[y][x] = clamp(out[y][x])
        self.show_trt(out, w, h, title)

    def moy33(self):
        k = [[1/9]*3 for _ in range(3)]
        self._conv_and_show(k, 3, "Filtre Moyenneur 3×3")

    def moy55(self):
        k = [[1/25]*5 for _ in range(5)]
        self._conv_and_show(k, 5, "Filtre Moyenneur 5×5")

    def gauss33(self):
        raw = [[1,2,1],[2,4,2],[1,2,1]]
        s = 16.0
        k = [[raw[i][j]/s for j in range(3)] for i in range(3)]
        self._conv_and_show(k, 3, "Filtre Gaussien 3×3")

    def gauss55(self):
        raw = [[1,4,7,4,1],[4,16,26,16,4],[7,26,41,26,7],
               [4,16,26,16,4],[1,4,7,4,1]]
        s = sum(raw[i][j] for i in range(5) for j in range(5))
        k = [[raw[i][j]/s for j in range(5)] for i in range(5)]
        self._conv_and_show(k, 5, "Filtre Gaussien 5×5")

    def conique(self):
        raw = [[1,2,3,2,1],[2,4,6,4,2],[3,6,9,6,3],
               [2,4,6,4,2],[1,2,3,2,1]]
        s = sum(raw[i][j] for i in range(5) for j in range(5))
        k = [[raw[i][j]/s for j in range(5)] for i in range(5)]
        self._conv_and_show(k, 5, "Filtre Conique 5×5")

    def median(self):
        if not self._check(): return
        p = self.ask("Filtre Médian", ["Taille voisinage (ex:3) :"], [3])
        if not p: return
        n = max(1, int(p[0])); r = n // 2
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        pad = pad_replicate(d, w, h, r)
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                win = []
                for ky in range(n):
                    for kx in range(n):
                        win.append(pad[y+ky][x+kx])
                win.sort()          # tri manuel (liste Python)
                out[y][x] = win[len(win)//2]
        self.show_trt(out, w, h, f"Filtre Médian {n}×{n}")

    def adaptatif(self):
        if not self._check(): return
        p = self.ask("Filtre Adaptatif (Wiener)", ["Taille voisinage :"], [5])
        if not p: return
        n = max(1, int(p[0])); r = n // 2
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        pad = pad_replicate(d, w, h, r)
        # Variance globale
        tot = w * h; mg = 0.0
        for y in range(h):
            for x in range(w): mg += d[y][x]
        mg /= tot
        vg = 0.0
        for y in range(h):
            for x in range(w): vg += (d[y][x]-mg)**2
        vg /= tot
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                mu = 0.0
                for ky in range(n):
                    for kx in range(n): mu += pad[y+ky][x+kx]
                mu /= n*n
                vl = 0.0
                for ky in range(n):
                    for kx in range(n): vl += (pad[y+ky][x+kx]-mu)**2
                vl /= n*n
                out[y][x] = mu if vl <= vg else mu + (vl-vg)/vl*(d[y][x]-mu)
        for y in range(h):
            for x in range(w): out[y][x] = clamp(out[y][x])
        self.show_trt(out, w, h, f"Filtre Adaptatif Wiener {n}×{n}")

    # ── FILTRES PASSE-HAUT ────────────────────────────────
    def gradient(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                gx = (d[y][x+1] if x+1<w else d[y][x]) - (d[y][x-1] if x>0 else d[y][x])
                gy = (d[y+1][x] if y+1<h else d[y][x]) - (d[y-1][x] if y>0 else d[y][x])
                out[y][x] = math.sqrt(gx*gx + gy*gy) * 0.5
        normalize(out, w, h)
        self.show_trt(out, w, h, "Gradient (magnitude)")

    def _gradient_filter(self, kx_raw, ky_raw, kh, kw, title):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        Gx = conv2d(d, w, h, kx_raw, kh, kw)
        Gy = conv2d(d, w, h, ky_raw, kh, kw)
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                out[y][x] = math.sqrt(Gx[y][x]**2 + Gy[y][x]**2)
        normalize(out, w, h)
        self.show_trt(out, w, h, title)

    def sobel(self):
        kx = [[-1,0,1],[-2,0,2],[-1,0,1]]
        ky = [[-1,-2,-1],[0,0,0],[1,2,1]]
        self._gradient_filter(kx, ky, 3, 3, "Filtre Sobel")

    def prewitt(self):
        kx = [[-1,0,1],[-1,0,1],[-1,0,1]]
        ky = [[-1,-1,-1],[0,0,0],[1,1,1]]
        self._gradient_filter(kx, ky, 3, 3, "Filtre Prewitt")

    def roberts(self):
        kx = [[1,0],[0,-1]]
        ky = [[0,1],[-1,0]]
        self._gradient_filter(kx, ky, 2, 2, "Filtre Roberts")

    def laplacien(self):
        if not self._check(): return
        p = self.ask("Laplacien", ["Alpha (0 à 1) :"], [0.0])
        if not p: return
        a = clamp(p[0])
        kern = [
            [a/4,     (1-a)/4, a/4    ],
            [(1-a)/4, -1.0,    (1-a)/4],
            [a/4,     (1-a)/4, a/4    ]
        ]
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = conv2d(d, w, h, kern, 3, 3)
        normalize(out, w, h)
        self.show_trt(out, w, h, f"Laplacien (alpha={a})")

    def kirsch(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        masks = [
            [[-3,-3,5],[-3,0,5],[-3,-3,5]],
            [[-3,5,5],[-3,0,5],[-3,-3,-3]],
            [[5,5,5],[-3,0,-3],[-3,-3,-3]],
            [[5,5,-3],[5,0,-3],[-3,-3,-3]],
            [[5,-3,-3],[5,0,-3],[5,-3,-3]],
            [[-3,-3,-3],[5,0,-3],[5,5,-3]],
            [[-3,-3,-3],[-3,0,-3],[5,5,5]],
            [[-3,-3,-3],[-3,0,5],[-3,5,5]]
        ]
        out = new_img(w, h)
        for mask in masks:
            r = conv2d(d, w, h, mask, 3, 3)
            for y in range(h):
                for x in range(w):
                    v = abs(r[y][x])
                    if v > out[y][x]: out[y][x] = v
        normalize(out, w, h)
        self.show_trt(out, w, h, "Filtre Kirsch")

    def marr(self):
        if not self._check(): return
        p = self.ask("Marr-Hildreth", ["Sigma :", "Seuil :"], [2.0, 0.003])
        if not p: return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        out = log_filter(d, w, h, p[0], p[1])
        self.show_trt(out, w, h, f"Marr-Hildreth (sigma={p[0]})")

    def marr_sobel(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        # Sobel manuel
        kx = [[-1,0,1],[-2,0,2],[-1,0,1]]
        ky = [[-1,-2,-1],[0,0,0],[1,2,1]]
        Gx = conv2d(d, w, h, kx, 3, 3)
        Gy = conv2d(d, w, h, ky, 3, 3)
        sobel_img = new_img(w, h)
        for y in range(h):
            for x in range(w):
                sobel_img[y][x] = math.sqrt(Gx[y][x]**2 + Gy[y][x]**2)
        normalize(sobel_img, w, h)
        # Marr-Hildreth manuel
        mh = log_filter(d, w, h, 2.0, 0.003)
        # Afficher Sobel à gauche, MH à droite
        self.img_orig = sobel_img
        self.show_orig(img_to_pil(sobel_img, w, h))
        self.show_trt(mh, w, h, "Marr-Hildreth vs Sobel")

    def canny(self):
        if not self._check(): return
        p = self.ask("Détecteur de Canny",
                     ["Seuil bas :", "Seuil haut :", "Sigma :"],
                     [0.1, 0.3, 1.0])
        if not p: return
        tBas, tHaut, sig = p
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        # Étape 1 : lissage gaussien manuel
        imgS = gauss_smooth(d, w, h, sig)
        # Étape 2 : gradient Sobel manuel
        kx = [[-1,0,1],[-2,0,2],[-1,0,1]]
        ky = [[-1,-2,-1],[0,0,0],[1,2,1]]
        Gx = conv2d(imgS, w, h, kx, 3, 3)
        Gy = conv2d(imgS, w, h, ky, 3, 3)
        mag = new_img(w, h)
        ang = new_img(w, h)
        mn_m = 1e9; mx_m = -1e9
        for y in range(h):
            for x in range(w):
                mag[y][x] = math.sqrt(Gx[y][x]**2 + Gy[y][x]**2)
                a = math.degrees(math.atan2(Gy[y][x], Gx[y][x]))
                ang[y][x] = a + 180.0 if a < 0 else a
                if mag[y][x] < mn_m: mn_m = mag[y][x]
                if mag[y][x] > mx_m: mx_m = mag[y][x]
        if mx_m > mn_m:
            for y in range(h):
                for x in range(w):
                    mag[y][x] = (mag[y][x] - mn_m) / (mx_m - mn_m)
        # Étape 3 : suppression des non-maxima (manuel)
        nms = new_img(w, h)
        for y in range(1, h-1):
            for x in range(1, w-1):
                a = ang[y][x]; m = mag[y][x]
                if (0 <= a < 22.5) or (157.5 <= a <= 180):
                    v1 = mag[y][x+1]; v2 = mag[y][x-1]
                elif 22.5 <= a < 67.5:
                    v1 = mag[y-1][x+1]; v2 = mag[y+1][x-1]
                elif 67.5 <= a < 112.5:
                    v1 = mag[y-1][x]; v2 = mag[y+1][x]
                else:
                    v1 = mag[y-1][x-1]; v2 = mag[y+1][x+1]
                nms[y][x] = m if (m >= v1 and m >= v2) else 0.0
        # Étape 4 : double seuillage + hystérésis (manuel)
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                out[y][x] = 1.0 if nms[y][x] >= tHaut else 0.0
        for y in range(1, h-1):
            for x in range(1, w-1):
                if tBas <= nms[y][x] < tHaut:
                    found = False
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            if out[y+dy][x+dx] >= 1.0: found = True; break
                        if found: break
                    if found: out[y][x] = 1.0
        self.show_trt(out, w, h, f"Canny (tb={tBas},th={tHaut},σ={sig})")

    # ── FILTRAGE FRÉQUENTIEL ──────────────────────────────
    def pb_ideal(self):
        if not self._check(): return
        p = self.ask("Passe-Bas Idéal", ["Rayon D0 :"], [30])
        if not p: return
        D0 = p[0]
        out = freq_filter(self.img_orig, self.w_orig, self.h_orig,
                          lambda d,_: 1.0 if d <= D0 else 0.0, D0)
        self.show_trt(out, self.w_orig, self.h_orig, f"PB Idéal (D0={D0})")

    def pb_butt(self):
        if not self._check(): return
        p = self.ask("PB Butterworth", ["Rayon D0 :", "Ordre n :"], [30, 2])
        if not p: return
        D0, n = p
        out = freq_filter(self.img_orig, self.w_orig, self.h_orig,
                          lambda d, D, nn: 1.0/(1.0+(d/D)**(2*nn)), D0, n)
        self.show_trt(out, self.w_orig, self.h_orig, f"PB Butterworth (D0={D0},n={n})")

    def ph_ideal(self):
        if not self._check(): return
        p = self.ask("Passe-Haut Idéal", ["Rayon D0 :"], [30])
        if not p: return
        D0 = p[0]
        out = freq_filter(self.img_orig, self.w_orig, self.h_orig,
                          lambda d,_: 0.0 if d <= D0 else 1.0, D0)
        self.show_trt(out, self.w_orig, self.h_orig, f"PH Idéal (D0={D0})")

    def ph_butt(self):
        if not self._check(): return
        p = self.ask("PH Butterworth", ["Rayon D0 :", "Ordre n :"], [30, 2])
        if not p: return
        D0, n = p
        out = freq_filter(self.img_orig, self.w_orig, self.h_orig,
                          lambda d, D, nn: 1.0-1.0/(1.0+(d/D)**(2*nn)), D0, n)
        self.show_trt(out, self.w_orig, self.h_orig, f"PH Butterworth (D0={D0},n={n})")

    def rehausse(self):
        if not self._check(): return
        p = self.ask("Rehaussement HF", ["D0 :", "Facteur k :"], [30, 1.5])
        if not p: return
        D0, k = p
        def H(d, D, kk):
            hpb = 1.0 / (1.0 + (d/D)**4)
            return 1.0 + kk*(1.0-hpb)
        out = freq_filter(self.img_orig, self.w_orig, self.h_orig, H, D0, k)
        self.show_trt(out, self.w_orig, self.h_orig, f"Rehaussement HF (k={k})")

    def passe_bande(self):
        if not self._check(): return
        p = self.ask("Filtre Passe-Bande", ["D1 (inf) :", "D2 (sup) :"], [20, 60])
        if not p: return
        D1, D2 = p
        if D1 >= D2: messagebox.showerror("Erreur","D1 < D2 requis"); return
        out = freq_filter(self.img_orig, self.w_orig, self.h_orig,
                          lambda d, a, b: 1.0 if a <= d <= b else 0.0, D1, D2)
        self.show_trt(out, self.w_orig, self.h_orig, f"Passe-Bande [{D1},{D2}]")

    def spectral(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        F, fw, fh = fft2d_shift(d, w, h)
        out = new_img(w, h)
        for y in range(h):
            for x in range(w):
                out[y][x] = math.log(1.0 + abs(F[y][x]))
        normalize(out, w, h)
        self.show_trt(out, w, h, "Spectre de Fourier (log)")

    def rejet_bande(self):
        if not self._check(): return
        p = self.ask("Rejet de Bande", ["D1 (inf) :", "D2 (sup) :"], [20, 60])
        if not p: return
        D1, D2 = p
        out = freq_filter(self.img_orig, self.w_orig, self.h_orig,
                          lambda d, a, b: 0.0 if a <= d <= b else 1.0, D1, D2)
        self.show_trt(out, self.w_orig, self.h_orig, f"Rejet de Bande [{D1},{D2}]")

    def homomorphique(self):
        if not self._check(): return
        p = self.ask("Filtre Homomorphique",
                     ["gammaL :", "gammaH :", "D0 :", "c :"],
                     [0.5, 2.0, 30, 1])
        if not p: return
        gL, gH, D0, c = p
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        # log(1 + img) manuel
        dlog = new_img(w, h)
        for y in range(h):
            for x in range(w):
                dlog[y][x] = math.log(1.0 + d[y][x])
        def H(dist, D, cc):
            return (gH - gL)*(1.0 - math.exp(-cc*dist*dist/(D*D))) + gL
        out = freq_filter(dlog, w, h, H, D0, c)
        # exp(out) - 1 manuel
        for y in range(h):
            for x in range(w):
                out[y][x] = math.exp(out[y][x]) - 1.0
        normalize(out, w, h)
        self.show_trt(out, w, h, f"Homomorphique (gL={gL},gH={gH})")

    # ── MORPHOLOGIE ───────────────────────────────────────
    def erosion(self):
        if not self._check(): return
        p = self.ask("Érosion", ["Rayon :"], [3])
        if not p: return
        r = max(1, int(p[0]))
        out = morph_erode(self.img_orig, self.w_orig, self.h_orig, r)
        self.show_trt(out, self.w_orig, self.h_orig, f"Érosion (r={r})")

    def dilatation(self):
        if not self._check(): return
        p = self.ask("Dilatation", ["Rayon :"], [3])
        if not p: return
        r = max(1, int(p[0]))
        out = morph_dilate(self.img_orig, self.w_orig, self.h_orig, r)
        self.show_trt(out, self.w_orig, self.h_orig, f"Dilatation (r={r})")

    def ouverture(self):
        if not self._check(): return
        p = self.ask("Ouverture", ["Rayon :"], [3])
        if not p: return
        r = max(1, int(p[0]))
        e = morph_erode(self.img_orig, self.w_orig, self.h_orig, r)
        out = morph_dilate(e, self.w_orig, self.h_orig, r)
        self.show_trt(out, self.w_orig, self.h_orig, f"Ouverture (r={r})")

    def fermeture(self):
        if not self._check(): return
        p = self.ask("Fermeture", ["Rayon :"], [3])
        if not p: return
        r = max(1, int(p[0]))
        dl = morph_dilate(self.img_orig, self.w_orig, self.h_orig, r)
        out = morph_erode(dl, self.w_orig, self.h_orig, r)
        self.show_trt(out, self.w_orig, self.h_orig, f"Fermeture (r={r})")

    def grad_int(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        e = morph_erode(d, w, h, 2)
        out = new_img(w, h)
        for y in range(h):
            for x in range(w): out[y][x] = d[y][x] - e[y][x]
        normalize(out, w, h)
        self.show_trt(out, w, h, "Gradient Morphologique Interne")

    def grad_ext(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        dl = morph_dilate(d, w, h, 2)
        out = new_img(w, h)
        for y in range(h):
            for x in range(w): out[y][x] = dl[y][x] - d[y][x]
        normalize(out, w, h)
        self.show_trt(out, w, h, "Gradient Morphologique Externe")

    def grad_morph(self):
        if not self._check(): return
        d = self.img_orig; w = self.w_orig; h = self.h_orig
        e  = morph_erode(d, w, h, 2)
        dl = morph_dilate(d, w, h, 2)
        out = new_img(w, h)
        for y in range(h):
            for x in range(w): out[y][x] = dl[y][x] - e[y][x]
        normalize(out, w, h)
        self.show_trt(out, w, h, "Gradient Morphologique (Beucher)")


# ═══════════════════════════════════════════════════════════
#  POINT D'ENTRÉE
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    root = tk.Tk()
    app  = App(root)
    root.mainloop()
