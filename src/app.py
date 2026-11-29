#app.py
# Brain Tumor MRI Classifier - Frutiger Aero skin.
# The whole window is drawn on one Canvas with PIL-generated gradients
# (glass panels, glossy buttons, orbs, bubbles) taken from the Aqua Blog design.

import base64
import io
import math
import os
import random
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import font as tkfont

import cv2
import joblib
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from train import ROOT, extract_features, load_gray_image

MODELS = {
    "HOG + LBP + SVM (tuned)": "hog_lbp_svm_tuned",
    "HOG + LBP + SVM": "hog_lbp_svm",
    "HOG + LBP + KNN": "hog_lbp_knn",
    "HOG + SVM": "hog_svm",
    "LBP + SVM": "lbp_svm",
}
PREVIEW_SIZE = 310
ASSETS = ROOT / "assets"

# ---------------------------------------------------------------- design tokens
W, H = 900, 640
HDR_H, BC_H, FT_H = 148, 24, 40
PAD = 10                      # transparent margin around boxes (room for shadows)
FONT = "Tahoma"
RS = Image.Resampling.LANCZOS

DARK, MID, LIGHT = "#0e3858", "#1e6080", "#4898b8"
SKY3, SKY4, AQUA3 = "#44a8e8", "#1878c8", "#28b098"

ORB = {
    "blue": ((144, 208, 255), (40, 144, 224)),
    "aqua": ((144, 240, 224), (40, 176, 152)),
    "green": ((160, 240, 96), (56, 168, 16)),
    "pink": ((255, 192, 224), (224, 96, 168)),
    "teal": ((112, 232, 216), (24, 152, 128)),
}
BADGES = [
    ("HOG", (96, 176, 240), (40, 128, 208)),
    ("LBP", (64, 208, 184), (24, 152, 160)),
    ("SVM", (112, 200, 64), (48, 136, 16)),
    ("KNN", (128, 200, 248), (56, 144, 216)),
    ("educational", (48, 192, 168), (16, 120, 136)),
]


# ---------------------------------------------------------------- image helpers
def photo(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode("ascii"))


def rgba(c):
    return tuple(c) if len(c) == 4 else tuple(c) + (255,)


def lighten(c, k=1.08):
    return tuple(min(255, int(v * k)) for v in c)


def V(top, bottom):
    """Vertical gradient fill."""
    return ([(0, rgba(top)), (1, rgba(bottom))], 180)


def FLAT(c):
    return ([(0, rgba(c)), (1, rgba(c))], 180)


def grad(w, h, stops, angle=180):
    """CSS-style linear gradient as an RGBA image. stops = [(pos, (r,g,b,a))]."""
    w, h = max(1, int(w)), max(1, int(h))
    pos = [p for p, _ in stops]
    chans = [[c[i] for _, c in stops] for i in range(4)]
    if angle == 180:
        t = np.repeat(np.linspace(0, 1, h)[:, None], w, axis=1)
    else:
        a = math.radians(angle)
        dx, dy = math.sin(a), -math.cos(a)
        length = abs(w * dx) + abs(h * dy)
        ys, xs = np.mgrid[0:h, 0:w]
        t = ((xs - w / 2) * dx + (ys - h / 2) * dy) / length + 0.5
    arr = np.stack([np.interp(t, pos, c) for c in chans], axis=-1)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def box(w, h, fill, r=10, border=(255, 255, 255, 200), gloss=0.0, ss=3,
        shadow=(40, 120, 200, 45), blur=5, off=4, header=None):
    """Rounded gradient rectangle (w x h) with a PAD margin for its drop shadow."""
    def S(v):
        return max(1, int(round(v * ss)))

    stops, angle = fill
    body = grad(S(w), S(h), stops, angle)
    if header:
        hh, hstops = header
        head = grad(S(w), S(hh), hstops)
        head.alpha_composite(grad(S(w), S(hh) // 2,
                                  [(0, (255, 255, 255, 64)), (1, (255, 255, 255, 0))]))
        body.alpha_composite(head)
        ImageDraw.Draw(body).line([(0, S(hh)), (S(w), S(hh))],
                                  fill=(255, 255, 255, 100), width=ss)
    if gloss:
        body.alpha_composite(grad(S(w), S(h) // 2,
                                  [(0, (255, 255, 255, int(255 * gloss))),
                                   (1, (255, 255, 255, 0))]))
    mask = Image.new("L", body.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, body.width - 1, body.height - 1),
                                           S(r), fill=255)
    body.putalpha(ImageChops.multiply(body.getchannel("A"), mask))
    if border:
        edge = Image.new("RGBA", body.size, (0, 0, 0, 0))
        ImageDraw.Draw(edge).rounded_rectangle((0, 0, body.width - 1, body.height - 1),
                                               S(r), outline=border, width=ss)
        body.alpha_composite(edge)
    body = body.resize((w, h), RS)

    out = Image.new("RGBA", (w + 2 * PAD, h + 2 * PAD), (0, 0, 0, 0))
    if shadow:
        sh = Image.new("L", out.size, 0)
        ImageDraw.Draw(sh).rounded_rectangle(
            (PAD, PAD + off, PAD + w - 1, PAD + h - 1 + off), r, fill=shadow[3])
        sh = sh.filter(ImageFilter.GaussianBlur(blur))
        layer = Image.new("RGBA", out.size, tuple(shadow[:3]) + (0,))
        layer.putalpha(sh)
        out.alpha_composite(layer)
    out.alpha_composite(body, (PAD, PAD))
    return out


GLASS = ([(0, (230, 248, 255, 184)), (0.6, (210, 240, 255, 173)),
          (1, (220, 252, 244, 166))], 145)
PANEL_HEAD = (28, [(0, (100, 190, 248, 224)), (1, (50, 150, 225, 235))])


def panel(w, h):
    return box(w, h, GLASS, r=10, border=(255, 255, 255, 199), ss=2,
               shadow=(40, 120, 200, 40), blur=7, off=5, header=PANEL_HEAD)


def button(w, h, top, bottom, shadow=(40, 120, 200, 70), off=3):
    return box(w, h, V(top, bottom), r=min(14, h // 2), gloss=0.45,
               border=(255, 255, 255, 130), shadow=shadow, blur=4, off=off)


def tab_img(w, h, active):
    if active:
        fill, border = V((255, 255, 255, 115), (255, 255, 255, 64)), (255, 255, 255, 128)
    else:
        fill, border = V((255, 255, 255, 31), (255, 255, 255, 10)), (255, 255, 255, 60)
    b = box(w, h + 10, fill, r=7, border=border, shadow=None)
    return b.crop((0, 0, b.width, PAD + h))     # cut the rounded bottom: tabs sit flush


def orb(d, c1, c2, ss=4):
    S = d * ss
    ys, xs = np.mgrid[0:S, 0:S]
    t = np.clip(np.hypot(xs - 0.35 * S, ys - 0.30 * S) / (0.955 * S), 0, 1)[..., None]
    rgb = np.array(c1) * (1 - t) + np.array(c2) * t
    arr = np.concatenate([rgb, np.full((S, S, 1), 255.0)], axis=-1)
    img = Image.fromarray(arr.astype(np.uint8))
    gl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(gl).ellipse((0.14 * S, 0.04 * S, 0.86 * S, 0.52 * S),
                               fill=(255, 255, 255, 70))
    img.alpha_composite(gl)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, S - 1, S - 1), fill=255)
    img.putalpha(mask)
    edge = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(edge).ellipse((0, 0, S - 1, S - 1), outline=(255, 255, 255, 140), width=ss)
    img.alpha_composite(edge)
    return img.resize((d, d), RS)


def bubble(d, ss=4):
    S = d * ss
    ys, xs = np.mgrid[0:S, 0:S]
    t = np.clip(np.hypot(xs - 0.30 * S, ys - 0.28 * S) / S, 0, 1)
    xp = [0, 0.55, 0.75, 1]
    chans = [np.interp(t, xp, v) for v in ([255, 160, 160, 160], [255, 224, 224, 224],
                                           [255, 255, 255, 255], [217, 89, 0, 0])]
    img = Image.fromarray(np.stack(chans, axis=-1).astype(np.uint8))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, S - 1, S - 1), fill=255)
    img.putalpha(ImageChops.multiply(img.getchannel("A"), mask))
    edge = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(edge).ellipse((0, 0, S - 1, S - 1), outline=(255, 255, 255, 166), width=ss)
    img.alpha_composite(edge)
    return img.resize((d, d), RS)


def rounded(im, r=6, border=(255, 255, 255, 210)):
    w, h = im.size
    ss = 4
    mask = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), r * ss, fill=255)
    out = im.convert("RGBA")
    out.putalpha(mask.resize((w, h), RS))
    if border:
        edge = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
        ImageDraw.Draw(edge).rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), r * ss,
                                               outline=border, width=2 * ss)
        out.alpha_composite(edge.resize((w, h), RS))
    return out


def with_shadow(im, blur=4, off=4, alpha=70, pad=12):
    out = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
    a = Image.new("L", out.size, 0)
    a.paste(im.getchannel("A"), (pad, pad + off))
    a = a.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: v * alpha // 255)
    sh = Image.new("RGBA", out.size, (0, 60, 140, 0))
    sh.putalpha(a)
    out.alpha_composite(sh)
    out.alpha_composite(im, (pad, pad))
    return out


def chrome():
    """Header, breadcrumb bar and footer as one transparent full-window overlay."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    hdr = grad(W, HDR_H, [(0, (180, 232, 255, 247)), (0.45, (120, 196, 248, 250)),
                          (1, (64, 158, 230, 252))])
    hdr.alpha_composite(grad(W, 26, [(0, (100, 180, 240, 242)), (1, (48, 128, 210, 250))]))
    hdr.alpha_composite(grad(W, 30, [(0, (100, 185, 248, 250)), (1, (50, 140, 215, 252))]),
                        (0, HDR_H - 30))
    hdr.alpha_composite(grad(W, int(HDR_H * 0.48),
                             [(0, (255, 255, 255, 71)), (1, (255, 255, 255, 0))]))
    d = ImageDraw.Draw(hdr)
    d.line([(0, 25), (W, 25)], fill=(255, 255, 255, 90))
    d.line([(0, HDR_H - 30), (W, HDR_H - 30)], fill=(255, 255, 255, 77))
    d.line([(0, HDR_H - 1), (W, HDR_H - 1)], fill=(255, 255, 255, 128), width=2)
    img.alpha_composite(hdr, (0, 0))

    bc = grad(W, BC_H, [(0, (220, 244, 255, 235)), (1, (195, 232, 255, 235))])
    ImageDraw.Draw(bc).line([(0, BC_H - 1), (W, BC_H - 1)], fill=(160, 215, 248, 128))
    img.alpha_composite(bc, (0, HDR_H))

    ft = grad(W, FT_H, [(0, (120, 195, 248, 245)), (1, (48, 148, 222, 250))])
    ft.alpha_composite(grad(W, FT_H // 2, [(0, (255, 255, 255, 51)), (1, (255, 255, 255, 0))]))
    ImageDraw.Draw(ft).line([(0, 0), (W, 0)], fill=(255, 255, 255, 102))
    img.alpha_composite(ft, (0, H - FT_H))
    return img


def load_asset(name):
    try:
        return Image.open(ASSETS / name).convert("RGBA")
    except (OSError, ValueError):
        return None


def short(name, n=30):
    return name if len(name) <= n else name[:n - 3] + "..."


# ---------------------------------------------------------------- the app
class App(tk.Tk):
    def __init__(self, available):
        super().__init__()
        self.title("Brain Tumor MRI Classifier")
        self.resizable(False, False)

        self.available = available
        self.names = list(available)
        self.model = self.names[0]
        self.cache = {}
        self.path = None
        self.count = 0
        self.tab = "home"
        self.result = None          # None | "tumor" | "ok"
        self.has_preview = False
        self.t = 0.0
        self.refs = []              # keep PhotoImages alive
        self.fonts = {}
        self.shadows = {}
        self.preview_photo = None

        self.cv = tk.Canvas(self, width=W, height=H, highlightthickness=0, bd=0,
                            bg="#c8ecff")
        self.cv.pack()

        self.build()
        self.bind("<Control-o>", lambda _e: self.choose_image())
        self.animate()

    # ------------------------------------------------------------ small helpers
    def img(self, pil):
        p = photo(pil)
        self.refs.append(p)
        return p

    def put(self, pil, x, y, tags=(), state="normal"):
        """Place a box() image so its visible rectangle starts at (x, y)."""
        return self.cv.create_image(x - PAD, y - PAD, image=self.img(pil), anchor="nw",
                                    tags=tags, state=state)

    def raw(self, pil, x, y, anchor="nw", tags=(), state="normal"):
        return self.cv.create_image(x, y, image=self.img(pil), anchor=anchor,
                                    tags=tags, state=state)

    def font(self, px, bold=False, family=FONT):
        key = (px, bold, family)
        if key not in self.fonts:
            self.fonts[key] = tkfont.Font(family=family, size=-px,
                                          weight="bold" if bold else "normal")
        return self.fonts[key]

    def text(self, x, y, s, px=12, bold=False, color=DARK, anchor="w", tags=(),
             shadow=None, width=0, justify="left", family=FONT):
        f = self.font(px, bold, family)
        sid = None
        if shadow:
            sid = self.cv.create_text(x + shadow[0], y + shadow[1], text=s, font=f,
                                      fill=shadow[2], anchor=anchor, tags=tags,
                                      width=width, justify=justify)
        tid = self.cv.create_text(x, y, text=s, font=f, fill=color, anchor=anchor,
                                  tags=tags, width=width, justify=justify)
        if sid:
            self.shadows[tid] = sid
        return tid

    def set_text(self, item, s):
        self.cv.itemconfigure(item, text=s)
        if item in self.shadows:
            self.cv.itemconfigure(self.shadows[item], text=s)

    def vis(self, item, flag):
        st = "normal" if flag else "hidden"
        self.cv.itemconfigure(item, state=st)
        if item in self.shadows:
            self.cv.itemconfigure(self.shadows[item], state=st)

    def tri(self, cx, cy, s, color, tags=()):
        return self.cv.create_polygon(cx - s * 0.5, cy - s * 0.6, cx - s * 0.5, cy + s * 0.6,
                                      cx + s * 0.6, cy, fill=color, outline="", tags=tags)

    def hand(self, tag):
        self.cv.tag_bind(tag, "<Enter>", lambda _e: self.cv.config(cursor="hand2"), add="+")
        self.cv.tag_bind(tag, "<Leave>", lambda _e: self.cv.config(cursor=""), add="+")

    def head(self, x, y, title, color):
        """Glass-panel title bar contents: orb + white title."""
        c1, c2 = ORB[color]
        self.raw(orb(16, c1, c2), x + 12, y + 6)
        return self.text(x + 36, y + 14, title, 11, True, "#ffffff", "w",
                         shadow=(0, 1, "#2a6aaa"))

    # ------------------------------------------------------------ build the scene
    def build(self):
        bg = grad(W, H, [(0, (204, 238, 255, 255)), (0.25, (184, 232, 248, 255)),
                         (0.55, (192, 240, 224, 255)), (1, (184, 216, 255, 255))],
                  angle=160).convert("RGB")
        self.cv.create_image(0, 0, image=self.img(bg), anchor="nw")

        self.make_bubbles()
        self.cv.create_image(0, 0, image=self.img(chrome()), anchor="nw")

        self.build_header()
        self.build_breadcrumb()
        self.build_main()
        self.build_sidebar()
        self.build_footer()
        self.sync()

    def make_bubbles(self):
        rnd = random.Random(7)
        specs = [(20, 0.04, 46), (12, 0.18, 60), (28, 0.78, 38), (9, 0.88, 66),
                 (16, 0.55, 52), (22, 0.33, 42), (14, 0.68, 58), (26, 0.93, 36)]
        self.bubbles = []
        for d, fx, v in specs:
            item = self.raw(bubble(d), 0, 0, anchor="center")
            self.bubbles.append({"item": item, "x": fx * W, "y": rnd.uniform(0, H), "v": v})
        self.move_bubbles(0)

    def build_header(self):
        cv = self.cv
        # title bar
        for i, key in enumerate([((255, 144, 144), (216, 32, 32)),
                                 ((255, 224, 128), (216, 160, 16)),
                                 ((144, 240, 128), (40, 176, 24))]):
            self.raw(orb(13, *key), 14 + i * 18, 6)
        self.text(W / 2, 13, "MRI LAB  ~  my little classifier", 11, True, "#ffffff",
                  "center", shadow=(0, 1, "#2e6cae"))
        pw = 138
        self.put(box(pw, 18, FLAT((255, 255, 255, 38)), r=8,
                     border=(255, 255, 255, 51), shadow=None), W - 14 - pw, 4)
        self.text(W - 14 - pw / 2, 13, "localhost : offline", 10, False, "#e8f6ff", "center")

        # mascot
        mas = load_asset("delfin.png")
        if mas is not None:
            mas = mas.resize((int(mas.width * 80 / mas.height), 80), RS)
        else:
            mas = orb(64, *ORB["blue"])
        mas = with_shadow(mas)
        self.mascot_xy = (18 - 12, 33 - 12)
        self.mascot = cv.create_image(*self.mascot_xy, image=self.img(mas), anchor="nw")

        # name + description
        tx = 148
        f = self.font(26, True)
        self.text(tx, 46, "brain tumor ", 26, True, "#ffffff", "w", shadow=(0, 2, "#5aa6dc"))
        self.text(tx + f.measure("brain tumor "), 46, "mri classifier", 26, True,
                  "#d0f8ff", "w", shadow=(0, 2, "#5aa6dc"))
        self.text(tx, 64, "choose a model, then open an MRI image.\n"
                          "classic machine learning: HOG + LBP features with SVM and KNN.",
                  12, False, "#f0faff", "nw", shadow=(0, 1, "#3f8fd0"))

        # badges
        x = tx
        for label, top, bot in BADGES:
            bw = self.font(10, True).measure(label) + 20
            self.put(box(bw, 17, V(top, bot), r=8, gloss=0.35, border=(255, 255, 255, 100),
                         shadow=(0, 80, 160, 50), blur=2, off=2), x, 98)
            self.text(x + bw / 2, 106, label, 10, True, "#ffffff", "center",
                      shadow=(0, 1, "#2a70a8"))
            x += bw + 6

        # nav tabs
        x = 16
        for key, label in [("home", "classify"), ("about", "about")]:
            w = 88
            on_tags = (f"tab_{key}_on", f"tabbtn_{key}")
            off_tags = (f"tab_{key}_off", f"tabbtn_{key}")
            self.put(tab_img(w, 26, True), x, 121, tags=on_tags)
            self.put(tab_img(w, 26, False), x, 121, tags=off_tags)
            self.text(x + w / 2, 134, label, 11, True, DARK, "center", tags=on_tags)
            self.text(x + w / 2, 134, label, 11, True, "#eef8ff", "center", tags=off_tags,
                      shadow=(0, 1, "#2a6aaa"))
            self.cv.tag_bind(f"tabbtn_{key}", "<Button-1>", lambda _e, k=key: self.switch(k))
            self.hand(f"tabbtn_{key}")
            x += w + 3

    def build_breadcrumb(self):
        cy = HDR_H + BC_H // 2
        self.raw(orb(12, (144, 216, 255), (40, 144, 216)), 16, cy - 6)
        self.text(34, cy, "Home", 11, False, SKY3, "w")
        sx = 34 + self.font(11).measure("Home") + 9
        self.tri(sx, cy, 5, LIGHT)
        self.crumb = self.text(sx + 9, cy, "Classify", 11, True, DARK, "w")

    # ---- main panel (home + about tabs)
    def build_main(self):
        x0, y0, w, h = 14, 184, 588, 408
        self.put(panel(w, h), x0, y0)
        self.main_title = self.head(x0, y0, "classify", "aqua")
        self.main_sub = self.text(x0 + w - 12, y0 + 14, "", 10, False, "#e3f3fd", "e")
        self.build_home()
        self.build_about()

    def build_home(self):
        cv = self.cv
        # preview frame
        frame = box(320, 320, ([(0, (184, 240, 248, 255)), (0.4, (128, 216, 240, 255)),
                                (1, (160, 232, 208, 255))], 135),
                    r=8, gloss=0.35, border=(255, 255, 255, 178), ss=2,
                    shadow=(40, 120, 200, 40), blur=5, off=3)
        self.put(frame, 30, 226, tags=("hs",))
        self.raw(bubble(104), 190, 350, anchor="center", tags=("ph",))
        self.text(190, 416, "no image selected", 12, True, "#3f86a8", "center", tags=("ph",))
        self.text(190, 434, "press Ctrl+O or use the button", 10, False, "#5f9fbc", "center",
                  tags=("ph",))
        self.preview_item = cv.create_image(190, 386, anchor="center", state="hidden")
        self.caption = self.text(190, 566, "", 10, False, LIGHT, "center")

        # model rows
        rx, rw = 372, 214
        self.text(rx, 234, "choose a model", 11, True, MID, "w", tags=("hs",))
        shadow = (40, 120, 200, 22)
        self.row_img = {
            "normal": self.img(box(rw, 26, FLAT((255, 255, 255, 102)), r=8,
                                   border=(160, 215, 248, 110), shadow=shadow, blur=2, off=1)),
            "hover": self.img(box(rw, 26, FLAT((255, 255, 255, 184)), r=8,
                                  border=(160, 215, 248, 160), shadow=shadow, blur=2, off=1)),
            "selected": self.img(box(rw, 26, FLAT((255, 255, 255, 230)), r=8,
                                     border=(80, 170, 235, 235), shadow=(40, 120, 200, 45),
                                     blur=3, off=1)),
        }
        self.rows = []
        orb_keys = ["blue", "aqua", "green", "teal", "pink"]
        for i, name in enumerate(self.names):
            y = 252 + i * 30
            tag = f"row{i}"
            item = cv.create_image(rx - PAD, y - PAD, image=self.row_img["normal"],
                                   anchor="nw", tags=(tag, "hs"))
            self.raw(orb(11, *ORB[orb_keys[i % 5]]), rx + 10, y + 8, tags=(tag, "hs"))
            self.text(rx + 28, y + 13, name, 11, True, DARK, "w", tags=(tag, "hs"))
            arrow = self.tri(rx + rw - 14, y + 13, 6, SKY4, tags=(tag,))
            self.rows.append({"item": item, "arrow": arrow})
            cv.tag_bind(tag, "<Button-1>", lambda _e, k=i: self.select(k))
            cv.tag_bind(tag, "<Enter>", lambda _e, k=i: self.row_hover(k, True), add="+")
            cv.tag_bind(tag, "<Leave>", lambda _e, k=i: self.row_hover(k, False), add="+")
            self.hand(tag)

        # choose-image button
        bx, by, bw, bh = rx, 418, rw, 34
        self.btn_img = {
            "normal": self.img(button(bw, bh, (128, 200, 248), (40, 136, 216))),
            "hover": self.img(button(bw, bh, lighten((128, 200, 248)), lighten((40, 136, 216)))),
            "press": self.img(button(bw, bh, (70, 160, 228), (28, 104, 184),
                                     shadow=(40, 120, 200, 30), off=1)),
        }
        self.btn = cv.create_image(bx - PAD, by - PAD, image=self.btn_img["normal"],
                                   anchor="nw", tags=("btn", "hs"))
        label = "choose image"
        lw = self.font(12, True).measure(label)
        left = bx + bw / 2 - (lw + 18) / 2
        self.text(left, by + 17, label, 12, True, "#ffffff", "w", tags=("btn", "hs"),
                  shadow=(0, 1, "#1c5a98"))
        self.tri(left + lw + 12, by + 17, 7, "#ffffff", tags=("btn", "hs"))
        cv.tag_bind("btn", "<Enter>", lambda _e: cv.itemconfigure(self.btn, image=self.btn_img["hover"]), add="+")
        cv.tag_bind("btn", "<Leave>", lambda _e: cv.itemconfigure(self.btn, image=self.btn_img["normal"]), add="+")
        cv.tag_bind("btn", "<ButtonPress-1>", lambda _e: cv.itemconfigure(self.btn, image=self.btn_img["press"]))
        cv.tag_bind("btn", "<ButtonRelease-1>", self.btn_release)
        self.hand("btn")

        # result pill
        self.res_img = {
            "tumor": self.put(box(rw, 40, V((255, 150, 128), (200, 40, 32)), r=20, gloss=0.45,
                                  border=(255, 255, 255, 140), shadow=(160, 30, 20, 70),
                                  blur=4, off=3), rx, 474, state="hidden"),
            "ok": self.put(box(rw, 40, V((144, 216, 72), (56, 144, 16)), r=20, gloss=0.45,
                               border=(255, 255, 255, 140), shadow=(30, 110, 10, 70),
                               blur=4, off=3), rx, 474, state="hidden"),
        }
        self.res_hint = self.text(rx + rw / 2, 494, "waiting for an image...", 11, False,
                                  LIGHT, "center")
        self.res_text = self.text(rx + rw / 2, 494, "", 15, True, "#ffffff", "center",
                                  shadow=(0, 1, "#5a2018"))
        self.detail = self.text(rx + rw / 2, 532, "", 10, False, MID, "n", width=rw,
                                justify="center")

    def build_about(self):
        banner = load_asset("banner.jpg")
        if banner is not None:
            hero = ImageOps.fit(banner.convert("RGB"), (552, 110), RS).convert("RGBA")
        else:
            hero = grad(552, 110, [(0, (184, 240, 232, 255)), (1, (128, 216, 240, 255))], 135)
        hero.alpha_composite(grad(552, 44, [(0, (255, 255, 255, 90)), (1, (255, 255, 255, 0))]))
        self.raw(rounded(hero, 8, (255, 255, 255, 190)), 30, 224, tags=("as",))
        self.text(30, 346, "this app looks at a brain MRI slice and tells you whether the "
                           "selected model sees a tumor. it uses classic machine learning on "
                           "hand-made image features (HOG and LBP) with SVM and KNN "
                           "classifiers, trained locally on the dataset in this project.",
                  12, False, MID, "nw", tags=("as",), width=552)
        facts = [
            ("blue", "input: an MRI image (jpg, png, bmp, tif)"),
            ("aqua", "features: HOG for shapes, LBP for texture"),
            ("green", "models: SVM, tuned SVM and KNN - switch any time"),
            ("pink", "output: tumor / no tumor - not a medical diagnosis"),
        ]
        row = box(552, 28, FLAT((255, 255, 255, 102)), r=7, border=(160, 210, 245, 80),
                  shadow=None)
        for i, (color, label) in enumerate(facts):
            y = 424 + i * 32
            self.put(row, 30, y, tags=("as",))
            self.raw(orb(9, *ORB[color]), 42, y + 10, tags=("as",))
            self.text(60, y + 14, label, 11, False, MID, "w", tags=("as",))

    # ---- sidebar
    def build_sidebar(self):
        cv = self.cv
        x, w = 614, 272

        # status
        self.put(panel(w, 96), x, 184)
        self.head(x, 184, "status", "blue")
        self.raw(orb(10, (160, 255, 128), (48, 208, 32)), x + 16, 224)
        self.text(x + 34, 229, "online", 11, True, AQUA3, "w")
        self.text(x + 16, 250, f"models loaded: {len(self.names)}", 11, False, MID, "w")
        self.last = self.text(x + 16, 268, "last image: none", 10, False, LIGHT, "w")

        # how it works
        self.put(panel(w, 176), x, 290)
        self.head(x, 290, "how it works", "green")
        steps = [("blue", "the image is converted to grayscale"),
                 ("aqua", "HOG and LBP features are extracted from it"),
                 ("green", "the chosen SVM / KNN model predicts tumor or no tumor")]
        for i, (color, label) in enumerate(steps):
            y = 330 + i * 44
            self.raw(orb(9, *ORB[color]), x + 16, y + 2)
            self.text(x + 34, y, label, 11, False, MID, "nw", width=w - 52)
            if i < len(steps) - 1:
                cv.create_line(x + 14, y + 36, x + w - 14, y + 36, fill="#a9d9f8", dash=(2, 3))

        # counter
        self.put(panel(w, 116), x, 476)
        self.head(x, 476, "scans", "pink")
        self.put(box(w - 32, 44, ([(0, (200, 240, 255, 128)), (1, (180, 230, 252, 128))], 135),
                     r=8, border=(160, 215, 248, 102), shadow=None), x + 16, 514)
        self.counter = self.text(x + w / 2, 536, self.digits(), 22, True, SKY3, "center",
                                 family="Courier New")
        self.text(x + w / 2, 574, "scans classified this session", 10, False, LIGHT, "center")

    def digits(self):
        return f"{self.count // 1000:03d} {self.count % 1000:03d}"

    def build_footer(self):
        fy = H - FT_H
        self.text(20, fy + 20, "Educational project. Not a medical diagnosis.", 11, True,
                  "#ffffff", "w", shadow=(0, 1, "#2a6aaa"))
        self.orbs = []
        start = W - 20 - 88
        for k, key in enumerate(["blue", "aqua", "green"]):
            ox, oy = start + k * 32, fy + 8
            item = self.raw(orb(24, *ORB[key]), ox, oy)
            self.orbs.append((item, ox, oy))

    # ------------------------------------------------------------ state -> visuals
    def sync(self):
        cv = self.cv
        home = self.tab == "home"
        show = lambda c: "normal" if c else "hidden"

        cv.itemconfigure("hs", state=show(home))
        cv.itemconfigure("as", state=show(not home))
        cv.itemconfigure("ph", state=show(home and not self.has_preview))
        cv.itemconfigure(self.preview_item, state=show(home and self.has_preview))
        self.vis(self.caption, home)
        for key, item in self.res_img.items():
            cv.itemconfigure(item, state=show(home and self.result == key))
        self.vis(self.res_text, home and self.result is not None)
        self.vis(self.res_hint, home and self.result is None)
        self.vis(self.detail, home)
        for i, row in enumerate(self.rows):
            selected = self.names[i] == self.model
            cv.itemconfigure(row["item"], image=self.row_img["selected" if selected else "normal"])
            cv.itemconfigure(row["arrow"], state=show(home and selected))

        for key in ("home", "about"):
            cv.itemconfigure(f"tab_{key}_on", state=show(self.tab == key))
            cv.itemconfigure(f"tab_{key}_off", state=show(self.tab != key))

        self.set_text(self.main_title, "classify" if home else "about this app")
        self.set_text(self.main_sub, "pick a model, then open an MRI image" if home
                      else "what is under the hood")
        self.set_text(self.crumb, "Classify" if home else "About")

    def switch(self, tab):
        self.tab = tab
        self.sync()

    def row_hover(self, i, inside):
        if self.names[i] == self.model:
            return
        self.cv.itemconfigure(self.rows[i]["item"],
                              image=self.row_img["hover" if inside else "normal"])

    def select(self, i):
        self.model = self.names[i]
        self.sync()
        if self.path:
            self.classify(self.path, count=False)

    def btn_release(self, _event):
        self.cv.itemconfigure(self.btn, image=self.btn_img["hover"])
        self.choose_image()

    # ------------------------------------------------------------ animation
    def move_bubbles(self, dt):
        for b in self.bubbles:
            b["y"] -= b["v"] * dt
            if b["y"] < -30:
                b["y"] = H + 30
                b["x"] = random.uniform(20, W - 20)
            self.cv.coords(b["item"], b["x"] + 12 * math.sin(b["y"] / 45), b["y"])

    def animate(self):
        self.t += 0.04
        self.move_bubbles(0.04)
        mx, my = self.mascot_xy
        self.cv.coords(self.mascot, mx, my + 4 * math.sin(self.t * 2.1))
        for k, (item, ox, oy) in enumerate(self.orbs):
            self.cv.coords(item, ox, oy - 3 * math.sin(self.t * 2.5 + k * 0.9))
        self.after(40, self.animate)

    # ------------------------------------------------------------ app logic
    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Choose an MRI image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("All files", "*.*")],
        )
        if path:
            self.classify(path)

    def show_preview(self, path):
        img = cv2.imread(path)
        if img is None:
            return False
        h, w = img.shape[:2]
        scale = min(PREVIEW_SIZE / w, PREVIEW_SIZE / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        pil = rounded(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), 6)
        self.preview_photo = photo(pil)
        self.cv.itemconfigure(self.preview_item, image=self.preview_photo)
        self.has_preview = True
        return True

    def load_bundle(self, name):
        if name not in self.cache:
            self.cache[name] = joblib.load(ROOT / "models" / f"{name}.joblib")
        return self.cache[name]

    def classify(self, path, count=True):
        image = load_gray_image(path)
        if image is None or not self.show_preview(path):
            messagebox.showerror("Error", "Could not read this image.")
            return
        self.path = path

        bundle = self.load_bundle(self.available[self.model])
        features = extract_features(image)[bundle["feature_type"]]
        pred = int(bundle["model"].predict([features])[0])

        tumor = bundle["class_names"][pred] == "tumor"
        self.result = "tumor" if tumor else "ok"
        self.set_text(self.res_text, "TUMOR DETECTED" if tumor else "NO TUMOR")
        self.cv.itemconfigure(self.shadows[self.res_text],
                              fill="#5a2018" if tumor else "#1c4a08")
        self.set_text(self.detail, f"Model: {self.model}")
        self.set_text(self.caption, short(os.path.basename(path), 40))
        self.set_text(self.last, "last image: " + short(os.path.basename(path), 24))
        if count:
            self.count += 1
            self.set_text(self.counter, self.digits())
        self.sync()


def main():
    models_dir = ROOT / "models"
    available = {label: name for label, name in MODELS.items()
                 if (models_dir / f"{name}.joblib").exists()}
    if not available:
        raise SystemExit("No trained model found in the models folder. "
                         "Run python src\\train.py first.")
    App(available).mainloop()


if __name__ == "__main__":
    main()