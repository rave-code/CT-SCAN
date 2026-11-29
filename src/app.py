import base64
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import joblib

from train import ROOT, extract_features, load_gray_image

MODELS = {
    "HOG + LBP + SVM (tuned)": "hog_lbp_svm_tuned",
    "HOG + LBP + SVM": "hog_lbp_svm",
    "HOG + LBP + KNN": "hog_lbp_knn",
    "HOG + SVM": "hog_svm",
    "LBP + SVM": "lbp_svm",
}
PREVIEW_SIZE = 310


class App(tk.Tk):
    def __init__(self, available):
        super().__init__()
        self.title("Brain Tumor MRI Classifier")
        self.geometry("460x660")
        self.resizable(False, False)

        self.available = available
        self.cache = {}
        self.photo = None
        self.path = None

        ttk.Label(self, text="Brain Tumor MRI Classifier",
                  font=("Segoe UI", 16, "bold")).pack(pady=(18, 4))
        ttk.Label(self, text="Choose a model, then open an MRI image.",
                  foreground="#555555").pack()

        row = ttk.Frame(self)
        row.pack(pady=14)
        ttk.Label(row, text="Model:").pack(side="left", padx=(0, 8))
        self.model_var = tk.StringVar(value=list(available)[0])
        box = ttk.Combobox(row, textvariable=self.model_var,
                           values=list(available), state="readonly", width=28)
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", self.on_model_change)

        ttk.Button(self, text="Choose image...",
                   command=self.choose_image).pack(pady=4)

        frame = tk.Frame(self, width=PREVIEW_SIZE + 10, height=PREVIEW_SIZE + 10,
                         bg="#f3f3f3", relief="groove", bd=2)
        frame.pack(pady=14)
        frame.pack_propagate(False)
        self.preview = tk.Label(frame, text="No image selected",
                                bg="#f3f3f3", fg="#777777")
        self.preview.pack(expand=True, fill="both")

        self.result = tk.Label(self, text="", font=("Segoe UI", 22, "bold"))
        self.result.pack(pady=(8, 2))
        self.detail = ttk.Label(self, text="", foreground="#555555")
        self.detail.pack()

        ttk.Label(self, text="Educational project. Not a medical diagnosis.",
                  foreground="#888888").pack(side="bottom", pady=14)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Choose an MRI image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("All files", "*.*")],
        )
        if path:
            self.classify(path)

    def on_model_change(self, _event=None):
        if self.path:
            self.classify(self.path)

    def show_preview(self, path):
        img = cv2.imread(path)
        if img is None:
            return False
        h, w = img.shape[:2]
        scale = min(PREVIEW_SIZE / w, PREVIEW_SIZE / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return False
        self.photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()))
        self.preview.config(image=self.photo, text="")
        return True

    def load_bundle(self, name):
        if name not in self.cache:
            self.cache[name] = joblib.load(ROOT / "models" / f"{name}.joblib")
        return self.cache[name]

    def classify(self, path):
        image = load_gray_image(path)
        if image is None or not self.show_preview(path):
            messagebox.showerror("Error", "Could not read this image.")
            return
        self.path = path

        label = self.model_var.get()
        bundle = self.load_bundle(self.available[label])
        features = extract_features(image)[bundle["feature_type"]]
        pred = int(bundle["model"].predict([features])[0])

        if bundle["class_names"][pred] == "tumor":
            self.result.config(text="TUMOR DETECTED", fg="#c0392b")
        else:
            self.result.config(text="NO TUMOR", fg="#27ae60")
        self.detail.config(text=f"Model: {label}")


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