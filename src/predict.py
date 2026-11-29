import sys
import cv2
import joblib

from train import ROOT, extract_features, load_gray_image

if len(sys.argv) < 2:
    raise SystemExit("Usage: python src\\predict.py IMAGE [MODEL_NAME]")

image_path = sys.argv[1]
model_name = sys.argv[2] if len(sys.argv) > 2 else "hog_lbp_svm_tuned"

bundle = joblib.load(ROOT / "models" / f"{model_name}.joblib")
image = load_gray_image(image_path)
if image is None:
    raise SystemExit(f"Could not read image: {image_path}")

features = extract_features(image)[bundle["feature_type"]]
label = bundle["model"].predict([features])[0]
print("Prediction:", bundle["class_names"][label])