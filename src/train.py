from pathlib import Path
import cv2
import joblib
import numpy as np

from skimage.feature import hog, local_binary_pattern
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)

ROOT = Path(__file__).resolve().parent
if not (ROOT / "dataset").exists():
    ROOT = ROOT.parent          # script is inside src\

DATASET = ROOT / "dataset"
IMAGE_SIZE = (128, 128)
CLASS_NAMES = ["no_tumor", "tumor"]
RANDOM_STATE = 42


def load_gray_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def extract_hog(image):
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )


def extract_lbp_histogram(image):
    lbp = local_binary_pattern(image, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    hist = hist.astype("float32")
    hist /= (hist.sum() + 1e-8)
    return hist


def extract_features(image):
    h = extract_hog(image)
    l = extract_lbp_histogram(image)
    return {"hog": h, "lbp": l, "hog_lbp": np.concatenate([h, l])}


def load_dataset():
    features = {"hog": [], "lbp": [], "hog_lbp": []}
    labels = []
    paths = []

    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = DATASET / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing folder: {class_dir}")

        for path in sorted(class_dir.iterdir()):
            if not path.is_file():
                continue
            image = load_gray_image(path)
            if image is None:
                print("Skipped unreadable file:", path)
                continue

            vectors = extract_features(image)
            for key in features:
                features[key].append(vectors[key])
            labels.append(label)
            paths.append(str(path))

    for key in features:
        features[key] = np.asarray(features[key], dtype=np.float32)

    return features, np.asarray(labels), paths


def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\n====", name, "====")
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print(classification_report(
        y_test, pred, target_names=CLASS_NAMES, zero_division=0
    ))
    print("Confusion matrix [rows=true, columns=predicted]:")
    print(confusion_matrix(y_test, pred))
    return model


def main():
    X, y, paths = load_dataset()
    print("Total readable images:", len(y))
    print("No-tumor:", int(np.sum(y == 0)))
    print("Tumor:", int(np.sum(y == 1)))

    if len(np.unique(y)) != 2:
        raise ValueError("Both classes must contain readable images.")

    # Image-level split: a classroom fallback. Prefer a patient-grouped
    # split if patient IDs are available.
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    y_train, y_test = y[train_idx], y[test_idx]
    paths_test = np.asarray(paths)[test_idx]

    models_dir = ROOT / "models"
    results_dir = ROOT / "results"
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    def svm():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", class_weight="balanced"))
        ])

    tuned_svm = GridSearchCV(
        svm(),
        param_grid={"classifier__C": [1, 10],
                    "classifier__gamma": ["scale", 0.0003]},
        cv=3, scoring="f1", n_jobs=-1
    )

    experiments = [
        ("HOG + SVM", "hog", svm()),
        ("LBP + SVM", "lbp", svm()),
        ("HOG + LBP + SVM", "hog_lbp", svm()),
        ("HOG + LBP + KNN", "hog_lbp", Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5))
        ])),
        ("HOG + LBP + SVM tuned", "hog_lbp", tuned_svm),
    ]

    summary = []
    for name, key, model in experiments:
        trained = evaluate(name, model, X[key][train_idx], X[key][test_idx],
                           y_train, y_test)
        if isinstance(trained, GridSearchCV):
            print("Best parameters:", trained.best_params_)
            trained = trained.best_estimator_

        safe_name = name.lower().replace(" + ", "_").replace(" ", "_")
        joblib.dump(
            {"model": trained, "feature_type": key,
             "image_size": IMAGE_SIZE, "class_names": CLASS_NAMES},
            models_dir / f"{safe_name}.joblib"
        )

        pred = trained.predict(X[key][test_idx])
        wrong = paths_test[pred != y_test]
        (results_dir / f"misclassified_{safe_name}.txt").write_text(
            "\n".join(wrong), encoding="utf-8"
        )

        p, r, f1, _ = precision_recall_fscore_support(
            y_test, pred, average="binary", zero_division=0
        )
        summary.append((name, accuracy_score(y_test, pred), p, r, f1))

    print("\nSUMMARY")
    for row in summary:
        print(f"{row[0]} | accuracy={row[1]:.4f} | "
              f"precision={row[2]:.4f} | recall={row[3]:.4f} | f1={row[4]:.4f}")


if __name__ == "__main__":
    main()