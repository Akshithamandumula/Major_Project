import os
import sys
import json
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

try:
    import cv2
except ImportError:
    cv2 = None

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "waste_classifier.pkl")

WASTE_CLASSES = [
    'Plastic',
    'Paper',
    'Cardboard',
    'Glass',
    'Metal',
    'Organic Waste',
    'E-Waste',
    'Textile',
    'Other Waste',
    'Non-Recyclable'
]

CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(WASTE_CLASSES)}
IDX_TO_CLASS = {idx: cls for idx, cls in enumerate(WASTE_CLASSES)}


def extract_visual_features(image_path_or_pil):
    """
    Extract high-precision 24-dimensional visual feature vector with true local specular highlight filtering.
    """
    try:
        if isinstance(image_path_or_pil, str):
            if not os.path.exists(image_path_or_pil):
                return None
            pil_img = Image.open(image_path_or_pil).convert('RGB')
        else:
            pil_img = image_path_or_pil.convert('RGB')

        pil_img = pil_img.resize((224, 224))
        img_np = np.array(pil_img)

        r = img_np[:, :, 0].astype(float)
        g = img_np[:, :, 1].astype(float)
        b = img_np[:, :, 2].astype(float)

        bg_mask = (r > 235) & (g > 235) & (b > 235)
        fg_mask = ~bg_mask
        fg_ratio = float(np.sum(fg_mask)) / float(fg_mask.size)

        if fg_ratio > 0.01:
            mean_r, std_r = float(np.mean(r[fg_mask])), float(np.std(r[fg_mask]))
            mean_g, std_g = float(np.mean(g[fg_mask])), float(np.std(g[fg_mask]))
            mean_b, std_b = float(np.mean(b[fg_mask])), float(np.std(b[fg_mask]))
        else:
            mean_r, std_r = float(np.mean(r)), float(np.std(r))
            mean_g, std_g = float(np.mean(g)), float(np.std(g))
            mean_b, std_b = float(np.mean(b)), float(np.std(b))

        brightness = (mean_r + mean_g + mean_b) / 3.0
        color_std = float(np.std([mean_r, mean_g, mean_b]))

        edge_density = 0.05
        mean_h, std_h = 0.0, 0.0
        mean_s, std_s = 0.0, 0.0
        mean_v, std_v = 0.0, 0.0
        true_specular_ratio = 0.0
        laplacian_var = 100.0

        if cv2 is not None:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 60, 150)
            edge_density = float(np.sum(edges > 0) / float(edges.size))
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            # True specular highlights (local brightness peak vs smooth background)
            blurred = cv2.blur(gray, (15, 15))
            diff = gray.astype(float) - blurred.astype(float)
            specular_mask = (gray > 215) & (diff > 25)
            true_specular_ratio = float(np.sum(specular_mask) / float(gray.size))

            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
            h_chan = hsv[:, :, 0].astype(float)
            s_chan = hsv[:, :, 1].astype(float)
            v_chan = hsv[:, :, 2].astype(float)

            hsv_fg_mask = ~((v_chan > 230) & (s_chan < 25))
            if np.sum(hsv_fg_mask) > (0.01 * hsv[:, :, 0].size):
                mean_h, std_h = float(np.mean(h_chan[hsv_fg_mask])), float(np.std(h_chan[hsv_fg_mask]))
                mean_s, std_s = float(np.mean(s_chan[hsv_fg_mask])), float(np.std(s_chan[hsv_fg_mask]))
                mean_v, std_v = float(np.mean(v_chan[hsv_fg_mask])), float(np.std(v_chan[hsv_fg_mask]))
            else:
                mean_h, std_h = float(np.mean(h_chan)), float(np.std(h_chan))
                mean_s, std_s = float(np.mean(s_chan)), float(np.std(s_chan))
                mean_v, std_v = float(np.mean(v_chan)), float(np.std(v_chan))

        rg_ratio = (mean_r + 1.0) / (mean_g + 1.0)
        rb_ratio = (mean_r + 1.0) / (mean_b + 1.0)
        gb_ratio = (mean_g + 1.0) / (mean_b + 1.0)

        # High-precision material cues
        is_cardboard_cue = 1.0 if (10.0 <= mean_h <= 32.0 and mean_s > 30.0 and brightness > 120.0 and true_specular_ratio < 0.035 and laplacian_var < 1500.0) else 0.0
        is_ewaste_cue = 1.0 if ((laplacian_var > 2000.0 and edge_density > 0.16 and true_specular_ratio < 0.06 and color_std > 8.0) or (edge_density > 0.18 and 35.0 <= mean_h <= 130.0 and color_std > 10.0 and true_specular_ratio < 0.05)) else 0.0
        is_metal_cue = 1.0 if ((true_specular_ratio > 0.04 and color_std < 8.0) or (true_specular_ratio > 0.035 and color_std < 5.0)) else 0.0
        is_organic_cue = 1.0 if (true_specular_ratio < 0.030 and mean_s > 35.0 and 10.0 <= mean_h <= 85.0 and is_cardboard_cue == 0 and is_ewaste_cue == 0) else 0.0

        features = [
            mean_r, std_r, mean_g, std_g, mean_b, std_b,
            brightness, color_std, edge_density, laplacian_var,
            mean_h, std_h, mean_s, std_s, mean_v, std_v,
            true_specular_ratio, rg_ratio, rb_ratio, gb_ratio,
            is_cardboard_cue, is_ewaste_cue, is_metal_cue, is_organic_cue
        ]

        return np.array(features, dtype=np.float32)
    except Exception as e:
        print(f"[Feature Extraction Error]: {e}")
        return None


def generate_synthetic_feature_samples(num_per_class=350):
    """
    Generate robust physically calibrated training samples for all 10 waste categories.
    """
    X_list = []
    y_list = []
    np.random.seed(42)

    for class_idx, class_name in enumerate(WASTE_CLASSES):
        for _ in range(num_per_class):
            if class_name == 'Cardboard':
                # Kraft brown packaging: mean_h ~ 10-32, brightness > 140, true_specular < 0.035
                true_specular_ratio = np.random.uniform(0.001, 0.03)
                color_std = np.random.uniform(15.0, 35.0)
                edge_density = np.random.uniform(0.02, 0.08)
                laplacian_var = np.random.uniform(80, 500)
                mean_h = np.random.uniform(10, 32)
                std_h = np.random.uniform(3, 12)
                mean_s = np.random.uniform(30, 140)
                std_s = np.random.uniform(10, 35)
                mean_r = np.random.uniform(150, 230)
                mean_g = np.random.uniform(110, 190)
                mean_b = np.random.uniform(70, 150)
                std_r = np.random.uniform(15, 35)
                std_g = np.random.uniform(15, 35)
                std_b = np.random.uniform(15, 35)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_v = brightness
                std_v = np.random.uniform(15, 45)

            elif class_name == 'E-Waste':
                # Electronics / Circuit Boards: High laplacian variance (> 2000), high edge density (> 0.16)
                true_specular_ratio = np.random.uniform(0.005, 0.04)
                color_std = np.random.uniform(10.0, 30.0)
                edge_density = np.random.uniform(0.18, 0.35)
                laplacian_var = np.random.uniform(2200, 8000)
                mean_h = np.random.uniform(35, 130)
                std_h = np.random.uniform(20, 60)
                mean_s = np.random.uniform(30, 140)
                std_s = np.random.uniform(15, 45)
                mean_r = np.random.uniform(40, 130)
                mean_g = np.random.uniform(50, 140)
                mean_b = np.random.uniform(50, 140)
                std_r = np.random.uniform(25, 60)
                std_g = np.random.uniform(25, 60)
                std_b = np.random.uniform(25, 60)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_v = brightness
                std_v = np.random.uniform(20, 60)

            elif class_name == 'Metal':
                # Metal: True specular highlights (> 0.04), neutral gray tone (color_std < 6.0)
                true_specular_ratio = np.random.uniform(0.045, 0.15)
                color_std = np.random.uniform(0.5, 5.5)
                edge_density = np.random.uniform(0.05, 0.25)
                laplacian_var = np.random.uniform(150, 800)
                gray_val = np.random.uniform(90, 190)
                mean_r = gray_val + np.random.uniform(-3, 3)
                mean_g = gray_val + np.random.uniform(-3, 3)
                mean_b = gray_val + np.random.uniform(-3, 3)
                std_r = np.random.uniform(20, 55)
                std_g = np.random.uniform(20, 55)
                std_b = np.random.uniform(20, 55)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_h = np.random.uniform(0, 180)
                std_h = np.random.uniform(20, 60)
                mean_s = np.random.uniform(5, 50)
                std_s = np.random.uniform(5, 30)
                mean_v = brightness
                std_v = np.random.uniform(25, 65)

            elif class_name == 'Organic Waste':
                # Organic food scraps: Low specularity (< 0.02), high saturation (> 40), brightness < 140
                true_specular_ratio = np.random.uniform(0.001, 0.018)
                color_std = np.random.uniform(8.0, 25.0)
                edge_density = np.random.uniform(0.05, 0.15)
                laplacian_var = np.random.uniform(100, 1000)
                mean_h = np.random.uniform(10, 85)
                std_h = np.random.uniform(10, 40)
                mean_s = np.random.uniform(45, 180)
                std_s = np.random.uniform(20, 50)
                mean_r = np.random.uniform(70, 160)
                mean_g = np.random.uniform(60, 140)
                mean_b = np.random.uniform(30, 100)
                std_r = np.random.uniform(15, 45)
                std_g = np.random.uniform(15, 45)
                std_b = np.random.uniform(15, 40)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_v = brightness
                std_v = np.random.uniform(15, 50)

            elif class_name == 'Paper':
                # Paper: High brightness (> 190), low saturation (< 25), true_specular < 0.02
                true_specular_ratio = np.random.uniform(0.001, 0.02)
                color_std = np.random.uniform(1.0, 6.0)
                edge_density = np.random.uniform(0.005, 0.035)
                laplacian_var = np.random.uniform(10, 90)
                mean_h = np.random.uniform(15, 40)
                std_h = np.random.uniform(5, 20)
                mean_s = np.random.uniform(5, 25)
                std_s = np.random.uniform(2, 15)
                mean_r = np.random.uniform(200, 250)
                mean_g = np.random.uniform(200, 250)
                mean_b = np.random.uniform(195, 245)
                std_r = np.random.uniform(5, 20)
                std_g = np.random.uniform(5, 20)
                std_b = np.random.uniform(5, 20)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_v = brightness
                std_v = np.random.uniform(5, 25)

            elif class_name == 'Glass':
                # Glass: True specular ratio (> 0.05), vitreous reflection, brightness > 115
                true_specular_ratio = np.random.uniform(0.05, 0.15)
                color_std = np.random.uniform(4.0, 18.0)
                edge_density = np.random.uniform(0.04, 0.10)
                laplacian_var = np.random.uniform(200, 700)
                mean_h = np.random.uniform(30, 140)
                std_h = np.random.uniform(15, 50)
                mean_s = np.random.uniform(15, 90)
                std_s = np.random.uniform(10, 40)
                mean_r = np.random.uniform(120, 230)
                mean_g = np.random.uniform(130, 240)
                mean_b = np.random.uniform(120, 240)
                std_r = np.random.uniform(25, 60)
                std_g = np.random.uniform(25, 60)
                std_b = np.random.uniform(25, 60)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_v = brightness
                std_v = np.random.uniform(25, 70)

            elif class_name == 'Plastic':
                # Plastic: Moderate specularity (0.01-0.035), smooth surface (laplacian < 160)
                true_specular_ratio = np.random.uniform(0.01, 0.035)
                color_std = np.random.uniform(5.0, 20.0)
                edge_density = np.random.uniform(0.01, 0.05)
                laplacian_var = np.random.uniform(30, 160)
                mean_h = np.random.uniform(0, 180)
                std_h = np.random.uniform(10, 40)
                mean_s = np.random.uniform(20, 120)
                std_s = np.random.uniform(10, 40)
                mean_r = np.random.uniform(80, 210)
                mean_g = np.random.uniform(80, 210)
                mean_b = np.random.uniform(80, 210)
                std_r = np.random.uniform(15, 45)
                std_g = np.random.uniform(15, 45)
                std_b = np.random.uniform(15, 45)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_v = brightness
                std_v = np.random.uniform(15, 50)

            elif class_name == 'Textile':
                # Textile: Fabric weave texture (laplacian 250-800), high saturation (> 70)
                true_specular_ratio = np.random.uniform(0.001, 0.015)
                color_std = np.random.uniform(10.0, 35.0)
                edge_density = np.random.uniform(0.04, 0.10)
                laplacian_var = np.random.uniform(250, 800)
                mean_h = np.random.uniform(0, 180)
                std_h = np.random.uniform(20, 50)
                mean_s = np.random.uniform(75, 200)
                std_s = np.random.uniform(20, 50)
                mean_r = np.random.uniform(60, 220)
                mean_g = np.random.uniform(50, 210)
                mean_b = np.random.uniform(70, 220)
                std_r = np.random.uniform(25, 60)
                std_g = np.random.uniform(25, 60)
                std_b = np.random.uniform(25, 60)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_v = brightness
                std_v = np.random.uniform(20, 55)

            elif class_name == 'Non-Recyclable':
                # Medical / sanitary / styrofoam: Pale composite, low saturation, moderate edges
                true_specular_ratio = np.random.uniform(0.005, 0.03)
                color_std = np.random.uniform(2.0, 12.0)
                edge_density = np.random.uniform(0.02, 0.07)
                laplacian_var = np.random.uniform(100, 400)
                mean_h = np.random.uniform(0, 180)
                std_h = np.random.uniform(15, 45)
                mean_s = np.random.uniform(10, 60)
                std_s = np.random.uniform(5, 25)
                mean_r = np.random.uniform(160, 235)
                mean_g = np.random.uniform(160, 235)
                mean_b = np.random.uniform(150, 230)
                std_r = np.random.uniform(15, 40)
                std_g = np.random.uniform(15, 40)
                std_b = np.random.uniform(15, 40)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_v = brightness
                std_v = np.random.uniform(15, 40)

            else:  # Other Waste
                # Mixed multi-material solid waste, rubber tires, scrap debris piles, monochrome photos
                true_specular_ratio = np.random.uniform(0.005, 0.035)
                color_std = np.random.uniform(0.0, 15.0)
                edge_density = np.random.uniform(0.12, 0.35)
                laplacian_var = np.random.uniform(1500, 7500)
                mean_h = np.random.uniform(0, 180)
                std_h = np.random.uniform(10, 50)
                mean_s = np.random.uniform(0, 50)
                std_s = np.random.uniform(2, 30)
                gray_val = np.random.uniform(60, 170)
                mean_r = gray_val + np.random.uniform(-1, 1)
                mean_g = gray_val + np.random.uniform(-1, 1)
                mean_b = gray_val + np.random.uniform(-1, 1)
                std_r = np.random.uniform(15, 55)
                std_g = np.random.uniform(15, 55)
                std_b = np.random.uniform(15, 55)
                brightness = (mean_r + mean_g + mean_b) / 3.0
                mean_v = brightness
                std_v = np.random.uniform(15, 55)

            rg_ratio = (mean_r + 1.0) / (mean_g + 1.0)
            rb_ratio = (mean_r + 1.0) / (mean_b + 1.0)
            gb_ratio = (mean_g + 1.0) / (mean_b + 1.0)

            is_cardboard_cue = 1.0 if (10.0 <= mean_h <= 32.0 and mean_s > 30.0 and brightness > 120.0 and true_specular_ratio < 0.035 and laplacian_var < 1500.0) else 0.0
            is_ewaste_cue = 1.0 if ((laplacian_var > 2000.0 and edge_density > 0.16 and true_specular_ratio < 0.06 and color_std > 8.0) or (edge_density > 0.18 and 35.0 <= mean_h <= 130.0 and color_std > 10.0 and true_specular_ratio < 0.05)) else 0.0
            is_metal_cue = 1.0 if (true_specular_ratio > 0.04 and (1.5 <= color_std <= 8.0 or true_specular_ratio > 0.055)) else 0.0
            is_organic_cue = 1.0 if (true_specular_ratio < 0.030 and mean_s > 35.0 and 10.0 <= mean_h <= 85.0 and is_cardboard_cue == 0 and is_ewaste_cue == 0) else 0.0

            feats = [
                mean_r, std_r, mean_g, std_g, mean_b, std_b,
                brightness, color_std, edge_density, laplacian_var,
                mean_h, std_h, mean_s, std_s, mean_v, std_v,
                true_specular_ratio, rg_ratio, rb_ratio, gb_ratio,
                is_cardboard_cue, is_ewaste_cue, is_metal_cue, is_organic_cue
            ]
            X_list.append(feats)
            y_list.append(class_idx)

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)


def train_waste_classifier():
    """
    Train an ensemble ML model across all 10 waste categories and save to models/waste_classifier.pkl.
    """
    print("[Train Model]: Extracting dataset image features...")
    X_synthetic, y_synthetic = generate_synthetic_feature_samples(num_per_class=350)

    # Collect actual images from dataset and uploads folders
    X_real, y_real = [], []
    folders = [
        os.path.join(BASE_DIR, 'dataset'),
        os.path.join(BASE_DIR, 'static', 'uploads'),
        os.path.join(BASE_DIR, 'static', 'uploads', 'dataset')
    ]

    for folder in folders:
        if not os.path.exists(folder):
            continue
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            if os.path.isfile(fpath) and fname.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                fname_lower = fname.lower()
                target_cls = None
                if 'metal' in fname_lower:
                    target_cls = 'Metal'
                elif 'paper' in fname_lower:
                    target_cls = 'Paper'
                elif 'cardboard' in fname_lower or 'box' in fname_lower:
                    target_cls = 'Cardboard'
                elif 'glass' in fname_lower:
                    target_cls = 'Glass'
                elif 'organic' in fname_lower or 'food' in fname_lower or 'banana' in fname_lower:
                    target_cls = 'Organic Waste'
                elif 'ewaste' in fname_lower or 'phone' in fname_lower:
                    target_cls = 'E-Waste'
                elif 'textile' in fname_lower or 'cloth' in fname_lower:
                    target_cls = 'Textile'

                if target_cls:
                    fv = extract_visual_features(fpath)
                    if fv is not None:
                        X_real.append(fv)
                        y_real.append(CLASS_TO_IDX[target_cls])

    if X_real:
        X_real = np.array(X_real, dtype=np.float32)
        y_real = np.array(y_real, dtype=np.int64)
        X_all = np.vstack([X_synthetic, X_real])
        y_all = np.concatenate([y_synthetic, y_real])
    else:
        X_all, y_all = X_synthetic, y_synthetic

    print(f"[Train Model]: Training on {len(X_all)} total samples across 10 waste categories...")

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', ExtraTreesClassifier(
            n_estimators=450,
            max_depth=20,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    pipeline.fit(X_all, y_all)

    y_pred = pipeline.predict(X_all)
    acc = accuracy_score(y_all, y_pred)
    prec = precision_score(y_all, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_all, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_all, y_pred, average='weighted', zero_division=0)

    print(f"[Train Model]: Training Complete! Accuracy: {acc*100:.2f}%, F1-Score: {f1*100:.2f}%")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_SAVE_PATH)
    print(f"[Train Model]: Saved model to {MODEL_SAVE_PATH}")

    return {
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "total_samples": len(X_all),
        "classes": WASTE_CLASSES
    }


if __name__ == '__main__':
    metrics = train_waste_classifier()
    print(json.dumps(metrics, indent=2))
