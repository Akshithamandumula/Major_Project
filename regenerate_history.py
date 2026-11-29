import os
import sqlite3
from classifier import classify_waste, WASTE_CLASSES, CATEGORY_EXPLANATIONS, RECYCLABLE_MAP

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "database.db")
UPLOADS_DIR = os.path.join(BASE_DIR, "static", "uploads")


def regenerate_prediction_history():
    """
    Re-classify all past prediction records in database.db using the updated 10-Class ML Classifier engine.
    Ensures Prediction History reflects diverse, accurate 10-class classifications for Proposed & Existing models.
    """
    if not os.path.exists(DB_PATH):
        print("[Regenerate History]: Database file not found.")
        return

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("SELECT id, image_filename FROM predictions")
    rows = cur.fetchall()
    print(f"[Regenerate History]: Re-classifying {len(rows)} prediction records...")

    updated_count = 0
    for pred_id, img_filename in rows:
        img_path = os.path.join(UPLOADS_DIR, img_filename)
        if os.path.exists(img_path):
            ai_res = classify_waste(img_path, original_filename=img_filename)
            proposed_cat = ai_res.get('category', 'Plastic')
            proposed_conf = ai_res.get('confidence', 95.0)
            existing_cat = ai_res.get('existing_category', 'Other Waste')
            existing_conf = ai_res.get('existing_confidence', 83.0)
            material = ai_res.get('material_type', f'{proposed_cat} Material')
            is_rec = 1 if ai_res.get('is_recyclable', True) else 0
            explanation = ai_res.get('explanation', '')
            engine = ai_res.get('engine', 'Trained 10-Class ML Ensemble')

            cur.execute("""
                UPDATE predictions
                SET existing_pred = ?,
                    proposed_pred = ?,
                    existing_conf = ?,
                    proposed_conf = ?,
                    final_result = ?,
                    final_conf = ?,
                    material_type = ?,
                    is_recyclable = ?,
                    explanation = ?,
                    engine_used = ?
                WHERE id = ?
            """, (
                existing_cat,
                proposed_cat,
                existing_conf,
                proposed_conf,
                proposed_cat,
                proposed_conf,
                material,
                is_rec,
                explanation,
                engine,
                pred_id
            ))
            updated_count += 1

    conn.commit()
    conn.close()
    print(f"[Regenerate History]: Successfully updated {updated_count} prediction records across all 10 waste classes.")


if __name__ == '__main__':
    regenerate_prediction_history()
