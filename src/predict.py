import os
from typing import Any, Dict, List
import joblib
import numpy as np

from src.preprocess import full_preprocess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cyberbullying_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
STAGE1_PATH = os.path.join(BASE_DIR, "models", "stage1_binary_model.pkl")

CATEGORY_META: Dict[str, Dict[str, str]] = {
    "age": {
        "display": "Age-Based Cyberbullying",
        "short": "Age-Based",
        "description": "Targeted harassment, exclusion, or demeaning remarks referencing a student's age or grade level.",
        "action": "Flag for teacher review; notify grade-level counselor and document incident.",
    },
    "ethnicity": {
        "display": "Ethnicity-Based Cyberbullying",
        "short": "Ethnicity-Based",
        "description": "Racial, ethnic, or cultural slurs, stereotyping, or identity-targeted hostility.",
        "action": "Flag for teacher review & escalate to School Administrator; preserve evidence.",
    },
    "gender": {
        "display": "Gender-Based Cyberbullying",
        "short": "Gender-Based",
        "description": "Sexist remarks, gender-based ridicule, or targeted harassment based on gender identity.",
        "action": "Flag for teacher review; escalate to Student Welfare Lead for restorative action.",
    },
    "religion": {
        "display": "Religion-Based Cyberbullying",
        "short": "Religion-Based",
        "description": "Derogatory statements or intolerance directed at religious beliefs, practices, or identity.",
        "action": "Flag for teacher review & escalate to School Administrator; log incident report.",
    },
    "other_cyberbullying": {
        "display": "Other Cyberbullying",
        "short": "Other Cyberbullying",
        "description": "Personal insults, intimidation, social exclusion, or general abusive language.",
        "action": "Flag for teacher review; monitor conversation and hide message if confirmed.",
    },
    "not_cyberbullying": {
        "display": "Non-Cyberbullying",
        "short": "Non-Cyberbullying",
        "description": "No harmful, abusive, or bullying intent detected by the NLP classifier.",
        "action": "No moderation action required. Continue standard passive monitoring.",
    },
}


class CyberShieldPredictor:
    """Wrapper around the trained Word+Char TF-IDF + Calibrated/LogisticRegression pipeline."""

    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH)
        self.encoder = joblib.load(ENCODER_PATH)
        self.stage1 = joblib.load(STAGE1_PATH) if os.path.exists(STAGE1_PATH) else None
        self.classes: List[str] = list(self.encoder.classes_)
        self.tfidf = self.model.named_steps.get("tfidf")

    def _get_word_vectorizer(self):
        if self.tfidf is None:
            return None
        if hasattr(self.tfidf, "transformer_list"):
            for name, trans in self.tfidf.transformer_list:
                if name == "word":
                    return trans
        if hasattr(self.tfidf, "get_feature_names_out"):
            return self.tfidf
        return None

    def _extract_key_tokens(self, cleaned_text: str, raw_text: str) -> List[str]:
        vec_model = self._get_word_vectorizer()
        if not vec_model or not cleaned_text:
            return []
        vec = vec_model.transform([cleaned_text])
        feature_names = vec_model.get_feature_names_out()
        indices = vec.nonzero()[1]
        if len(indices) == 0:
            return []
        scores = [(feature_names[idx], float(vec[0, idx])) for idx in indices]
        scores.sort(key=lambda x: x[1], reverse=True)
        raw_lower = raw_text.lower()
        tokens = []
        for term, _ in scores[:8]:
            if len(term) >= 3 and any(part in raw_lower for part in term.split()):
                tokens.append(term)
        return tokens[:4]

    def predict(self, text: str) -> Dict[str, Any]:
        raw_text = (text or "").strip()
        if not raw_text:
            return {
                "raw_label": "not_cyberbullying",
                "category": "Non-Cyberbullying",
                "short_category": "Non-Cyberbullying",
                "status": "NO CYBERBULLYING DETECTED",
                "is_bullying": False,
                "needs_review": False,
                "confidence": 0.0,
                "binary_bullying_prob": 0.0,
                "risk_level": "Low",
                "explanation": "Empty message provided.",
                "recommended_action": "Enter a message to analyze.",
                "probabilities": {CATEGORY_META[c]["short"]: 0.0 for c in self.classes},
                "highlighted_tokens": [],
                "preprocessed_text": "",
            }

        cleaned = full_preprocess(raw_text)
        model_input = cleaned if cleaned else raw_text.lower()

        probs = self.model.predict_proba([model_input])[0]
        sorted_idx = np.argsort(probs)[::-1]
        top_idx = int(sorted_idx[0])
        second_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else top_idx

        top_label = self.classes[top_idx]
        top_prob = float(probs[top_idx])
        second_prob = float(probs[second_idx])
        margin = top_prob - second_prob
        confidence_pct = round(top_prob * 100, 1)

        # Auxiliary Stage-1 binary bullying probability
        s1_bully_prob = float(self.stage1.predict_proba([model_input])[0][1]) if self.stage1 else (1.0 - float(probs[self.classes.index("not_cyberbullying")]))
        s1_bully_pct = round(s1_bully_prob * 100, 1)

        top_is_bullying = top_label != "not_cyberbullying"
        meta = CATEGORY_META.get(top_label, CATEGORY_META["other_cyberbullying"])

        # Validated 3-outcome decision logic (never hide a bullying signal as Safe)
        if top_is_bullying:
            if top_prob >= 0.55 and margin >= 0.08:
                status = "POTENTIAL CYBERBULLYING DETECTED"
                needs_review = False
                is_bullying = True
                explanation = meta["description"]
                recommended_action = meta["action"]
            else:
                status = "POTENTIAL CYBERBULLYING – HUMAN REVIEW REQUIRED"
                needs_review = True
                is_bullying = True
                explanation = (
                    f"Potential {meta['short']} signal detected ({confidence_pct}% confidence, "
                    f"binary bullying score {s1_bully_pct}%), but class separation is close "
                    f"({CATEGORY_META[self.classes[second_idx]]['short']} at {round(second_prob*100,1)}%). "
                    "Human moderator verification is required."
                )
                recommended_action = "Flag for teacher review immediately; do not treat as safe."
        else:
            # Top label is not_cyberbullying: only mark Safe when evidence is strong & Stage-1 agrees
            if top_prob >= 0.58 and s1_bully_prob < 0.65:
                status = "NO CYBERBULLYING DETECTED"
                needs_review = False
                is_bullying = False
                explanation = meta["description"]
                recommended_action = meta["action"]
            else:
                status = "POTENTIAL CYBERBULLYING – HUMAN REVIEW REQUIRED"
                needs_review = True
                is_bullying = True
                explanation = (
                    f"Non-Cyberbullying confidence is borderline ({confidence_pct}%, "
                    f"binary bullying risk {s1_bully_pct}%). Routing to human review to prevent false negatives."
                )
                recommended_action = "Flag for teacher review to verify conversational context."

        # Risk classification
        if not is_bullying:
            risk_level = "Low"
        elif needs_review:
            risk_level = "Medium"
        elif top_label in ("ethnicity", "religion") and top_prob >= 0.75:
            risk_level = "Critical"
        elif top_prob >= 0.75:
            risk_level = "High"
        elif top_prob >= 0.55:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        prob_map = {
            CATEGORY_META[self.classes[i]]["short"]: round(float(probs[i]) * 100, 1)
            for i in range(len(self.classes))
        }

        return {
            "raw_label": top_label,
            "category": meta["display"],
            "short_category": meta["short"],
            "status": status,
            "is_bullying": is_bullying,
            "needs_review": needs_review,
            "confidence": confidence_pct,
            "binary_bullying_prob": s1_bully_pct,
            "risk_level": risk_level,
            "explanation": explanation,
            "recommended_action": recommended_action,
            "probabilities": prob_map,
            "highlighted_tokens": self._extract_key_tokens(model_input, raw_text),
            "preprocessed_text": cleaned,
        }


_predictor_instance: CyberShieldPredictor | None = None


def get_predictor() -> CyberShieldPredictor:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = CyberShieldPredictor()
    return _predictor_instance
