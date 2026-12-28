import csv
import io
import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from src.predict import get_predictor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_STORE_PATH = os.path.join(BASE_DIR, "data", "incidents_store.json")
_TMP_STORE_PATH = "/tmp/incidents_store.json"


def _resolve_store_path() -> str:
    data_dir = os.path.dirname(_DEFAULT_STORE_PATH)
    if os.access(data_dir, os.W_OK):
        return _DEFAULT_STORE_PATH
    return _TMP_STORE_PATH


STORE_PATH = _resolve_store_path()

# Curated, school-safe demonstration messages for initial seeding & live simulation
SEED_MESSAGES = [
    {
        "platform": "WhatsApp Groups",
        "sender": "Student_14 (Class 10A)",
        "message": "Nobody wants a younger kid like you in our senior robotics club, go back to middle school.",
        "status": "New",
        "hours_ago": 1,
    },
    {
        "platform": "Discord",
        "sender": "alex_k99",
        "message": "Stop embarrassing yourself in voice chat, you are so stupid and nobody likes you.",
        "status": "Under Review",
        "hours_ago": 3,
    },
    {
        "platform": "Instagram",
        "sender": "anon_page_10",
        "message": "Why do girls even try joining the coding team? Stick to something easier.",
        "status": "Confirmed",
        "hours_ago": 5,
    },
    {
        "platform": "X / Twitter",
        "sender": "campus_watch",
        "message": "People from your religion shouldn't even be allowed to lead the cultural committee.",
        "status": "New",
        "hours_ago": 8,
    },
    {
        "platform": "Online Communities",
        "sender": "forum_user_22",
        "message": "Go back to where you came from, nobody in this school wants your kind around.",
        "status": "Confirmed",
        "hours_ago": 14,
    },
    {
        "platform": "WhatsApp Groups",
        "sender": "Rohan_M",
        "message": "You are such a loser, don't bother showing up to tomorrow's practice.",
        "status": "Resolved",
        "hours_ago": 26,
    },
    {
        "platform": "Discord",
        "sender": "study_buddies",
        "message": "Hey everyone, I uploaded the physics lab notes to the shared drive!",
        "status": "False Positive",
        "hours_ago": 30,
    },
]

# Curated school-safe live monitoring feed messages (all classified by real ML model)
LIVE_DEMO_MESSAGES = [
    {"platform": "WhatsApp Groups", "sender": "Aarav S. (10-A)", "message": "Does anyone have the math homework questions from page 42?"},
    {"platform": "Discord", "sender": "gamer_tejas", "message": "You're just a little kid, you don't belong in high school tournaments."},
    {"platform": "Instagram", "sender": "class10_memes", "message": "Great job on the science fair presentation today team!"},
    {"platform": "WhatsApp Groups", "sender": "unknown_user", "message": "You are an idiot and everyone laughs behind your back."},
    {"platform": "X / Twitter", "sender": "school_forum", "message": "Girls are terrible at competitive programming, stop pretending."},
    {"platform": "Online Communities", "sender": "peer_support", "message": "Reminder: Debate club practice starts at 4 PM in Room 204."},
    {"platform": "Discord", "sender": "anon_member", "message": "People from your ethnic background always ruin group projects."},
    {"platform": "Instagram", "sender": "priya_v", "message": "Can someone share the history revision slides before Friday?"},
    {"platform": "X / Twitter", "sender": "debate_anon", "message": "Your religion is backward and shouldn't be respected here."},
    {"platform": "WhatsApp Groups", "sender": "kabir_10a", "message": "Looking forward to the inter-school basketball match this weekend!"},
]

# Curated Class 10 - Section A WhatsApp Demo Conversation
GROUP_DEMO_CONVERSATION = [
    {"sender": "Ananya (Class Rep)", "time": "10:14 AM", "message": "Good morning everyone! Please submit your science project topics by 3 PM today."},
    {"sender": "Rohan Verma", "time": "10:15 AM", "message": "Thanks Ananya, I already uploaded my solar energy model outline."},
    {"sender": "Vikram K.", "time": "10:16 AM", "message": "Why is a little kid like Aarav even in the advanced science group? Go back to junior class."},
    {"sender": "Meera Nair", "time": "10:17 AM", "message": "Hey, that's not fair. Everyone in Section A is welcome to contribute."},
    {"sender": "Unknown_92", "time": "10:18 AM", "message": "Shut up Meera, you are so stupid and nobody asked for your opinion."},
    {"sender": "Siddharth P.", "time": "10:19 AM", "message": "Let's keep the group focused on the project please. Here is the rubric PDF."},
    {"sender": "Unknown_92", "time": "10:20 AM", "message": "Girls shouldn't even be leading the robotics team anyway."},
    {"sender": "Aarav Sharma", "time": "10:21 AM", "message": "I finished the circuit diagram, sharing it with the team now."},
]

PLATFORM_BASELINES = {
    "WhatsApp Groups": {"analyzed": 14820, "flagged": 312},
    "Instagram": {"analyzed": 11450, "flagged": 268},
    "X / Twitter": {"analyzed": 9640, "flagged": 241},
    "Discord": {"analyzed": 7380, "flagged": 194},
    "Online Communities": {"analyzed": 4402, "flagged": 118},
}


class IncidentStore:
    def __init__(self) -> None:
        self.data: Dict[str, Any] = {}
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if os.path.exists(STORE_PATH):
            try:
                with open(STORE_PATH, "r", encoding="utf-8") as f:
                    self.data = json.load(f)
                if "incidents" in self.data:
                    return
            except Exception:
                pass

        predictor = get_predictor()
        now = datetime.now()
        incidents: List[Dict[str, Any]] = []
        for idx, item in enumerate(SEED_MESSAGES, start=1):
            pred = predictor.predict(item["message"])
            ts = now - timedelta(hours=item["hours_ago"])
            incidents.append({
                "id": f"INC-{1000 + idx}",
                "timestamp": ts.strftime("%Y-%m-%d %H:%M"),
                "date": ts.strftime("%Y-%m-%d"),
                "platform": item["platform"],
                "sender": item["sender"],
                "message": item["message"],
                "category": pred["category"],
                "short_category": pred["short_category"],
                "raw_label": pred["raw_label"],
                "risk": pred["risk_level"],
                "confidence": pred["confidence"],
                "status": item["status"],
                "hidden": False,
                "notes": "Auto-detected by CyberShield XGBoost NLP pipeline.",
                "history": [
                    {
                        "time": ts.strftime("%Y-%m-%d %H:%M"),
                        "action": f"Flagged by AI ({pred['short_category']}, {pred['confidence']}%)",
                        "actor": "CyberShield AI",
                    }
                ],
                "recommended_action": pred["recommended_action"],
            })

        self.data = {
            "next_id": 1000 + len(SEED_MESSAGES) + 1,
            "total_analyzed_offset": 47692,
            "platform_counts": PLATFORM_BASELINES,
            "incidents": incidents,
        }
        self._save()

    def _save(self) -> None:
        os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
        with open(STORE_PATH, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    def record_scanned_message(self, platform: str, is_flagged: bool) -> None:
        self.data["total_analyzed_offset"] = self.data.get("total_analyzed_offset", 47692) + 1
        pcounts = self.data.setdefault("platform_counts", PLATFORM_BASELINES)
        if platform in pcounts:
            pcounts[platform]["analyzed"] += 1
            if is_flagged:
                pcounts[platform]["flagged"] += 1
        self._save()

    def create_incident(
        self,
        platform: str,
        sender: str,
        message: str,
        prediction: Dict[str, Any],
    ) -> Dict[str, Any]:
        inc_id = f"INC-{self.data.get('next_id', 1008)}"
        self.data["next_id"] = self.data.get("next_id", 1008) + 1
        now = datetime.now()
        incident = {
            "id": inc_id,
            "timestamp": now.strftime("%Y-%m-%d %H:%M"),
            "date": now.strftime("%Y-%m-%d"),
            "platform": platform,
            "sender": sender or "Anonymous User",
            "message": message,
            "category": prediction["category"],
            "short_category": prediction["short_category"],
            "raw_label": prediction["raw_label"],
            "risk": prediction["risk_level"],
            "confidence": prediction["confidence"],
            "status": "New",
            "hidden": False,
            "notes": "",
            "history": [
                {
                    "time": now.strftime("%Y-%m-%d %H:%M"),
                    "action": f"Flagged by AI ({prediction['short_category']}, {prediction['confidence']}%)",
                    "actor": "CyberShield AI",
                }
            ],
            "recommended_action": prediction["recommended_action"],
        }
        self.data["incidents"].insert(0, incident)
        self._save()
        return incident

    def list_incidents(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        incidents = self.data.get("incidents", [])
        if status and status != "All Incidents":
            return [i for i in incidents if i["status"] == status]
        return incidents

    def update_incident(self, inc_id: str, action: str, note: Optional[str] = None) -> Optional[Dict[str, Any]]:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        action_status_map = {
            "confirm": ("Confirmed", "Confirmed as Cyberbullying"),
            "false_positive": ("False Positive", "Marked as False Positive"),
            "escalate": ("Under Review", "Escalated to Senior Administration"),
            "resolve": ("Resolved", "Incident Resolved & Closed"),
            "hide": (None, "Message Hidden in Demo Channel"),
        }
        if action not in action_status_map:
            return None

        new_status, log_label = action_status_map[action]
        for inc in self.data.get("incidents", []):
            if inc["id"] == inc_id:
                if new_status:
                    inc["status"] = new_status
                if action == "hide":
                    inc["hidden"] = True
                if note is not None and note.strip():
                    inc["notes"] = note.strip()
                inc.setdefault("history", []).append({
                    "time": now_str,
                    "action": log_label + (f" — Note: {note.strip()}" if note and note.strip() else ""),
                    "actor": "School Administrator",
                })
                self._save()
                return inc
        return None

    def get_overview(self) -> Dict[str, Any]:
        incidents = self.data.get("incidents", [])
        total_analyzed = self.data.get("total_analyzed_offset", 47692)
        pcounts = self.data.get("platform_counts", PLATFORM_BASELINES)

        total_flagged = sum(v["flagged"] for v in pcounts.values())
        pending_reviews = sum(1 for i in incidents if i["status"] in ("New", "Under Review"))
        resolved_count = sum(1 for i in incidents if i["status"] == "Resolved") + 842

        # Category distribution from real dataset + live incidents
        cat_counts = {
            "Age-Based": 7992,
            "Ethnicity-Based": 7961,
            "Gender-Based": 7973,
            "Religion-Based": 7998,
            "Other Cyberbullying": 7823,
            "Non-Cyberbullying": 7945,
        }
        for inc in incidents:
            sc = inc.get("short_category", "Other Cyberbullying")
            if sc in cat_counts:
                cat_counts[sc] += 1

        # 7-day activity series (clearly labeled telemetry + live today count)
        today = datetime.now()
        today_flagged = sum(1 for i in incidents if i["date"] == today.strftime("%Y-%m-%d"))
        activity_labels = [(today - timedelta(days=d)).strftime("%b %d") for d in range(6, -1, -1)]
        activity_scanned = [6420, 6810, 6590, 7120, 6940, 7310, 6502 + max(0, total_analyzed - 47692)]
        activity_detected = [142, 168, 151, 189, 174, 195, 114 + today_flagged]

        return {
            "metrics": {
                "messages_analyzed": total_analyzed,
                "bullying_detected": total_flagged,
                "pending_reviews": pending_reviews,
                "resolved_incidents": resolved_count,
            },
            "activity_series": {
                "labels": activity_labels,
                "scanned": activity_scanned,
                "detected": activity_detected,
            },
            "threat_distribution": cat_counts,
            "recent_incidents": incidents[:6],
            "channels": [
                {
                    "name": name,
                    "analyzed": vals["analyzed"],
                    "flagged": vals["flagged"],
                    "status": "DEMO MODE",
                }
                for name, vals in pcounts.items()
            ],
        }

    def get_analytics(self, days: int = 7) -> Dict[str, Any]:
        incidents = self.data.get("incidents", [])
        pcounts = self.data.get("platform_counts", PLATFORM_BASELINES)

        cat_counts: Dict[str, int] = {}
        risk_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
        status_counts = {"New": 0, "Under Review": 0, "Confirmed": 0, "False Positive": 0, "Resolved": 0}

        for inc in incidents:
            sc = inc.get("short_category", "Other Cyberbullying")
            cat_counts[sc] = cat_counts.get(sc, 0) + 1
            rk = inc.get("risk", "Medium")
            if rk in risk_counts:
                risk_counts[rk] += 1
            st = inc.get("status", "New")
            if st in status_counts:
                status_counts[st] += 1

        today = datetime.now()
        labels = [(today - timedelta(days=d)).strftime("%b %d") for d in range(days - 1, -1, -1)]
        base_trends = [12, 18, 15, 22, 19, 25, 16, 20, 14, 23, 21, 17, 24, len(incidents)]
        trend_values = base_trends[-days:] if days <= len(base_trends) else base_trends

        return {
            "category_distribution": cat_counts,
            "risk_distribution": risk_counts,
            "resolution_stats": status_counts,
            "platform_comparison": {
                name: {"analyzed": v["analyzed"], "flagged": v["flagged"]}
                for name, v in pcounts.items()
            },
            "daily_trends": {
                "labels": labels[-len(trend_values):],
                "values": trend_values,
            },
            "total_incidents": len(incidents),
        }

    def export_csv(self) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Incident ID", "Timestamp", "Platform", "Sender", "Message", "Category", "Risk", "Confidence (%)", "Status", "Notes"])
        for inc in self.data.get("incidents", []):
            writer.writerow([
                inc["id"],
                inc["timestamp"],
                inc["platform"],
                inc["sender"],
                inc["message"],
                inc["category"],
                inc["risk"],
                inc["confidence"],
                inc["status"],
                inc.get("notes", ""),
            ])
        return output.getvalue()


_store_instance: IncidentStore | None = None


def get_store() -> IncidentStore:
    global _store_instance
    if _store_instance is None:
        _store_instance = IncidentStore()
    return _store_instance
