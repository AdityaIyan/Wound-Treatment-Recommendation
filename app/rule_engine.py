import json
from pathlib import Path
from typing import Any, Dict, List
# ================== LOAD RULES FROM JSON ==================
RULES_PATH = Path(__file__).resolve().parent.parent / "data" / "rules_knowledge.json"

try:
    with RULES_PATH.open("r", encoding="utf-8") as f:
        RULES: List[Dict[str, Any]] = json.load(f)
    print(f"[rule_engine] Loaded rules from {RULES_PATH} (total {len(RULES)})")
except FileNotFoundError:
    print(f"[rule_engine] WARNING: rules_knowledge.json not found at {RULES_PATH}")
    RULES = []


# ================== HELPER FUNCTIONS ==================

def _drop_tidak_ada(values: Any) -> List[str]:
    """
    Ubah None / string / list menjadi list[str] dan buang nilai 'Tidak ada'.
    Ini untuk membersihkan jawaban dari frontend.
    """
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    cleaned: List[str] = []
    for v in values:
        if v is None:
            continue
        v = str(v).strip()
        if not v:
            continue
        if v.lower() == "tidak ada":
            # treat 'Tidak ada' sebagai 'tidak ada kondisi / gejala'
            continue
        cleaned.append(v)
    return cleaned


def _intersects(list_a: List[str], list_b: List[str]) -> bool:
    """True kalau ada irisan antara dua list string."""
    return bool(set(list_a) & set(list_b))


# ================== BUILD FACTS FROM FRONTEND ==================

def build_facts(predicted_label: str, answers: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ubah data dari frontend jadi 'facts' yang dipakai dalam rule engine.
    Field disesuaikan dengan chat_questions.json yang kamu pakai.
    """
    riwayat = _drop_tidak_ada(answers.get("riwayat_penyakit"))
    gejala = _drop_tidak_ada(answers.get("gejala_tambahan"))

    facts: Dict[str, Any] = {
        "wound_type": predicted_label,
        "riwayat_penyakit": riwayat,
        "ukuran_luka": answers.get("ukuran_luka"),
        "gejala_tambahan": gejala,
        "durasi": answers.get("durasi"),
    }
    return facts


# ================== MATCHING SATU KONDISI RULE ==================

def match_condition(cond: Dict[str, Any], facts: Dict[str, Any]) -> bool:
    """
    Cek apakah satu blok 'if' pada rule cocok dengan fakta user.

    Mendukung key:
      - wound_type
      - ukuran_luka_in
      - durasi_in
      - gejala_tambahan_any / gejala_tambahan_not_any
      - riwayat_penyakit_any / riwayat_penyakit_not_any
      - any: [sub-cond, ...]
      - all: [sub-cond, ...]
    """
    for key, value in cond.items():
        # 1) simple equality
        if key == "wound_type":
            if facts.get("wound_type") != value:
                return False

        # 2) ukuran_luka_in
        elif key == "ukuran_luka_in":
            if facts.get("ukuran_luka") not in value:
                return False

        # 3) durasi_in
        elif key == "durasi_in":
            if facts.get("durasi") not in value:
                return False

        # 4) gejala_tambahan_any / not_any
        elif key == "gejala_tambahan_any":
            gejala = facts.get("gejala_tambahan", [])
            if not _intersects(gejala, value):
                return False

        elif key == "gejala_tambahan_not_any":
            gejala = facts.get("gejala_tambahan", [])
            if _intersects(gejala, value):
                return False

        # 5) riwayat_penyakit_any / not_any
        elif key == "riwayat_penyakit_any":
            riw = facts.get("riwayat_penyakit", [])
            if not _intersects(riw, value):
                return False

        elif key == "riwayat_penyakit_not_any":
            riw = facts.get("riwayat_penyakit", [])
            if _intersects(riw, value):
                return False

        # 6) kombinasi ANY / ALL (list of sub-conditions)
        elif key == "any":
            # True kalau ada minimal satu sub-condition yang match
            if not any(match_condition(sub, facts) for sub in value):
                return False

        elif key == "all":
            # True kalau semua sub-condition match
            if not all(match_condition(sub, facts) for sub in value):
                return False

        else:
            # key lain yang belum kita definisikan → diabaikan (anggap selalu cocok)
            continue

    return True


# ================== MERGE HASIL DARI BANYAK RULE ==================

TRIAGE_RANK = {
    "self-care": 1,
    "urgent-24h": 2,
    "emergency-now": 3
}


def _unique_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        if not x:
            continue
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def simplify_text_list(items: List[str]) -> List[str]:
    """
    Hilangkan kalimat duplikat serta gabungkan rekomendasi yang mirip
    (misal semua yang bicara 'kompres dingin' jadi satu kalimat inti).
    """
    cleaned: List[str] = []
    seen: set = set()

    # mapping keyword → kalimat canonical
    KEYWORDS = {
        "kompres dingin": "Gunakan kompres dingin 15–20 menit pada fase awal untuk mengurangi bengkak.",
        "kompres hangat": "Kompres hangat dapat digunakan setelah pembengkakan berkurang.",
        "istirahat": "Istirahatkan area memar dan hindari benturan ulang.",
        "parasetamol": "Parasetamol bisa digunakan untuk mengurangi nyeri bila diperlukan.",
        # 'hindari' kita biarkan apa adanya (warning biasanya spesifik)
        # jadi None → pakai kalimat asli
        "hindari": None,
    }

    for text in items:
        if not text:
            continue
        low = text.lower()

        matched_keyword = None
        for key, canonical in KEYWORDS.items():
            if key in low:
                matched_keyword = key
                break

        if matched_keyword is not None:
            canonical = KEYWORDS[matched_keyword]
            if canonical is None:
                # pakai kalimat asli (untuk 'hindari' dan warning spesifik)
                if text not in seen:
                    cleaned.append(text)
                    seen.add(text)
            else:
                if canonical not in seen:
                    cleaned.append(canonical)
                    seen.add(canonical)
        else:
            if text not in seen:
                cleaned.append(text)
                seen.add(text)

    return cleaned


def merge_results_by_dimension(matched_rules: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Dari semua rule yang match, pilih maksimal 1 rule per 'dimension' (size, duration, symptom, comorbid, overall),
    berdasarkan triage_level tertinggi. Lalu gabungkan hasilnya + sederhanakan teksnya.
    """
    # kelompokkan rule berdasarkan dimension
    dim_groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in matched_rules:
        dim = r.get("dimension", "default")
        dim_groups.setdefault(dim, []).append(r)

    # untuk tiap dimension, pilih rule dengan triage tertinggi
    chosen_rules: List[Dict[str, Any]] = []

    for dim, rules in dim_groups.items():
        best_rule = None
        best_score = -1
        for r in rules:
            t = r.get("then", {}).get("triage_level", "self-care")
            score = TRIAGE_RANK.get(t, 1)
            if score > best_score:
                best_score = score
                best_rule = r
        if best_rule:
            chosen_rules.append(best_rule)

    # sekarang gabungkan hasil dari chosen_rules
    best_triage = "self-care"
    triage_score = TRIAGE_RANK[best_triage]
    recs: List[str] = []
    otc: List[str] = []
    warns: List[str] = []
    infos: List[str] = []
    evidence: List[str] = []

    for rule in chosen_rules:
        then = rule.get("then", {})
        rid = rule.get("id", "")

        t = then.get("triage_level")
        if t and t in TRIAGE_RANK and TRIAGE_RANK[t] > triage_score:
            best_triage = t
            triage_score = TRIAGE_RANK[t]

        recs.extend(then.get("recommendations", []))
        otc.extend(then.get("otc", []))
        warns.extend(then.get("warnings", []))
        infos.extend(then.get("info", []))
        if rid:
            evidence.append(rid)

    # buang duplikat dulu, baru sederhanakan
    recs = _unique_preserve_order(recs)
    otc = _unique_preserve_order(otc)
    warns = _unique_preserve_order(warns)
    infos = _unique_preserve_order(infos)

    return {
        "triage_level": best_triage,
        "recommendations": simplify_text_list(recs),
        "otc": simplify_text_list(otc),
        "warnings": simplify_text_list(warns),
        "info": simplify_text_list(infos),
        "evidence": evidence
    }


def apply_rules(predicted_label: str, answers: Dict[str, Any]) -> Dict[str, Any]:
    facts = build_facts(predicted_label, answers)

    # Filter rule untuk jenis luka yang sesuai
    candidates = [r for r in RULES if r.get("scope") == predicted_label]

    matched: List[Dict[str, Any]] = []
    for rule in candidates:
        cond = rule.get("if", {})
        if match_condition(cond, facts):
            matched.append(rule)

    # Kalau tidak ada rule yang cocok → fallback aman & singkat
    if not matched:
        return {
            "triage_level": "self-care",
            "recommendations": [
                "Belum ada aturan spesifik untuk kombinasi kondisi ini. "
                "Tetap jaga kebersihan area luka dan segera periksa ke tenaga medis bila kondisi memburuk."
            ],
            "otc": [],
            "warnings": [],
            "info": [],
            "evidence": []
        }

    return merge_results_by_dimension(matched)
