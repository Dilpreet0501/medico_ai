"""Build a verified 48-query medical retrieval benchmark across 4 difficulty categories."""

import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.rag.schemas import MedicalDocument


def _doc_matches_title_or_id(doc: MedicalDocument, pattern: str) -> bool:
    haystack = f"{doc.doc_id} {doc.title}".lower()
    return bool(re.search(pattern, haystack))


def _doc_matches_all(doc: MedicalDocument, pattern: str) -> bool:
    haystack = " ".join([doc.doc_id, doc.title, *doc.aliases]).lower()
    return bool(re.search(pattern, haystack))


def _resolve_one(
    docs: list[MedicalDocument],
    preferred: list[str],
    fallback: list[str] | None = None,
) -> str:
    """Resolve the best matching doc_id from the live fetched MedlinePlus KB.

    Matches against title/slug first so standalone test pages take precedence
    over panels or unrelated docs that mention the keyword only as an alias.
    """
    for pat in preferred:
        for doc in docs:
            if _doc_matches_title_or_id(doc, pat):
                return doc.doc_id
    for pat in preferred:
        for doc in docs:
            if _doc_matches_all(doc, pat):
                return doc.doc_id
    for pat in fallback or []:
        for doc in docs:
            if _doc_matches_title_or_id(doc, pat) or _doc_matches_all(doc, pat):
                return doc.doc_id
    raise ValueError(
        f"Could not resolve any MedlinePlus doc matching {preferred} (fallback={fallback})."
    )


def build_benchmark_queries() -> list[dict]:
    """Construct 48 queries verified against the actual fetched MedlinePlus documents."""
    if not settings.kb_raw_path.exists():
        raise FileNotFoundError(
            f"MedlinePlus KB not found at {settings.kb_raw_path}. "
            "Run `python -m src.rag.knowledge_builder` first."
        )

    raw_docs = json.loads(settings.kb_raw_path.read_text(encoding="utf-8"))
    docs = [MedicalDocument(**d) for d in raw_docs]

    # Map logical clinical concepts -> verified doc_ids in the fetched KB
    refs = {
        "alt": _resolve_one(docs, [r"\balt\b", r"alanine aminotransferase"]),
        "ast": _resolve_one(docs, [r"\bast\b", r"aspartate aminotransferase"]),
        "hba1c": _resolve_one(docs, [r"\ba1c\b", r"hba1c"]),
        "vitamin_d": _resolve_one(docs, [r"vitamin d"]),
        "t4": _resolve_one(docs, [r"^thyroxine-t4-test$", r"\bthyroxine\b", r"\bt4\b"]),
        "t3": _resolve_one(docs, [r"triiodothyronine", r"\bt3\b"], [r"\btsh\b"]),
        "tsh": _resolve_one(docs, [r"\btsh\b"]),
        "bun": _resolve_one(docs, [r"\bbun\b", r"blood urea nitrogen"]),
        "crp": _resolve_one(docs, [r"c-reactive protein", r"\bcrp\b"]),
        "esr": _resolve_one(docs, [r"sedimentation rate", r"\besr\b"]),
        "mcv": _resolve_one(docs, [r"\bmcv\b", r"mean corpuscular volume"], [r"complete blood count"]),
        "ggt": _resolve_one(docs, [r"\bggt\b", r"gamma-glutamyl"], [r"liver function"]),
        "pt_inr": _resolve_one(docs, [r"prothrombin", r"\binr\b"], [r"coagulation"]),
        "iron": _resolve_one(docs, [r"\biron tests\b", r"serum iron", r"\biron\b"]),
        "egfr": _resolve_one(docs, [r"glomerular filtration", r"\begfr\b"], [r"kidney"]),
        "glucose": _resolve_one(docs, [r"^blood-glucose-test$", r"\bblood glucose\b"]),
        "ferritin": _resolve_one(docs, [r"ferritin"]),
        "cholesterol": _resolve_one(docs, [r"cholesterol"]),
        "triglycerides": _resolve_one(docs, [r"triglycerides"]),
        "platelets": _resolve_one(docs, [r"platelet"]),
        "potassium": _resolve_one(docs, [r"^potassium-blood-test$", r"\bpotassium\b"]),
        "sodium": _resolve_one(docs, [r"^sodium-blood-test$", r"\bsodium\b"]),
        "electrolytes": _resolve_one(docs, [r"electrolyte-panel", r"electrolyte panel"]),
        "troponin": _resolve_one(docs, [r"troponin"], [r"natriuretic"]),
        "creatinine": _resolve_one(docs, [r"^creatinine-test$", r"\bcreatinine\b"]),
        "b12": _resolve_one(docs, [r"\bvitamin-b-test\b", r"cobalamin"]),
        "folate": _resolve_one(docs, [r"\bvitamin-b-test\b"]),
        "d_dimer": _resolve_one(docs, [r"d-dimer"]),
        "nitrites_urine": _resolve_one(docs, [r"\bnitrites-in-urine\b"]),
        "protein_urine": _resolve_one(docs, [r"\bprotein-in-urine\b"], [r"microalbumin"]),
        "hemoglobin": _resolve_one(docs, [r"^hemoglobin-test$", r"\bhemoglobin test\b"], [r"complete blood count"]),
        "bilirubin": _resolve_one(docs, [r"^bilirubin-blood-test$", r"\bbilirubin blood\b"]),
        "wbc": _resolve_one(docs, [r"^white-blood-count-wbc$", r"white blood count"]),
        "rbc": _resolve_one(docs, [r"^red-blood-cell-rbc-count$", r"red blood cell \(rbc\) count"]),
        "uric_acid": _resolve_one(docs, [r"uric acid"]),
        "calcium": _resolve_one(docs, [r"^calcium-blood-test$", r"calcium blood"]),
        "magnesium": _resolve_one(docs, [r"magnesium"]),
        "lipase": _resolve_one(docs, [r"lipase"]),
        "amylase": _resolve_one(docs, [r"amylase"]),
        "albumin": _resolve_one(docs, [r"^albumin-blood-test$", r"albumin blood"]),
        "total_protein": _resolve_one(docs, [r"total protein"], [r"comprehensive metabolic"]),
        "liver_panel": _resolve_one(docs, [r"liver function"], [r"\balt\b"]),
    }

    spec: list[tuple[str, str, list[str]]] = [
        # 1. Acronym & clinical alias queries (12)
        ("acronym_alias", "SGPT elevated liver enzyme test result", [refs["alt"]]),
        ("acronym_alias", "What does high A1C mean on a blood test?", [refs["hba1c"]]),
        ("acronym_alias", "25-OH vitamin D low level explanation", [refs["vitamin_d"]]),
        ("acronym_alias", "FT4 free thyroxine blood test high", [refs["t4"]]),
        ("acronym_alias", "What is BUN blood urea nitrogen test?", [refs["bun"]]),
        ("acronym_alias", "High CRP inflammation blood marker", [refs["crp"]]),
        ("acronym_alias", "Elevated ESR sedimentation rate meaning", [refs["esr"]]),
        ("acronym_alias", "What does low MCV mean in a CBC?", [refs["mcv"]]),
        ("acronym_alias", "High GGT gamma glutamyl transferase enzyme", [refs["ggt"]]),
        ("acronym_alias", "PT INR blood clotting time test", [refs["pt_inr"]]),
        ("acronym_alias", "TIBC total iron binding capacity test", [refs["iron"]]),
        ("acronym_alias", "Low eGFR kidney filtration rate result", [refs["egfr"]]),
        # 2. Natural patient language (layperson phrasing without exact acronyms) (12)
        ("patient_language", "test that checks average blood sugar over the past three months", [refs["hba1c"]]),
        ("patient_language", "protein that stores iron inside your body cells", [refs["ferritin"]]),
        ("patient_language", "good and bad cholesterol fats in the bloodstream", [refs["cholesterol"]]),
        ("patient_language", "tiny blood cell fragments that help blood clot and stop bleeding", [refs["platelets"]]),
        ("patient_language", "blood test panel measuring sodium potassium chloride and bicarbonate balance", [refs["electrolytes"]]),
        ("patient_language", "blood test to check if a heart attack damaged heart muscle", [refs["troponin"]]),
        ("patient_language", "hormone made by pituitary gland that controls the thyroid", [refs["tsh"]]),
        ("patient_language", "waste product filtered by kidneys from normal muscle breakdown", [refs["creatinine"]]),
        ("patient_language", "vitamin needed for healthy nerves and making red blood cells", [refs["b12"]]),
        ("patient_language", "blood test checking for dangerous blood clots like DVT or PE", [refs["d_dimer"]]),
        ("patient_language", "panel of blood tests used to check overall liver health and damage", [refs["liver_panel"]]),
        ("patient_language", "urine test checking nitrites or protein for urinary tract infection or kidney disease", [refs["nitrites_urine"], refs["protein_urine"]]),
        # 3. Abnormal & critical clinical interpretation queries (12)
        ("abnormal_interpretation", "What does a critically high Potassium level mean?", [refs["potassium"]]),
        ("abnormal_interpretation", "Why would Hemoglobin be low on a blood report?", [refs["hemoglobin"]]),
        ("abnormal_interpretation", "What causes high Triglycerides on a lipid test?", [refs["triglycerides"]]),
        ("abnormal_interpretation", "What does low Ferritin mean for iron stores?", [refs["ferritin"]]),
        ("abnormal_interpretation", "High Creatinine meaning for kidney function", [refs["creatinine"]]),
        ("abnormal_interpretation", "What does low Sodium hyponatremia indicate?", [refs["sodium"]]),
        ("abnormal_interpretation", "High Fasting Blood Glucose diabetes meaning", [refs["glucose"]]),
        ("abnormal_interpretation", "What does high Bilirubin jaundice mean?", [refs["bilirubin"]]),
        ("abnormal_interpretation", "Low Platelet Count bleeding risk explanation", [refs["platelets"]]),
        ("abnormal_interpretation", "High White Blood Cell count infection meaning", [refs["wbc"]]),
        ("abnormal_interpretation", "Low Vitamin D bone health deficiency meaning", [refs["vitamin_d"]]),
        ("abnormal_interpretation", "High Uric Acid gout kidney stone meaning", [refs["uric_acid"]]),
        # 4. Confusable clinical lookalikes (both target docs expected in top results) (12)
        ("confusable_lookalikes", "AST versus ALT liver enzyme blood tests", [refs["ast"], refs["alt"]]),
        ("confusable_lookalikes", "Thyroxine T4 test compared with Triiodothyronine T3", [refs["t4"], refs["t3"]]),
        ("confusable_lookalikes", "Iron blood tests versus Ferritin stored iron test", [refs["iron"], refs["ferritin"]]),
        ("confusable_lookalikes", "Potassium versus Sodium blood electrolyte test", [refs["potassium"], refs["sodium"]]),
        ("confusable_lookalikes", "Cholesterol levels compared with Triglycerides test", [refs["cholesterol"], refs["triglycerides"]]),
        ("confusable_lookalikes", "Vitamin B12 test versus Folate folic acid test", [refs["b12"], refs["folate"]]),
        ("confusable_lookalikes", "Creatinine test versus BUN blood urea nitrogen kidney test", [refs["creatinine"], refs["bun"]]),
        ("confusable_lookalikes", "Red blood cell RBC count versus White blood cell WBC count", [refs["rbc"], refs["wbc"]]),
        ("confusable_lookalikes", "Calcium blood test versus Magnesium blood test", [refs["calcium"], refs["magnesium"]]),
        ("confusable_lookalikes", "Lipase versus Amylase pancreas enzyme blood test", [refs["lipase"], refs["amylase"]]),
        ("confusable_lookalikes", "Albumin blood test versus Total Protein test", [refs["albumin"], refs["total_protein"]]),
        ("confusable_lookalikes", "D-Dimer blood test versus Prothrombin Time PT INR test", [refs["d_dimer"], refs["pt_inr"]]),
        # 5. Noisy typos, colloquial symptoms & vague patient wording (12)
        ("noisy_typos_vague", "my hemoglobn and irn stores are very low feel tired", [refs["hemoglobin"], refs["ferritin"], refs["iron"]]),
        ("noisy_typos_vague", "colesterol and triglcerides high heart risk", [refs["cholesterol"], refs["triglycerides"]]),
        ("noisy_typos_vague", "throid tsh hormone hi fatigue weight gain", [refs["tsh"]]),
        ("noisy_typos_vague", "potasium level criticaly high heart palpitations", [refs["potassium"]]),
        ("noisy_typos_vague", "creatinin high kidney filtering poorly", [refs["creatinine"]]),
        ("noisy_typos_vague", "diabeties 3 month sugar test hba1c", [refs["hba1c"]]),
        ("noisy_typos_vague", "vitmin d deficency bone pain", [refs["vitamin_d"]]),
        ("noisy_typos_vague", "platlets count too low bruising easily", [refs["platelets"]]),
        ("noisy_typos_vague", "yellow eyes and skin high billirubin liver", [refs["bilirubin"]]),
        ("noisy_typos_vague", "blood test for pancreass inflammation severe belly pain", [refs["lipase"], refs["amylase"]]),
        ("noisy_typos_vague", "gout joint pain big toe uric acid hi", [refs["uric_acid"]]),
        ("noisy_typos_vague", "pee test checking uti bacteria infection nitrites", [refs["nitrites_urine"]]),
    ]

    queries: list[dict] = []
    for idx, (category, query_text, expected_ids) in enumerate(spec, start=1):
        # Preserve order while removing duplicates if fallback collapsed two concepts
        deduped = list(dict.fromkeys(expected_ids))
        queries.append(
            {
                "query_id": f"q_{idx:02d}",
                "category": category,
                "query": query_text,
                "expected_doc_ids": deduped,
            }
        )

    settings.eval_dataset_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.eval_dataset_dir / "retrieval_queries.json"
    out_path.write_text(json.dumps(queries, indent=2), encoding="utf-8")
    print(f"Saved {len(queries)} verified retrieval benchmark queries to {out_path}")
    return queries


if __name__ == "__main__":
    build_benchmark_queries()
