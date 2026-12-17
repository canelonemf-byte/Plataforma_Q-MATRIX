"""[MODELO] Pipeline de ingesta y trazabilidad de literatura abierta (OpenAlex CC0 y arXiv API).

Reglas legales y de rigor integradas:
- Solo consulta y almacena metadatos bibliograficos y URLs oficiales (nunca textos completos ©).
- Deduplicacion por identificador persistente normalizado (DOI / arXiv ID / OpenAlex ID).
- Marcado automatico `PENDIENTE_REVISION_LICENCIA` si la licencia falta o es ambigua.
"""

from __future__ import annotations

import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

OPENALEX_ENDPOINT = "https://api.openalex.org/works"
ARXIV_ENDPOINT = "https://export.arxiv.org/api/query"

CSV_COLUMNS = [
    "id_persistente",
    "fuente",
    "titulo",
    "autores",
    "anio",
    "licencia_detectada",
    "url_oficial",
    "estado_verificacion",
    "etiqueta_evidencia",
]

EXPLICIT_OPEN_LICENSES = {
    "cc0",
    "cc-by",
    "cc-by-4.0",
    "cc-by-sa",
    "cc-by-sa-4.0",
    "cc-by-nc",
    "cc-by-nc-4.0",
    "public-domain",
    "mit",
    "apache-2.0",
}

AMBIGUOUS_OR_EMPTY_LICENSES = {
    "",
    "none",
    "null",
    "unknown",
    "other",
    "implied-oa",
    "publisher-specific-oa",
    "unspecified",
}


def normalize_doi(raw_doi: str | None) -> str:
    """Normaliza un DOI eliminando prefijos de URL y espacios."""
    if not raw_doi:
        return ""
    doi = raw_doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix) :]
    return doi.strip()


def normalize_arxiv_id(raw_id: str | None) -> str:
    """Extrae el identificador base de arXiv sin sufijo de version (v1, v2, ...)."""
    if not raw_id:
        return ""
    val = raw_id.strip()
    if "/abs/" in val:
        val = val.split("/abs/", 1)[1]
    if "v" in val:
        base, _, ver = val.rpartition("v")
        if base and ver.isdigit():
            val = base
    return val.lower()


def classify_license(raw_license: str | None) -> tuple[str, str, str]:
    """Evalua la licencia detectada y asigna estado de verificacion y etiqueta de evidencia."""
    cleaned = (raw_license or "").strip()
    lowered = cleaned.lower()

    if lowered in AMBIGUOUS_OR_EMPTY_LICENSES:
        label = cleaned if cleaned else "NO_ESPECIFICADA"
        return label, "PENDIENTE_REVISION_LICENCIA", "NO_CONFIRMADO"

    if lowered in EXPLICIT_OPEN_LICENSES or lowered.startswith("cc-by") or lowered.startswith("cc0"):
        return cleaned, "VERIFICADO_ABIERTA", "HECHO"

    return cleaned, "PENDIENTE_REVISION_LICENCIA", "NO_CONFIRMADO"


def _http_get_bytes(url: str, user_agent: str, timeout_s: float = 15.0) -> bytes:
    """Realiza una peticion HTTP GET segura con cabecera User-Agent y manejo de errores."""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Error HTTP {exc.code} al consultar {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Error de red al consultar {url}: {exc.reason}") from exc


def parse_openalex_response(payload: dict) -> list[dict[str, str]]:
    """Convierte el JSON de OpenAlex en registros normalizados (solo metadatos)."""
    records: list[dict[str, str]] = []
    for work in payload.get("results", []):
        doi = normalize_doi(work.get("doi"))
        openalex_id = (work.get("id") or "").strip()
        pid = f"doi:{doi}" if doi else f"openalex:{openalex_id.rsplit('/', 1)[-1].lower()}"

        title = " ".join((work.get("title") or "").split())
        authors_list = [
            (a.get("author") or {}).get("display_name", "").strip()
            for a in work.get("authorships", [])
        ]
        authors = "; ".join(name for name in authors_list if name)
        year = str(work.get("publication_year") or "")

        loc = work.get("primary_location") or work.get("best_oa_location") or {}
        raw_license = loc.get("license")
        lic_label, verif_status, evidence_tag = classify_license(raw_license)

        official_url = (
            (f"https://doi.org/{doi}" if doi else "")
            or (loc.get("landing_page_url") or "")
            or openalex_id
        )

        records.append(
            {
                "id_persistente": pid,
                "fuente": "OpenAlex_CC0",
                "titulo": title,
                "autores": authors,
                "anio": year,
                "licencia_detectada": lic_label,
                "url_oficial": official_url,
                "estado_verificacion": verif_status,
                "etiqueta_evidencia": evidence_tag,
            }
        )
    return records


def parse_arxiv_response(xml_bytes: bytes) -> list[dict[str, str]]:
    """Convierte el XML Atom de arXiv en registros normalizados (solo metadatos)."""
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    root = ET.fromstring(xml_bytes)
    records: list[dict[str, str]] = []

    for entry in root.findall("atom:entry", ns):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        arxiv_id = normalize_arxiv_id(raw_id)
        doi_elem = entry.find("arxiv:doi", ns)
        doi = normalize_doi(doi_elem.text if doi_elem is not None else "")

        pid = f"doi:{doi}" if doi else f"arxiv:{arxiv_id}"
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
        authors = "; ".join(
            (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("atom:author", ns)
            if (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
        )
        published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
        year = published[:4] if len(published) >= 4 else ""

        raw_license = entry.findtext("atom:rights", default="", namespaces=ns)
        lic_label, verif_status, evidence_tag = classify_license(raw_license)

        official_url = raw_id or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "")

        records.append(
            {
                "id_persistente": pid,
                "fuente": "arXiv_API",
                "titulo": title,
                "autores": authors,
                "anio": year,
                "licencia_detectada": lic_label,
                "url_oficial": official_url,
                "estado_verificacion": verif_status,
                "etiqueta_evidencia": evidence_tag,
            }
        )
    return records


def deduplicate_records(records: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Deduplica registros por id_persistente, priorizando entradas con licencia verificada."""
    by_id: dict[str, dict[str, str]] = {}
    for rec in records:
        pid = rec.get("id_persistente", "").strip()
        if not pid:
            continue
        existing = by_id.get(pid)
        if existing is None:
            by_id[pid] = rec
            continue
        if (
            existing.get("estado_verificacion") == "PENDIENTE_REVISION_LICENCIA"
            and rec.get("estado_verificacion") == "VERIFICADO_ABIERTA"
        ):
            by_id[pid] = rec
    return list(by_id.values())


def fetch_openalex(
    query: str,
    max_results: int = 10,
    mailto: str = "",
    rate_limit_s: float = 0.2,
) -> list[dict[str, str]]:
    """Consulta metadatos en OpenAlex API respetando el limite de tasa."""
    params = {"search": query, "per-page": str(max_results)}
    if mailto:
        params["mailto"] = mailto
    url = f"{OPENALEX_ENDPOINT}?{urllib.parse.urlencode(params)}"
    ua = f"QMatrixOpenScienceFetcher/0.1 (mailto:{mailto})" if mailto else "QMatrixOpenScienceFetcher/0.1"
    raw = _http_get_bytes(url, user_agent=ua)
    time.sleep(max(0.0, rate_limit_s))
    return parse_openalex_response(json.loads(raw.decode("utf-8")))


def fetch_arxiv(
    query: str,
    max_results: int = 10,
    rate_limit_s: float = 3.0,
) -> list[dict[str, str]]:
    """Consulta metadatos en arXiv API respetando el intervalo recomendado (3 s)."""
    params = {
        "search_query": f"all:{query}",
        "start": "0",
        "max_results": str(max_results),
    }
    url = f"{ARXIV_ENDPOINT}?{urllib.parse.urlencode(params)}"
    raw = _http_get_bytes(url, user_agent="QMatrixOpenScienceFetcher/0.1")
    time.sleep(max(0.0, rate_limit_s))
    return parse_arxiv_response(raw)


def export_verified_csv(records: Iterable[dict[str, str]], output_path: Path) -> Path:
    """Exporta los metadatos deduplicados al CSV canonico con las 9 columnas requeridas."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow({col: rec.get(col, "") for col in CSV_COLUMNS})
    return output_path


def run_pipeline(
    keywords: list[str],
    output_csv: Path = Path("data/fuentes_abiertas_verificadas.csv"),
    max_results_per_source: int = 5,
    mailto: str = "",
) -> list[dict[str, str]]:
    """Ejecuta consultas en OpenAlex y arXiv, deduplica y exporta el CSV."""
    query = " ".join(kw.strip() for kw in keywords if kw.strip())
    if not query:
        raise ValueError("Debe proporcionar al menos una palabra clave.")

    collected: list[dict[str, str]] = []
    for fetcher in (
        lambda: fetch_openalex(query, max_results=max_results_per_source, mailto=mailto),
        lambda: fetch_arxiv(query, max_results=max_results_per_source),
    ):
        try:
            collected.extend(fetcher())
        except (RuntimeError, json.JSONDecodeError, ET.ParseError) as exc:
            print(f"[AVISO] Fallo parcial en consulta externa: {exc}")

    unique_records = deduplicate_records(collected)
    export_verified_csv(unique_records, output_csv)
    return unique_records


if __name__ == "__main__":
    default_keywords = ["hexagonal boron nitride", "spin defect", "quantum metamaterial"]
    results = run_pipeline(default_keywords)
    print(f"Registros exportados (deduplicados): {len(results)}")
