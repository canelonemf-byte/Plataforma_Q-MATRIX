"""Pruebas unitarias locales (sin red) para open_science_fetcher.py."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.bots.open_science_fetcher import (
    CSV_COLUMNS,
    deduplicate_records,
    export_verified_csv,
    parse_arxiv_response,
    parse_openalex_response,
)

MOCK_OPENALEX_PAYLOAD = {
    "results": [
        {
            "id": "W1000001",
            "doi": "doi:10.1234/qmatrix.2026.01",
            "title": "Spin defects in hexagonal boron nitride metamaterials",
            "publication_year": 2026,
            "authorships": [{"author": {"display_name": "Ana Perez"}}],
            "primary_location": {
                "license": "cc-by-4.0",
                "landing_page_url": "doi:10.1234/qmatrix.2026.01",
            },
        },
        {
            "id": "W1000002",
            "doi": None,
            "title": "Ambiguous license study in nanobiology",
            "publication_year": 2025,
            "authorships": [{"author": {"display_name": "Luis Gomez"}}],
            "primary_location": {
                "license": "implied-oa",
                "landing_page_url": "W1000002",
            },
        },
    ]
}

MOCK_ARXIV_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>2601.00001v1</id>
    <published>2026-01-15T00:00:00Z</published>
    <title>Spin defects in hexagonal boron nitride metamaterials</title>
    <author><name>Ana Perez</name></author>
    <arxiv:doi>10.1234/qmatrix.2026.01</arxiv:doi>
  </entry>
  <entry>
    <id>2602.00002v2</id>
    <published>2026-02-10T00:00:00Z</published>
    <title>Logarithmic biosensors on 2D substrates</title>
    <author><name>Marta Ruiz</name></author>
  </entry>
</feed>
"""


class TestOpenScienceFetcher(unittest.TestCase):
    def test_license_marking_and_deduplication(self) -> None:
        oa_records = parse_openalex_response(MOCK_OPENALEX_PAYLOAD)
        ax_records = parse_arxiv_response(MOCK_ARXIV_XML)

        self.assertEqual(oa_records[0]["estado_verificacion"], "VERIFICADO_ABIERTA")
        self.assertEqual(oa_records[0]["etiqueta_evidencia"], "HECHO")
        self.assertEqual(oa_records[1]["estado_verificacion"], "PENDIENTE_REVISION_LICENCIA")
        self.assertEqual(oa_records[1]["etiqueta_evidencia"], "NO_CONFIRMADO")

        self.assertEqual(ax_records[1]["estado_verificacion"], "PENDIENTE_REVISION_LICENCIA")
        self.assertEqual(ax_records[1]["id_persistente"], "arxiv:2602.00002")

        merged = deduplicate_records(ax_records + oa_records)
        self.assertEqual(len(merged), 3)
        by_id = {r["id_persistente"]: r for r in merged}
        self.assertEqual(
            by_id["doi:10.1234/qmatrix.2026.01"]["estado_verificacion"],
            "VERIFICADO_ABIERTA",
        )

    def test_csv_export_columns(self) -> None:
        records = deduplicate_records(parse_openalex_response(MOCK_OPENALEX_PAYLOAD))
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "fuentes_abiertas_verificadas.csv"
            export_verified_csv(records, csv_path)
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, CSV_COLUMNS)
                rows = list(reader)
                self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
