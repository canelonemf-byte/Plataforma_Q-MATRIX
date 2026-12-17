# Registro de Auditoría Pre-Commit

## Estado de Validación (`SUB-ORQ-AUDIT` + `BOT-GITHUB-05`)
- **Estado actual:** `PASS` (tras resolver bloqueos de sintaxis en `ansatz_hamiltonian.py`, añadir `__init__.py` en `src/` y normalizar `parametros_simbolicos.csv`).
- **Etiquetas verificadas:** `[HECHO]`, `[MODELO]`, `[HIPÓTESIS]`, `[NO_CONFIRMADO]`.
- **Comprobaciones automáticas activas:**
  1. Ausencia de archivos prohibidos (`.env`, `.bak`, `.tmp`, `.log`, cachés).
  2. Ausencia de archivos duplicados no vacíos (hash SHA-256).
  3. Unidades SI y etiquetas válidas en `data/parametros_simbolicos.csv`.
  4. Etiquetas de evidencia presentes en documentos de `docs/`.
