# Proyecto Cuántico-Multiescala (Q-MATRIX)

Marco científico y computacional que acopla **nanotecnología**, **metamateriales**, **química reactiva**, **biología/biosensado**, **mecánica cuántica** y **algoritmos híbridos** sobre escalas logarítmicas y variable compleja.

## Modo de Ejecución y Backend

* **Backend activo:** `[MODELO]` Simulación numérica híbrida (`QUANTUM_BACKEND_MODE=simulator`, `NumPy` / `QuTiP`).
* **Hardware cuántico físico:** `[NO_CONFIRMADO: backend_hardware_fisico]`.

## Criterio de Evidencia y Rigor Científico

Todo el contenido técnico, ecuaciones y parámetros de este repositorio se clasifica estrictamente en cuatro niveles:

* **`[HECHO]`**: principios físicos, matemáticos o resultados teóricos establecidos.
* **`[MODELO]`**: formulación matemática, simulación o arquitectura propuesta pendiente de validación experimental integrada.
* **`[HIPÓTESIS]`**: acoplamiento o desempeño esperado sujeto a verificación empírica.
* **`[NO_CONFIRMADO: <variable>]`**: parámetro físico, biológico o de hardware cuántico sin medición verificada asignada todavía.

## Arquitectura de Agentes y Bots

* **`ORQ-01`** (`SUB-ORQ-PLAN`, `SUB-ORQ-AUDIT`): coordinación, control de unidades SI y trazabilidad de evidencias.
* **`QMETA-02`** (`SUB-Q-CIRC`, `SUB-META-WAVE`): Hamiltonianos parametrizados $\hat{H}(\boldsymbol{\theta})$ y respuesta electromagnética compleja $\varepsilon(\omega), \mu(\omega)$.
* **`CHEMBIO-03`** (`SUB-CHEM-KIN`, `SUB-BIO-SENS`): reacción-difusión, catálisis y transducción logarítmica en biosensores.
* **`ALGMATH-04`** (`SUB-ALG-OPT`, `SUB-MATH-ANAL`): optimización híbrida cuántico-clásico, regularización logarítmica y estabilidad espectral.
* **`BOT-GITHUB-05`** (`SUB-BOT-REPO`, `SUB-BOT-DOC`): higiene de archivos, ausencia de duplicados y validación pre-commit.

## Estructura del Repositorio

* `docs/`: memoria técnica exportable a PDF, arquitectura del enjambre y registro de auditoría.
* `src/`: módulos de núcleo cuántico, modelos acoplados, algoritmos híbridos y bots de auditoría/ingesta abierta.
* `data/`: tabla canónica de variables simbólicas, unidades SI y fuentes abiertas verificadas.
* `tests/`: verificación automatizada de estructura, etiquetas de evidencia, coherencia dimensional e integración.

## Validación Rápida Pre-Commit

```bash
python -m src.bots.repo_auditor
python -m unittest discover -s tests -p "test_*.py"
```

## Publicación Directa en GitHub

```bash
git init -b main
git add .
git commit -m "feat: Q-MATRIX v4 con parametros SI, arXiv y auditoria PASS"
git remote add origin https://github.com/<tu-usuario>/<tu-repositorio>.git
git push -u origin main
```

## Autoría

Lázaro López Paz, El Prat de Llobregat, Barcelona, España, con asistencia de IA (ORCID: [0000-0001-8601-1963](https://orcid.org/0000-0001-8601-1963)).
