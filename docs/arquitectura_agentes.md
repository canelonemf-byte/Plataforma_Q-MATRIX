# Arquitectura de Agentes del Consorcio (Q-MATRIX)

| Agente | Subagentes | Responsabilidad Técnica | Etiqueta de Salida |
| :--- | :--- | :--- | :--- |
| `ORQ-01` | `SUB-ORQ-PLAN`, `SUB-ORQ-AUDIT` | Descomposición multiescala y auditoría de trazabilidad/unidades | `[HECHO]` / `[NO_CONFIRMADO]` |
| `QMETA-02` | `SUB-Q-CIRC`, `SUB-META-WAVE` | Hamiltoniano $V_B^-$, secuencias CPMG y dispersión compleja `HPhP` | `[MODELO]` |
| `CHEMBIO-03` | `SUB-CHEM-KIN`, `SUB-BIO-SENS` | Isotopía ($^{10}\text{B}, ^{15}\text{N}$) y acoplamiento químico `BNCT++` | `[HIPÓTESIS]` / `[NO_CONFIRMADO]` |
| `ALGMATH-04` | `SUB-ALG-OPT`, `SUB-MATH-ANAL` | Escalas logarítmicas, funcional $J(\theta)$ y convergencia RL | `[MODELO]` |
| `BOT-GITHUB-05` | `SUB-BOT-REPO`, `SUB-BOT-DOC` | Integridad estructural, pruebas unitarias y cero duplicados | `[MODELO]` |

## Protocolo de Auditoría Continua
1. Verificar que todo parámetro sin respaldo experimental en fuentes porte `[NO_CONFIRMADO: <var>]`.
2. Comprobar homogeneidad dimensional en SI antes de cada *commit*.
3. Validar que la recompensa normalizada de `ALGMATH-04` supere `0.95` en simulación sin hardware físico (`[MODELO]`).
