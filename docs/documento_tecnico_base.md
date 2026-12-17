# Memoria Técnica Base: Q-MATRIX Multiescala

## 1. Marco y Alcance
- `[HECHO]` La plataforma base integra cuatro materiales 2D: `h-BN` (aislante ~6 eV y anfitrión de $V_B^-$), `WS2` (acoplamiento espín-órbita y *valleytronics*), `MoS2` (modulación piezoeléctrica) y grafeno defectuoso (calibración de espín).
- `[HIPÓTESIS]` El bucle cerrado `GNN` + `Active Learning` + `RL` sintoniza *strain*, posición y pulsos CPMG para habilitar cinco aplicaciones: *Quantum Defect Foundry*, sensores `BNCT++`, metamateriales `HPhP`, *valleytronics* en `WS2` y *reservoir computing*.

## 2. Ecuaciones Fundamentales y Variables SI

### 2.1 Hamiltoniano de Espín-1 ($V_B^-$ en `h-BN`) `[MODELO]`
$$\hat{H} = 2\pi \left[ D\left(\hat{S}_z^2 - \frac{2}{3}\hat{I}\right) + E\left(\hat{S}_x^2 - \hat{S}_y^2\right) + \gamma_e \mathbf{B}\cdot\mathbf{S} + \sum_{k=1}^{N_n}\mathbf{A}_k\cdot\mathbf{S} \right]$$

- $\hat{H}$ ($\text{rad}\cdot\text{s}^{-1}$): Hamiltoniano efectivo en unidades $\hbar=1$.
- $D \approx 3.47 \times 10^9\text{ Hz}$: desdoblamiento axial de campo cero (`[HECHO]`).
- $E \in [0, 200] \times 10^6\text{ Hz}$: desdoblamiento transversal por *strain*/campo eléctrico (`[HECHO]`).
- $\gamma_e \approx 28 \times 10^9\text{ Hz}\cdot\text{T}^{-1}$: razón giromagnética electrónica (`[HECHO]`).
- $\mathbf{B}$ ($\text{T}$): campo magnético aplicado; $\hat{S}_{x,y,z}, \hat{I}$ (adim.): operadores de espín-1.
- $\mathbf{A}_k$ ($\text{Hz}$): tensor hiperfino del baño nuclear ($^{11}\text{B}, ^{14}\text{N}$) `[NO_CONFIRMADO: A_k]`.

### 2.2 Frecuencias ODMR y Dispersión Hiperbólica (`HPhP`) `[MODELO]`
$$f_{\pm} = D \pm \sqrt{E^2 + (\gamma_e B \cos\theta)^2}, \qquad q_{\text{HPhP}} = \frac{i}{d}\sqrt{\frac{\epsilon_{zz}}{\epsilon_{xx}}}\left[2\arctan\left(\frac{i}{\epsilon_{\text{eff}}}\right) + \pi L\right]$$

- $f_\pm$ ($\text{Hz}$): frecuencias de resonancia ODMR ($m_s=0\leftrightarrow\pm 1$); $\theta$ ($\text{rad}$): ángulo respecto al eje del defecto.
- $q_{\text{HPhP}} \in \mathbb{C}$ ($\text{m}^{-1}$): vector de onda complejo de polaritones hiperbólicos.
- $d$ ($\text{m}$): espesor de `h-BN` `[NO_CONFIRMADO: d]`; $L \in \mathbb{Z}_{\ge 0}$ (adim.): orden del modo.
- $\epsilon_{zz}, \epsilon_{xx}, \epsilon_{\text{eff}} \in \mathbb{C}$ (adim.): permitividades dieléctricas relativas `[NO_CONFIRMADO: eps_zz, eps_xx, eps_eff]`.

### 2.3 Escala Logarítmica, Coherencia y Recompensa RL `[MODELO]`
$$G_{\text{coh}} = \log_{10}\left(\frac{T_2^{\text{CPMG}}}{T_2^*}\right), \qquad R = w_1 C_{\text{ODMR}} + w_2 T_2 + w_3\,\text{valley\_coherencia} - \lambda\,\text{costo}$$

- $T_2^* \in [1, 10] \times 10^{-6}\text{ s}$ (`[HECHO]`): decoherencia libre.
- $T_2 \in [20, 200] \times 10^{-6}\text{ s}$ (`[HECHO]`): coherencia eco/CPMG ($>200\;\mu\text{s}$ con $n=32$ pulsos `[MODELO]`).
- $G_{\text{coh}}$ (décadas adim.): ganancia logarítmica de coherencia.
- $C_{\text{ODMR}}, \text{valley\_coherencia}, \text{costo}$ (adim.): contraste ODMR, coherencia de valle en `WS2` y coste de sintonización `[NO_CONFIRMADO: C_ODMR, valley_coherencia, costo]`.
- $w_1, w_3, \lambda$ (adim.), $w_2$ ($\text{s}^{-1}$): pesos RL `[NO_CONFIRMADO: w1, w2, w3, lambda]`.

## 3. Extensión con Fuentes Abiertas Verificadas (`arXiv`)
- **Decoherencia de $V_B^-$ e ingeniería isotópica (`arXiv:2505.03292`, `[MODELO]`):** El estudio numérico-analítico cubre $B \in [0, 3]\text{ T}$, identifica cinco regímenes de interacción con el baño nuclear y propone operar en $B_{\text{opt}} \in [0.18, 0.35]\text{ T}$ sobre $h^{11}\text{B}^{15}\text{N}$ isotópicamente puro para extender la coherencia frente al límite a bajo campo.
- **Desacoplamiento dinámico (`arXiv:2212.12826`, `[HECHO]` / `[MODELO]`):** La aplicación de secuencias de desacoplamiento dinámico suprime ruido magnético y extiende el tiempo de coherencia en casi dos órdenes de magnitud hacia el límite $T_1$, habilitando detección de señales en el rango $\text{MHz}$ con resolución sub-$\text{Hz}$.
- **Magnetometría sin alineación (`arXiv:2509.00734`, `[HECHO]`):** Demostración experimental de ODMR a temperatura ambiente con vacantes $V_B^-$ en `h-BN` policristalino prensado en caliente, aprovechando granos aleatorios para evitar alineación cristalina estricta.
- **Acoplamiento fuerte en nanocavidades hiperbólicas (`arXiv:2611.06240`, `[MODELO]`):** Simulaciones electromagnéticas completas y cuantización de pocos modos predicen resonancias en el infrarrojo medio con $Q \approx 600$ y $|V_{\text{eff}}| \sim 10^{-7}\lambda^3$, suficientes para acoplamiento vibracional fuerte de una sola molécula ($\mu_{\text{vib}} \sim 1\text{ D} \approx 3.33564 \times 10^{-30}\text{ C}\cdot\text{m}$).
