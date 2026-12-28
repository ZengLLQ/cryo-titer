# CryoTiter

[![CI](https://github.com/ZengLLQ/cryo-titer/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/cryo-titer/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Domain](https://img.shields.io/badge/domain-Biologics%20Manufacturing%20%26%20PLC%20Digital%20Twin-purple.svg)](#system-architecture)

**Continuous biologics perfusion, multi-column chromatography, sterile lyophilization, IEC 61131-3 PLC safety verification, and GMP cold-chain traceability simulator.**

---

## Executive Overview

Modern monoclonal antibody (mAb) manufacturing is transitioning from disconnected batch silos to integrated continuous bioprocessing trains where upstream perfusion cell culture, multi-column capture chromatography, viral clearance, high-concentration ultrafiltration/diafiltration (UF/DF), and sterile freeze-drying (lyophilization) operate under real-time Process Analytical Technology (PAT), model-based supervisory control, deterministic PLC safety interlocks, and cryptographic GMP quality records.

**CryoTiter** models the complete end-to-end physical, control-theoretic, spectroscopic, and regulatory stack in one cohesive computational package:

1. **Upstream Continuous ATF Perfusion Bioreactor (`perfusion.py`)**: Stiff BDF integration of viable/dead CHO biomass, dual-substrate Monod-inhibition metabolism, dissolved oxygen $k_L a$ control, hollow-fiber Darcy cake fouling and transmembrane pressure (TMP), and nucleotide-sugar-coupled Fc N-linked glycosylation (`G0F`, `G1F`, `G2F`, `Man5`).
2. **Continuous 3-Column Periodic Counter-Current (PCC) Chromatography PDE (`chromatography.py`)**: 1D finite-volume Transport-Dispersive Model (TDM) with Koren TVD flux-limited advection, central axial dispersion, and Strang-split conservative implicit Linear Driving Force (LDF) kinetics supporting both **Competitive Multi-Component Langmuir** (Protein-A capture) and **Steric Mass Action (SMA)** (ion-exchange polishing) isotherms with rotating 3-column valve switching.
3. **Viral Nanofiltration & 3-Stage UF/DF Skid (`filtration.py`)**: Coupled Hermia pore-blocking + cake-filtration parvovirus nanofilter (tracking LRV and pressure-pause penalties) feeding a Leveque-Sherwood concentration-polarization UF1/DF/UF2 skid with virial + Donnan electrostatic osmotic pressure and shear-induced HMW aggregation.
4. **Sterile Moving-Boundary Stefan Lyophilization (`lyophilization.py`)**: Coupled primary sublimation and secondary bound-water desorption across center and radiation-heated edge vials, modeling gas-conduction $K_v(P_c)$, Knudsen/viscous cake resistance $R_p(L_{\text{dry}})$, Murphy-Koop ice vapor pressure, Gordon-Taylor $T_g'(w)$ depression, and Mach-1 sonic choked-flow condenser duct limits.
5. **IEC 61131-3 Structured Text & Ladder Logic Compiler, Formal Safety Prover & OB1 Runtime (`plc_compiler.py`, `plc_runtime.py`)**: Full recursive-descent ST tokenizer/parser (`IF/ELSIF`, `CASE`, `FOR`, `WHILE`, `TON/TOF/TP`, `CTU/CTD`, `R_TRIG/F_TRIG`, anti-windup `PID_FB`), Ladder Logic (`XIC`, `XIO`, `OTE`, `OTL`, `OTU`) compiler, exhaustive $2^K$ state-space safety-interlock model checker with counterexample witnesses, and deterministic scan-cycle fault-injection harness.
6. **Receding-Horizon Nonlinear MPC & ANSI/ISA-88.01 PackML (`control_isa88.py`)**: SLSQP receding-horizon lyophilization controller cutting primary drying duration by ~25% while strictly preserving edge-vial collapse margin and sub-sonic vapor flow, paired with a validated 17-state ISA-88 PackML state machine and thermal SIP lethality ($F_0 \ge 15\text{ min}$) verifier.
7. **Inline PAT Raman Spectroscopy & NIPALS PCA/PLS MSPC (`pat_analytics.py`)**: Synthetic Raman band forward model, Savitzky-Golay 1st-derivative internal-standard preprocessing, from-scratch NIPALS PCA/PLS2 soft sensors, Hotelling's $T^2$ ($F$-distribution limit), Jackson-Mudholkar $Q$-residual (SPE) fault isolation, and EWMA drift monitoring.
8. **FDA 21 CFR Part 11 Merkle EBR, Lot Genealogy, GS1 DSCSA & Haynes MKT (`gmp_compliance.py`)**: Append-only SHA-256 hash-chained & binary Merkle-tree Electronic Batch Record with inclusion proofs and 3-role separation-of-duties HMAC signatures, DAG mass-balance reconciliation, GS1 GTIN-14/GS1-128/SGTIN-96 4-tier packaging serialization, and Haynes Mean Kinetic Temperature + Monte Carlo Arrhenius cold-chain disposition.
9. **Parameter Identification, Sobol Global Sensitivity & Monte Carlo UQ (`calibration.py`)**: Nonlinear least-squares recovery of $K_v(P_c)$, $R_p(L_{\text{dry}})$, and Langmuir $(q_{\max}, K_{\text{eq}})$ with Jacobian standard errors, Jansen/Saltelli Sobol indices $(S_i, S_{Ti})$, and vial-batch collapse-probability UQ.
10. **Strict 7-Bit ASCII Terminal Visualizer & 8-Command CLI (`ascii_viz.py`, `cli.py`)**: Portable console telemetry dashboards, chromatograms, thermal profiles, live Ladder Logic contact diagrams, PAT control charts, Sobol bars, and DSCSA trees guaranteed to stay strictly within ASCII 0-127.

---

## System Architecture

### Coupled Continuous Manufacturing & Supervision Pipeline

```mermaid
flowchart LR
    subgraph Control["Supervisory Control & Formal Safety"]
        PLC["IEC 61131-3 ST + Ladder Compiler<br/>2^10 Formal Safety Prover"]
        ISA["ISA-88 PackML Controller<br/>CIP Conductivity & SIP F0 >= 15 min"]
        NMPC["Receding-Horizon SLSQP NMPC<br/>Edge Collapse & Mach-1 Guards"]
    end

    subgraph Plant["Coupled Bioprocess Physical Digital Twin"]
        PERF["ATF Perfusion Bioreactor<br/>CHO ODEs, TMP Fouling, Fc Glycoforms"]
        PCC["3-Column PCC Chromatography<br/>FV-TVD TDM PDE + Langmuir/SMA"]
        FILT["Viral Nanofilter & UF1/DF/UF2<br/>Hermia + Virial/Donnan Osmotic"]
        LYO["Sterile Lyophilizer Skid<br/>Stefan Moving Boundary + Desorption"]
    end

    subgraph Quality["PAT Analytics & Regulated GMP Release"]
        PAT["Inline Raman Spectroscopy<br/>NIPALS PCA/PLS, T2 & Q-Residual"]
        EBR["21 CFR Part 11 Merkle EBR<br/>Hash Chain + 3-Role HMAC Signatures"]
        GEN["Lot Genealogy DAG & GS1 DSCSA<br/>Mass Closure & SGTIN-96 Tree"]
        MKT["Haynes MKT & Arrhenius UQ<br/>QP Lot Disposition"]
    end

    PLC --> ISA
    ISA --> PERF
    PERF -->|"Clarified Harvest (mAb, HCP, HMW)"| PCC
    PCC -->|"Elution Pool"| FILT
    FILT -->|"110 g/L Formulated DS"| LYO
    NMPC <-->|"Shelf T, Chamber Pc"| LYO
    PLC <-->|"OB1 100 ms Safety Scans"| LYO

    PERF --> PAT
    LYO --> PAT
    PAT --> EBR
    PERF --> GEN
    PCC --> GEN
    FILT --> GEN
    LYO --> GEN
    GEN --> EBR
    LYO --> MKT
    EBR --> MKT
```

### Module Dependency Map

```mermaid
flowchart TD
    CLI["cli.py (8 Subcommands)"] --> CAMP["campaign.py"]
    CLI --> VIZ["ascii_viz.py"]
    CLI --> CAL["calibration.py"]
    CAMP --> PERF["perfusion.py"]
    CAMP --> CHROM["chromatography.py"]
    CAMP --> FILT["filtration.py"]
    CAMP --> LYO["lyophilization.py"]
    CAMP --> CTRL["control_isa88.py"]
    CAMP --> PLCR["plc_runtime.py"]
    CAMP --> PAT["pat_analytics.py"]
    CAMP --> GMP["gmp_compliance.py"]
    CTRL --> LYO
    PLCR --> PLCC["plc_compiler.py"]
    CAL --> LYO
    PERF --> MOD["models.py"]
    CHROM --> MOD
    FILT --> MOD
    LYO --> MOD
    PLCC --> MOD
    PAT --> MOD
    GMP --> MOD
```

### ANSI/ISA-88.01 PackML Procedural State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> STARTING: PLC Formal Proof PASS
    STARTING --> EXECUTE: CIP/SIP Permissives OK
    EXECUTE --> COMPLETING: SIP F0 >= 15 min & Train Done
    COMPLETING --> COMPLETE
    COMPLETE --> RESETTING
    RESETTING --> IDLE
    EXECUTE --> HOLDING: SIP F0 Low / PAT Alarm
    HOLDING --> HELD
    HELD --> UNHOLDING: QA Clearance
    UNHOLDING --> EXECUTE
    IDLE --> ABORTING: PLC Proof FAIL / E-Stop
    EXECUTE --> ABORTING: Hardware E-Stop
    ABORTING --> ABORTED
    ABORTED --> CLEARING
    CLEARING --> STOPPED
    STOPPED --> RESETTING
```

---

## Mathematical Formulations & Constitutive Laws

### 1. Continuous ATF Perfusion Bioreactor & Fc N-Glycosylation

Viable biomass $X_v$, dead biomass $X_d$, glucose $S$, glutamine $Q$, lactate $L$, ammonia $A$, vessel mAb titer $P$, dissolved oxygen $\text{DO}$, and ATF cake resistance $R_c$ evolve as a coupled stiff ODE system solved by backward differentiation formulas (BDF):

$$\frac{dX_v}{dt} = \left(\mu - k_d - D_b - 0.002\,D_h\right) X_v, \qquad \frac{dX_d}{dt} = k_d X_v - \left(k_{\text{lys}} + D_b\right) X_d$$

$$\mu = \mu_{\max}\frac{S}{K_{s,S}+S}\frac{Q}{K_{s,Q}+Q}\frac{K_{i,L}}{K_{i,L}+L}\frac{K_{i,A}}{K_{i,A}+A}\frac{\text{DO}}{4.5+\text{DO}}$$

Secreted mAb balance with cake-dependent hollow-fiber sieving coefficient $\sigma_P(R_c) = 0.985\exp(-0.085\,R_c/R_m)$ and Darcy transmembrane pressure $\text{TMP} = \mu_b J (R_m + R_c)$:

$$\frac{dP}{dt} = q_P(S,Q,A,\text{DO})\,X_v - D_h\,\sigma_P(R_c)\,P - D_b\,P$$

Simultaneous integration of cumulative synthesized, harvested, and bled antibody masses $(m_{\text{syn}}, m_{\text{hrv}}, m_{\text{bld}})$ verifies exact differential mass closure:

$$V P(T) + m_{\text{hrv}}(T) + m_{\text{bld}}(T) = V P(0) + m_{\text{syn}}(T)$$

Fc N-linked glycoform vector $\mathbf{g} = [g_{\text{G0F}}, g_{\text{G1F}}, g_{\text{G2F}}, g_{\text{Man5}}]^T$ relaxes toward nucleotide-sugar targets $\mathbf{g}^*(S,A,\text{DO})$ while strictly conserving the probability simplex $\sum_k g_k(t) \equiv 1$:

$$\frac{d\mathbf{g}}{dt} = \frac{\mathbf{g}^*(S,A,\text{DO}) - \mathbf{g}}{\tau_g}, \qquad \text{GI} = \frac{0.5\,g_{\text{G1F}} + g_{\text{G2F}}}{g_{\text{G0F}} + g_{\text{G1F}} + g_{\text{G2F}}}$$

### 2. Multi-Column PCC Chromatography Transport-Dispersive PDE

For species $i \in \{\text{mAb}, \text{HCP}, \text{HMW}\}$ and ionic modifier $I_{\text{salt}}(z,t)$ along packed column coordinate $z \in [0, L]$:

$$\frac{\partial c_i}{\partial t} + \frac{1-\varepsilon_t}{\varepsilon_t}\frac{\partial q_i}{\partial t} + v\frac{\partial c_i}{\partial z} = D_{\text{ax}}\frac{\partial^2 c_i}{\partial z^2}, \qquad \frac{\partial q_i}{\partial t} = k_{m,i}\left(q_i^*(c, I_{\text{salt}}) - q_i\right)$$

- **Competitive Langmuir Isotherm** (Protein-A affinity with low-pH affinity drop factor $\alpha_{\text{elute}}$):
  $$q_i^*(c, I_{\text{salt}}) = \frac{q_{\max,i}\,K_{\text{eq},i}^{\text{eff}}(I_{\text{salt}})\,c_i}{1 + \sum_{j=1}^{3} K_{\text{eq},j}^{\text{eff}}(I_{\text{salt}})\,c_j}$$

- **Steric Mass Action (SMA) Isotherm** (ion-exchange with ligand capacity $\Lambda$, characteristic charge $\nu_i$, and steric shielding $\sigma_i$):
  $$\bar{\Lambda} = \max\!\left(1, \Lambda - \sum_{j=1}^{3}(\nu_j + \sigma_j)\tilde{q}_j\right), \qquad q_{i,\text{raw}}^* = K_i\,c_i\left(\frac{\bar{\Lambda}}{I_{\text{salt}}}\right)^{\nu_i}$$

Advection uses a finite-volume **Koren third-order TVD flux limiter** $\phi(r) = \max(0, \min(2r, (1+2r)/3, 2))$ with Danckwerts boundary conditions and **Strang-split conservative implicit LDF relaxation** keeping cell mass invariant:

$$\varepsilon_t c_i^{n+1} + (1-\varepsilon_t) q_i^{n+1} \equiv \varepsilon_t c_i^n + (1-\varepsilon_t) q_i^n$$

This eliminates non-conservative positivity clamping under steep Protein-A isotherms and achieves exact machine-precision solute mass conservation ($< 10^{-6}\%$).

### 3. Viral Nanofiltration & Virial-Donnan UF/DF Concentration Polarization

Parvovirus nanofilter flux follows coupled Hermia intermediate pore-blocking ($k_b$) and cake-buildup ($k_c$) decay. Downstream UF1/DF/UF2 solves the nonlinear boundary-layer film-theory and Darcy-osmotic fixed point at every volume increment:

$$J = k_f \ln\!\left(\frac{C_w}{C_b}\right) = \frac{\text{TMP} - \Pi(C_w, I_{\text{salt}})}{\mu(C_w)\,R_m}$$

$$\Pi(C, I_{\text{salt}}) = R T \left(\frac{C}{M_w} + B_2 C^2 + B_3 C^3\right) + 2 R T I_{\text{salt}}\left(\sqrt{1 + \left(\frac{z_{\text{eff}} C}{2 M_w I_{\text{salt}}}\right)^2} - 1\right)$$

During constant-volume diafiltration across $N_D$ diavolumes, buffer salt decays exponentially:

$$I_{\text{salt}}(N_D) = I_{\text{target}} + \left(I_0 - I_{\text{target}}\right)e^{-N_D}$$

### 4. Moving-Boundary Stefan Lyophilization & Receding-Horizon NMPC

Shelf-to-vial heat transfer $K_v(P_c)$, dried-cake resistance $R_p(L_{\text{dry}})$, and Murphy-Koop equilibrium ice vapor pressure $P_i(T_i)$ couple at the moving sublimation interface $z = L_{\text{dry}}(t)$:

$$K_v(P_c) = K_{c0} + \frac{K_p P_c}{1 + K_d P_c}, \qquad R_p(L_{\text{dry}}) = R_{p0} + \frac{A_1 L_{\text{dry}}}{1 + A_2 L_{\text{dry}}}$$

$$\dot{m}_{\text{sub}} = \frac{A_p\left(P_i(T_i) - P_c\right)}{R_p(L_{\text{dry}})}, \qquad \frac{T_{\text{shelf}} - T_i}{\frac{1}{A_v \eta_{\text{rad}} K_v(P_c)} + \frac{L_0 - L_{\text{dry}}}{A_p k_{\text{ice}}}} = \dot{m}_{\text{sub}}\,\Delta H_s, \qquad \frac{dL_{\text{dry}}}{dt} = \frac{\dot{m}_{\text{sub}}}{\rho_{\text{ice}}\varepsilon_c A_p}$$

where $\eta_{\text{rad}} = 1.0$ for center vials and $\eta_{\text{rad}} = 1.24$ for wall-radiation-heated edge vials. Total batch vapor mass flow $\dot{M}_{\text{tot}} = N_c \dot{m}_c + N_e \dot{m}_e$ is checked against the sonic choked-flow (Mach = 1) duct ceiling:

$$\dot{M}_{\text{choked}} = C_d A_{\text{duct}} P_c \sqrt{\frac{\gamma M_w}{R T_v}}\left(\frac{2}{\gamma+1}\right)^{\frac{\gamma+1}{2(\gamma-1)}}$$

At each control step, `LyoNMPC` solves the finite-horizon constrained nonlinear optimal control problem via SLSQP plus a deterministic edge-vial safety projection:

$$\min_{\{T_{\text{shelf},k}, P_{c,k}\}_{k=0}^{H-1}} \sum_{k=0}^{H-1} \left[-\dot{m}_{c,k} + w_c \max\!\left(0, T_{i,\text{edge},k} - (T_c - \Delta T_m)\right)^2 + w_m \max\!\left(0, \frac{\dot{M}_k}{\dot{M}_{\text{choked},k}} - 0.85\right)^2 + w_s \|\Delta u_k\|^2\right]$$

Secondary drying integrates Arrhenius bound-water desorption $\frac{dw}{dt} = -k_{d0}\exp\!\left(-\frac{E_d}{R T_p}\right)(w - w_{\text{eq}}(T_p, P_c))$ down to residual moisture $< 0.9\%\text{ w/w}$.

### 5. SIP Sterilization Lethality, PAT MSPC & Haynes Mean Kinetic Temperature

- **Steam-in-Place Thermal Lethality ($F_0$)**:
  $$F_0 = \int_{T(t)\ge 100\,^\circ\text{C}} 10^{\frac{T(t) - 121.1}{z}}\,dt \ge 15.0\text{ min} \qquad (z = 10.0\,^\circ\text{C})$$

- **PAT Multivariate SPC Limits** (Hotelling's $T^2$ and Jackson-Mudholkar $Q$-residual):
  $$T^2_{\text{UCL},\alpha} = \frac{k(n-1)(n+1)}{n(n-k)} F_{1-\alpha}(k, n-k), \qquad Q_{\text{UCL},\alpha} = \theta_1\left[\frac{c_\alpha\sqrt{2\theta_2 h_0^2}}{\theta_1} + 1 + \frac{\theta_2 h_0(h_0-1)}{\theta_1^2}\right]^{1/h_0}$$

- **USP \<1079\> Haynes Mean Kinetic Temperature (MKT)**:
  $$T_K = \frac{\Delta H / R}{-\ln\!\left(\sum_i w_i \exp\!\left(-\frac{\Delta H}{R T_i}\right)\right)}$$

---

## Subsystem Breakdown

| Module | Key Classes & Functions | Responsibilities & Verified Invariants |
| :--- | :--- | :--- |
| `models.py` | `PerfusionConfig`, `ChromatographyConfig`, `FiltrationConfig`, `LyophilizationConfig`, `MPCConfig`, `ColdChainProfile`, `CampaignConfig` | Explicit SI/bioprocess units, domain exceptions (`SafetyInterlockError`, `MassBalanceError`, `AuditTamperError`, `PLCCompileError`). |
| `perfusion.py` | `run_perfusion_bioreactor`, `compute_glycoform_targets`, `compute_tmp_bar`, `compute_sieving_coefficient` | Stiff BDF CHO perfusion ODEs, bleed homeostasis, ATF Darcy cake fouling, Fc glycoform simplex ($\sum g_k = 1$), exact differential mAb mass balance. |
| `chromatography.py` | `run_pcc_chromatography`, `simulate_single_column_breakthrough`, `evaluate_isotherm_equilibrium`, `compute_cfl_timestep` | 3-column PCC finite-volume Koren-TVD + Strang-split conservative implicit LDF solver; Competitive Langmuir & SMA isotherms; exact discrete mass closure. |
| `filtration.py` | `run_filtration_skid`, `simulate_viral_nanofiltration`, `solve_uf_flux_and_wall_conc`, `compute_osmotic_pressure_bar` | Hermia viral nanofiltration LRV, 3-stage UF1/DF/UF2 concentration polarization, virial + Donnan osmotic pressure, exponential salt clearance. |
| `lyophilization.py` | `run_lyophilization`, `solve_sublimation_state`, `choked_vapor_flow_kg_s`, `gordon_taylor_tg_prime_c` | Center & radiation-heated edge-vial Stefan moving-boundary sublimation, safeguarded Brent $T_i$ solver, Mach-1 choked-flow audit, Arrhenius desorption, exact $\text{H}_2\text{O}$ closure. |
| `plc_compiler.py` | `tokenize_st`, `compile_plc_program`, `parse_ladder_program`, `verify_safety_interlocks` | Full IEC 61131-3 ST & Ladder Logic AST compiler + exhaustive $2^{10}$ (1,024-state) safety-interlock prover with dead-rung & counterexample detection. |
| `plc_runtime.py` | `VirtualPLCRuntime`, `TONBlock`, `TOFBlock`, `TPBlock`, `CTUBlock`, `CTDBlock`, `EdgeTrigBlock`, `PIDBlock`, `FaultSpec` | Deterministic `OB1` scan-cycle runtime, anti-windup bumpless PID, timers/counters/triggers, programmable fault injection (`stuck_at`, `linear_drift`, `bias_offset`). |
| `control_isa88.py` | `LyoNMPC`, `run_lyo_with_nmpc`, `PackMLStateMachine`, `ISA88BatchController`, `integrate_sip_lethality_f0` | Receding-horizon SLSQP NMPC with deterministic edge-vial safety projection + 17-state ISA-88 PackML state machine and CIP/SIP $F_0$ gating. |
| `pat_analytics.py` | `generate_raman_spectra`, `preprocess_spectra_snv_savgol`, `NIPALSPCAModel`, `NIPALSPLSModel`, `compute_ewma_monitor` | Inline Raman forward model, Savitzky-Golay excipient-referenced normalization, NIPALS PCA/PLS2 soft sensors, Hotelling $T^2$ & Jackson-Mudholkar $Q$ alarms. |
| `gmp_compliance.py` | `ElectronicBatchRecord`, `LotGenealogyTracker`, `build_dscsa_serialization_tree`, `compute_haynes_mkt_c`, `evaluate_cold_chain_stability` | 21 CFR Part 11 SHA-256 hash chain + Merkle tree + inclusion proofs + 3-role HMAC SoD, DAG mass reconciliation, GS1 GTIN-14/SGTIN-96, Haynes MKT Monte Carlo disposition. |
| `calibration.py` | `calibrate_lyo_heat_and_mass_transfer`, `calibrate_langmuir_isotherm`, `run_sobol_lyo_sensitivity`, `run_monte_carlo_vial_uq` | Nonlinear least-squares parameter estimation with Jacobian SEs, Jansen/Saltelli Sobol $(S_i, S_{Ti})$, and Monte Carlo vial-batch collapse-risk UQ. |
| `campaign.py` | `run_biologics_campaign`, `export_campaign_json`, `run_numerical_benchmarks` | End-to-end coupled continuous campaign orchestrator, JSON telemetry export, and convergence/conservation benchmarks. |
| `ascii_viz.py` | `render_perfusion_dashboard`, `render_chromatogram_ascii`, `render_lyo_trajectory_ascii`, `render_ladder_diagram_ascii`, `render_pat_spc_ascii`, `render_dscsa_tree_ascii` | Pure 7-bit ASCII (codes 0-127) terminal plotting and live contact/coil Ladder Logic visualizer. |
| `cli.py` | `build_parser`, `main` | Installable `cryo-titer` CLI exposing 8 operational subcommands. |

---

## Installation & Quickstart

```bash
git clone https://github.com/ZengLLQ/cryo-titer.git
cd cryo-titer
pip install -e ".[dev]"
```

Core runtime dependencies are strictly **`numpy` and `scipy`** (no proprietary PLC toolkits, binary extensions, or external solvers required).

### CLI Reference (8 Operational Subcommands)

```bash
# 1. Complete coupled perfusion -> PCC -> viral/UFDF -> NMPC lyo -> GMP release campaign
cryo-titer campaign --batch-id CT-MAB-2026-001 --days 10 --n-vials 2000 --export-json out/campaign.json

# 2. Continuous ATF perfusion bioreactor & Fc N-glycosylation
cryo-titer perfusion --days 12 --vvd 1.5 --target-vcd 45.0

# 3. 3-column PCC chromatography PDE (Competitive Langmuir or Steric Mass Action)
cryo-titer chromatography --cycles 2 --n-cells 36 --isotherm langmuir
cryo-titer chromatography --cycles 2 --n-cells 32 --isotherm sma

# 4. Sterile lyophilization: classical fixed recipe vs receding-horizon NMPC
cryo-titer lyo --n-vials 2000 --shelf-c -12.0 --pressure-pa 12.0 --compare-mpc

# 5. IEC 61131-3 ST + Ladder compilation, 1,024-state formal proof & fault injection
cryo-titer plc --inject-fault estop
cryo-titer plc --inject-fault dp_loss

# 6. Nonlinear least-squares calibration, Sobol global sensitivity & Monte Carlo UQ
cryo-titer calibrate --sobol-samples 24 --mc-samples 80

# 7. PAT Raman SPC, 21 CFR Part 11 Merkle tamper test, DSCSA & cold-chain MKT disposition
cryo-titer audit --lot-id CT-MAB-2026-001 --excursion-temp-c 25.0 --excursion-hours 18.0

# 8. Numerical spatial/temporal convergence, conservation-law & timing benchmarks
cryo-titer benchmark
```

### Python SDK Walkthrough

```python
from cryo_titer import CampaignConfig, LyophilizationConfig, PerfusionConfig, run_biologics_campaign

cfg = CampaignConfig(
    batch_id="CT-SDK-2026-001",
    perfusion=PerfusionConfig(duration_days=10.0, perfusion_rate_vvd=1.5),
    lyophilization=LyophilizationConfig(n_vials=2000, collapse_temp_c=-24.5),
    use_nmpc=True,
)
result = run_biologics_campaign(cfg)

print(f"Overall mAb Yield   : {result.overall_yield_pct:.2f}%")
print(f"NMPC Primary Saving : {result.cycle_time_saved_pct:.1f}%")
print(f"PLC Formal Proof    : {result.plc_verification['passed']} ({result.plc_verification['states_checked']} states)")
print(f"21 CFR Part 11 Root : {result.gmp_audit['merkle_root']}")
print(f"QP Disposition      : {result.disposition.value}")
```

### Standalone Runnable Examples

```bash
python examples/01_continuous_perfusion_and_pcc.py
python examples/02_lyophilization_nmpc_design_space.py
python examples/03_plc_interlock_verification_and_faults.py
python examples/04_pat_spc_ebr_and_coldchain_release.py
```

---

## Verified Benchmarks & Conservation Audits

All quantitative results below were measured directly via `python -m cryo_titer.cli benchmark` and the standalone example scripts.

### 1. Chromatography PDE Spatial Convergence & Solute Mass Conservation

| Spatial Cells ($N$) | Dynamic Binding Capacity $DBC_{10\%}$ (g/L) | $L_2$ Error vs $N=64$ | Solute Mass Balance Error (%) | Runtime (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 22.567 | 0.12573 | `0.000000` | 237.0 |
| 32 | 22.994 | 0.03851 | `0.000000` | 477.2 |
| 64 | 23.145 | 0.00000 | `0.000000` | 1239.8 |

Doubling spatial resolution from $N=16 \to 32$ reduces frontal breakthrough $L_2$ error by **$3.26\times$** (empirical order $p \approx 1.71$ across a steep nonlinear Langmuir shock front) while preserving solute mass identically to machine precision.

### 2. Lyophilization Time-Step Convergence & NMPC Cycle-Time Acceleration

| Time Step $\Delta t$ (min) | Classical Primary Drying (h) | $|\Delta t - \Delta t_{2\text{m}}|$ (h) | Water Mass Error (%) | Runtime (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 15.0 | 29.204 | 0.124 | `0.000000` | 5.2 |
| 5.0 | 29.299 | 0.029 | `0.000000` | 16.1 |
| 2.0 | 29.328 | 0.000 | `0.000000` | 39.2 |

| Control Strategy (1,800 Vials) | Primary Drying (h) | Total Cycle (h) | Min Edge Collapse Margin ($^\circ\text{C}$) | Max Duct Mach Ratio | Residual Moisture (%) | Water Error (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical Fixed Shelf ($-12\,^\circ\text{C}$) | 29.30 | 35.00 | +3.72 | 0.159 | 0.89 | `0.00000` |
| **Receding-Horizon SLSQP NMPC** | **21.99** (**-25.0%**) | **27.42** | **+1.95** ($\ge 1.80$ spec) | **0.240** ($< 0.85$) | **0.89** | **`0.00000`** |

### 3. Unit-Operation Conservation & Formal Safety Verification Summary

| Subsystem / Verification Target | Invariant / Metric | Measured Result |
| :--- | :--- | :--- |
| ATF Perfusion Bioreactor | Differential mAb mass closure & glycoform simplex | `0.0000%` error; simplex err $< 10^{-8}$ |
| 3-Column PCC Capture PDE | Global 3-column mobile + solid solute closure | `0.00000%` error; HCP LRV `3.41` |
| Viral Nanofilter & UF/DF | Viral LRV & UF1/DF/UF2 protein closure | LRV `5.25`; mass err `0.00000%`; `110.0 g/L` |
| IEC 61131-3 Formal Prover | $2^{10} = 1,024$ safety states $\times$ 5 invariants | **PASS** in `49.8 ms` (catches `960` violations on unsafe ladder) |
| ISA-88 PackML SIP Sterilization | Thermal lethality $F_0 \ge 15.0\text{ min}$ | `30.04 min` (**PASS**) |
| 21 CFR Part 11 Merkle EBR | Hash chain, Merkle inclusion proof, 3-role HMAC SoD | Tamper / self-approval raises `AuditTamperError` |

---

## Sample 7-Bit ASCII Terminal Output

```text
=== IEC 61131-3 LADDER LOGIC RUNG DIAGRAM ===
Legend: -[X]- closed/true  -[ ]- open/false  -[/X]- NC closed  -(*)- ON  -( )- OFF
  R1_CIP_VALVE    |-[X](ESTOP_OK)--[ ](CIP_PERMISSIVE)--[/X](SIP_CMD)----( ) OTE:CIP_VALVE_OUT [OFF]|
  R2_SIP_STEAM    |-[X](ESTOP_OK)--[ ](SIP_PERMISSIVE)--[/X](CIP_VALVE_OUT)----( ) OTE:SIP_STEAM_OUT [OFF]|
  R3_VAC_PUMP     |-[X](ESTOP_OK)--[X](DOOR_CLOSED)--[X](CONDENSER_READY)--[X](VAC_CMD)----(*) OTE:VACUUM_PUMP_OUT [ON ]|
  R4_SHELF_HEAT   |-[X](ESTOP_OK)--[X](DOOR_CLOSED)--[X](TEMP_SAFE)--[X](CONDENSER_READY)--[X](HEATER_CMD)----(*) OTE:SHELF_HEATER_OUT [ON ]|
  R5_VIAL_XFER    |-[X](ESTOP_OK)--[X](GRADE_A_DP_OK)--[ ](TRANSFER_CMD)--[/](VACUUM_PUMP_OUT)----( ) OTE:VIAL_TRANSFER_OUT [OFF]|

=== SOBOL TOTAL-EFFECT SENSITIVITY (PRIMARY DRYING) ===
  shelf_temp_c         |##################################| 0.8037
  chamber_pressure_pa  |##############....................| 0.3295
  vial_kv_factor       |############......................| 0.2811
  cake_rp_factor       |###########.......................| 0.2646
  fill_volume_ml       |#######...........................| 0.1763

=== GS1 DSCSA SERIALIZATION & AGGREGATION HIERARCHY ===
  [PALLET] SSCC-18: 003123450664596684 (Lot: CT-EX04-2026-001)
   +-- [CASES]   x 10
        +-- [CARTONS] x 100
             +-- [VIALS]   x 1000 (GTIN-14: 00312345678906)
  Sample GS1-128 : (01)00312345678906(21)SN00000001(17)281228(10)CT-EX04-2026-001
  Sample SGTIN-96: urn:epc:id:sgtin:0312345.067890.00000001
```

---

## Architectural Trade-Offs, Assumptions & Known Limitations

- **Pseudo-Steady 1D Sublimation Front**: `lyophilization.py` solves a pseudo-steady heat/mass balance across two representative vial classes (center vs wall-radiation edge vials) rather than a full 3D radiative view-factor FEM across every individual vial position on a shelf.
- **Transport-Dispersive vs General Rate Model (GRM)**: `chromatography.py` lumps intraparticle pore diffusion into a linear-driving-force coefficient $k_{m,i}$ rather than solving a 2D radial bead diffusion PDE inside every resin particle, prioritizing fast multi-cycle PCC switching with exact cell mass conservation.
- **Exhaustive Discrete PLC Model Checking**: `verify_safety_interlocks` enumerates all $2^K$ discrete boolean safety states (1,024 states for $K=10$ safety inputs in ~50 ms); programs with $> 16$ independent boolean safety inputs would require BDD/SMT symbolic compression instead of explicit enumeration.
- **Synthetic Raman Basis**: Inline Raman PAT calibration uses synthetic Lorentzian/Gaussian vibrational bands with excipient internal-standard normalization rather than empirical spectrometer calibration files.
- **Regulatory Scope Disclaimer**: CryoTiter is a scientific simulation, digital-twin, and control-verification engineering suite for computational research and design-space exploration. It is **not** a GAMP 5 validated electronic batch record system, certified safety-instrumented PLC (IEC 61508 / SIL), or legally binding FDA 21 CFR Part 11 / DSCSA production compliance platform.

---

## Verification & Quality Gates

```bash
python -m compileall -q src tests examples
flake8 --max-line-length=105 src tests examples
mypy src
pytest -v
```

Continuous integration runs automatically across **6 matrix environments** (`ubuntu-latest`, `macos-latest`, `windows-latest` $\times$ Python `3.11`, `3.12`), executing bytecode compilation, `flake8`, `mypy`, all 51 pytest tests, all 8 CLI subcommands, and all 4 standalone examples.
