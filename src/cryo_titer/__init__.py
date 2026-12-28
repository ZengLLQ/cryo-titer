"""CryoTiter: Continuous Biologics Manufacturing, PLC Control & GMP Release Simulator.

Integrates coupled upstream/downstream unit operations (ATF hollow-fiber perfusion
bioreactor with N-glycosylation kinetics, multi-column periodic counter-current
chromatography PDE solver, viral nanofiltration & Donnan-osmotic UF/DF skids,
moving-boundary Stefan lyophilization with receding-horizon NMPC), an IEC 61131-3
Structured Text + Ladder Logic compiler with formal static safety-interlock
verification and deterministic OB1 scan-cycle runtime, ANSI/ISA-88.01 PackML
procedural control, PAT Raman/UV NIPALS-PLS multivariate SPC, and FDA 21 CFR
Part 11 Merkle electronic batch records with GS1 DSCSA serialization and Haynes
Mean Kinetic Temperature cold-chain stability release.
"""

from cryo_titer.models import (
    AuditTamperError,
    CampaignConfig,
    CampaignResult,
    ChromatographyConfig,
    ChromatographyResult,
    ColdChainProfile,
    CryoTiterError,
    FiltrationConfig,
    FiltrationResult,
    LyophilizationConfig,
    LyophilizationResult,
    MassBalanceError,
    MPCConfig,
    PerfusionConfig,
    PerfusionResult,
    PLCCompileError,
    SafetyInterlockError,
)
from cryo_titer.campaign import run_biologics_campaign

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CryoTiterError",
    "SafetyInterlockError",
    "MassBalanceError",
    "AuditTamperError",
    "PLCCompileError",
    "PerfusionConfig",
    "PerfusionResult",
    "ChromatographyConfig",
    "ChromatographyResult",
    "FiltrationConfig",
    "FiltrationResult",
    "LyophilizationConfig",
    "LyophilizationResult",
    "MPCConfig",
    "ColdChainProfile",
    "CampaignConfig",
    "CampaignResult",
    "run_biologics_campaign",
]
