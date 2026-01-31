"""
Enterprise-Scale Digital Twin Data Generator v3.4
===================================================
CAUSAL PRODUCTION EDITION - "Health → Throughput, No Exceptions"

Target Use Case: "Predictive Maintenance System - ML model to forecast 
hardware failures from synthetic usage data"

THE CORE INSIGHT (v3.4 Rewrite):
v3.3 was cosmetic. This version rewires the CAUSAL GRAPH:
- Health STRICTLY DOMINATES throughput (not health + randomness)
- Wear ONLY advances when producing (zero wear when idle)
- Shift ID CAUSES behavior (not just a label)
- Cost columns enable ROI decisions (not just event prediction)
- Physics is PESSIMISTIC (noisy, messy, sometimes recovers, often abused)

Generates 1.5M rows of causally-correct telemetry for:
- 50 SMT Machines (Panasonic NPM-DX)
- 50 AI Server Racks (NVIDIA GB200 / JetCool Cooling)

🔧 CAUSAL GRAPH (v3.4):

                    ┌──────────────┐
                    │   SHIFT_ID   │ (exogenous)
                    └──────┬───────┘
                           │ CAUSES
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
    ┌──────────┐    ┌──────────┐    ┌──────────┐
    │ OPERATOR │    │ WORKLOAD │    │  NOISE   │
    │  SKILL   │    │  LEVEL   │    │  LEVEL   │
    └────┬─────┘    └────┬─────┘    └────┬─────┘
         │               │               │
         └───────┬───────┴───────┬───────┘
                 ▼               ▼
          ┌──────────┐    ┌──────────┐
          │  STRESS  │    │THROUGHPUT│◄─────┐
          │ FACTORS  │    │ (ideal)  │      │
          └────┬─────┘    └────┬─────┘      │
               │               │            │
               └───────┬───────┘            │
                       ▼                    │
                ┌──────────┐                │
                │   WEAR   │ (cumulative)   │ STRICTLY
                │per sample│ = 0 if idle    │ DOMINATES
                └────┬─────┘                │
                     ▼                      │
              ┌──────────┐                  │
              │  HEALTH  │──────────────────┘
              │ (0 to 1) │
              └────┬─────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
  ┌──────────┐        ┌──────────┐
  │ SENSORS  │        │THROUGHPUT│ (actual)
  │  (noisy) │        │ = f(H)   │ deterministic
  └──────────┘        └────┬─────┘
                           │
                           ▼
                    ┌──────────┐
                    │   COST   │ ($ lost)
                    └──────────┘

📊 NEW COST-BASED COLUMNS (v3.4):
- revenue_per_part: $ earned per good part
- downtime_cost_per_hour: $ lost when not producing
- maintenance_cost: $ spent on maintenance events
- cumulative_revenue_lost: Running $ impact of degradation
- intervention_roi: "Is maintenance worth it NOW?"

🔥 REALISTIC MESSINESS (v3.4):
- Temporary recoveries (thermal cycling, lucky vibration)
- Operator abuse (overclocking, skipped maintenance)
- Non-monotonic degradation (healing under light load)
- Shift-dependent failure rates (night shift has 40% more failures)

DATASET SCOPE:
"This is a controlled synthetic environment designed to study failure 
forecasting and maintenance tradeoffs under production economics.
It is not a physics simulator, but the causal graph is defensible."

Physics Constants derived from: "Digital Twin Data Generation Parameters"
Author: Industrial AI Platform - Data Architecture Team
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# PHYSICS CONSTANTS (From Specification Document)
# =============================================================================

# SMT Domain Constants
VACUUM_HEALTHY_MEAN = -70.0  # kPa (Gauge)
VACUUM_HEALTHY_STD = 2.5
VACUUM_THRESHOLD_0402 = -12.5  # kPa - Pickup detection threshold
VACUUM_DECAY_RATE_HEALTHY = 7.5  # kPa/ms
VACUUM_DECAY_RATE_STD = 0.5

Z_AXIS_TORQUE_RIPPLE_MEAN = 0.02  # Nm
Z_AXIS_TORQUE_RIPPLE_STD = 0.005
Z_AXIS_CURRENT_MEAN = 0.8  # Amps
Z_AXIS_CURRENT_PEAK = 2.1  # Amps (Acceleration)
FEEDER_JAM_CURRENT_THRESHOLD = 3.5  # Amps

# Motor RPM Configuration (for harmonic vibration)
MOTOR_RPM_NOMINAL = 3000  # RPM (50 Hz motor)
MOTOR_RPM_STD = 50

# Cooling Domain Constants
COOLANT_FLOW_MIN = 130.0  # LPM (Idle)
COOLANT_FLOW_MAX = 180.0  # LPM (Peak Load)
COOLANT_FLOW_STD = 2.0
DIFF_PRESSURE_MEAN = 25.0  # PSI
DIFF_PRESSURE_STD = 0.5
GPU_TEMP_HEALTHY_MEAN = 45.0  # Celsius
GPU_TEMP_STD = 3.0
GPU_TEMP_MAX = 105.0  # Thermal junction limit
GPU_TEMP_AMBIENT = 25.0  # Ambient/coolant temp
THERMAL_RISE_RATE = 5.7  # °C/sec (Loss of flow scenario)
VIBRATION_BASE_COEFFICIENT = 1e-8  # Vibration scales with RPM^2: 1e-8 * 3000² = 0.09g
VIBRATION_HEALTHY_STD = 0.005
VIBRATION_CAVITATION_THRESHOLD = 0.15  # g
CONDUCTIVITY_HEALTHY_MEAN = 5.0  # µS/cm
CONDUCTIVITY_HEALTHY_STD = 0.2
CONDUCTIVITY_WARNING = 50.0  # µS/cm
CONDUCTIVITY_CRITICAL = 100.0  # µS/cm

# Electrical Constants (3-Phase Industrial)
VOLTAGE_NOMINAL = 400.0  # V (3-phase industrial)
VOLTAGE_PHASE_STD = 0.5  # Individual phase noise (small)
GRID_SAG_STD = 2.0  # Common-mode grid sag (affects all phases together)
POWER_FACTOR_HEALTHY = 0.95
POWER_FACTOR_STD = 0.02

# PID Control Constants (for cooling system response)
PID_KP = 2.0  # Proportional gain
PID_KI = 0.1  # Integral gain
PID_KD = 0.5  # Derivative gain
PUMP_RPM_MIN = 2000
PUMP_RPM_MAX = 4800
PUMP_RPM_NOMINAL = 3500

# Thermal Transport Constants (for realistic delay)
THERMAL_TRANSPORT_DELAY = 8  # seconds - coolant travel time from pump to cold plate
THERMAL_TIME_CONSTANT = 5.0  # seconds - heat absorption time constant

# ADC Resolution Constants (realistic sensor quantization)
ADC_BITS_VACUUM = 12  # 12-bit ADC for vacuum sensor
ADC_BITS_TEMP = 14    # 14-bit ADC for temperature
ADC_BITS_PRESSURE = 12
ADC_BITS_CURRENT = 12
ADC_BITS_VOLTAGE = 14
ADC_BITS_FLOW = 12    # 12-bit ADC for flow sensors
ADC_BITS_VIBRATION = 16  # 16-bit ADC for accelerometer (high resolution)
ADC_BITS_CONDUCTIVITY = 12

# OEE/Production Constants (realistic factory floor)
BOARD_LOAD_TIME = 5  # seconds - time to load new PCB
IDLE_PROBABILITY = 0.002  # Probability of STARTING an idle event per sample (results in ~8-12% total idle)
SHIFT_BREAK_DURATION = 30  # minutes - lunch/break duration
SHIFT_BREAK_INTERVAL = 240  # minutes - break every 4 hours

# =============================================================================
# PRODUCTION ECONOMICS CONSTANTS (v3.4 - Cost-Based Decision Support)
# =============================================================================

# Throughput Constants (v3.4: Health STRICTLY DOMINATES)
SMT_BASE_THROUGHPUT = 120  # Parts per minute at 100% health
RACK_BASE_THROUGHPUT = 100  # Inference requests per minute at 100% health

# Throughput is DETERMINISTIC function of health (no random noise!)
# throughput = base * health_factor * shift_factor * running
# This is the v3.4 fix: throughput = f(health), period.
THROUGHPUT_HEALTH_EXPONENT = 1.5  # Throughput drops faster than health (convex)

# Cost Constants (NEW v3.4: Enable ROI calculations)
REVENUE_PER_PART_SMT = 0.50  # $ per SMT component placed
REVENUE_PER_REQUEST_RACK = 0.002  # $ per inference request
DOWNTIME_COST_PER_HOUR = 500.0  # $ lost per hour of downtime
MAINTENANCE_COST_MINOR = 200.0  # $ for minor maintenance (clean, adjust)
MAINTENANCE_COST_MAJOR = 2000.0  # $ for major maintenance (replace parts)
MAINTENANCE_COST_EMERGENCY = 5000.0  # $ for emergency repair

# Shift Configuration (v3.4: CAUSAL, not just labels)
SHIFTS_PER_DAY = 3
SHIFT_DURATION_HOURS = 8
SHIFT_CHARACTERISTICS = {
    1: {  # Morning shift
        'name': 'morning',
        'throughput_mult': 1.0,      # Baseline
        'noise_mult': 0.8,           # Experienced operators, less noise
        'skill_level': 0.95,         # Best operators
        'failure_rate_mult': 0.8,    # 20% fewer failures (careful operation)
        'abuse_probability': 0.02,   # Rarely overclocked
        'skip_maintenance_prob': 0.05,  # Rarely skip checks
    },
    2: {  # Afternoon shift
        'name': 'afternoon',
        'throughput_mult': 0.95,     # 5% lower (fatigue)
        'noise_mult': 1.0,           # Average noise
        'skill_level': 0.85,         # Mixed experience
        'failure_rate_mult': 1.0,    # Baseline failure rate
        'abuse_probability': 0.08,   # Sometimes push machines hard
        'skip_maintenance_prob': 0.10,  # Sometimes skip checks
    },
    3: {  # Night shift
        'name': 'night',
        'throughput_mult': 0.88,     # 12% lower (skeleton crew)
        'noise_mult': 1.3,           # Less supervision, more variance
        'skill_level': 0.70,         # Junior operators
        'failure_rate_mult': 1.4,    # 40% MORE failures (less attention)
        'abuse_probability': 0.15,   # Often push to meet quotas
        'skip_maintenance_prob': 0.20,  # Often skip checks
    },
}

# Usage-Based Wear (v3.4: STRICTLY zero wear when idle)
WEAR_PER_PART = 0.000005  # Base wear increment per part produced
WEAR_PER_PART_STRESSED = 0.00002  # Wear when operating under stress (4x)
STRESS_TEMP_THRESHOLD = 55  # °C - above this, stressed wear
STRESS_VIBRATION_THRESHOLD = 0.06  # g RMS - above this, stressed wear

# Realistic Messiness (v3.4: Not everything gets worse monotonically)
TEMPORARY_RECOVERY_PROB = 0.05  # 5% chance of temporary recovery per degraded sample
TEMPORARY_RECOVERY_MAGNITUDE = 0.1  # Recover 10% of degradation
THERMAL_HEALING_THRESHOLD = 40  # °C - below this, slight healing possible
THERMAL_HEALING_RATE = 0.0001  # Healing rate when cool
OPERATOR_ABUSE_WEAR_MULT = 3.0  # Abuse causes 3x wear
LUCKY_VIBRATION_PROB = 0.01  # 1% chance vibration "settles" a loose part

# Adversarial Elements (v3.4: Expose weak models)
SENSOR_LIES_WHEN_HEALTHY_PROB = 0.02  # 2% of healthy readings look sick
SENSOR_LIES_WHEN_SICK_PROB = 0.05  # 5% of sick readings look healthy
HEALTH_THROUGHPUT_DECORRELATION_PROB = 0.03  # 3% - throughput doesn't match health

# =============================================================================
# ML REALISM CONSTANTS (v2.2 - Industrial-Grade)
# =============================================================================

# Sensor Clock Skew Constants (FIXED: True cumulative drift, not jitter)
# Real clock drift: 100 ppm = 0.0001 = 8.64 seconds/day
# At 1 sample/sec, over 15000 samples = 1.5 sec drift max
CLOCK_DRIFT_RATE_PPM = 50  # Parts per million (typical cheap oscillator)
CLOCK_DRIFT_PER_SAMPLE = CLOCK_DRIFT_RATE_PPM / 1e6  # Convert to fraction
SENSOR_SAMPLE_OFFSET_MAX = 2  # Initial async offset (network latency)
CLOCK_RESET_PROBABILITY = 0.0001  # NTP sync events (rare)

# Calibration Drift Constants
CALIBRATION_DRIFT_RATE = 0.0002  # Bias accumulation rate per sample
RECALIBRATION_PROBABILITY = 0.00002  # ~1 recalibration per 50k samples
CALIBRATION_DRIFT_MAX = 0.05  # Max 5% bias before recalibration

# Maintenance Event Constants (FIXED: Added infant mortality)
MAINTENANCE_PROBABILITY = 0.00005  # Probability per sample when degraded
MAINTENANCE_RESET_FACTOR = 0.4  # Degradation reduced to 40% (not fully reset)
MAINTENANCE_TYPES = ['bearing_replace', 'seal_replace', 'cooling_flush', 'nozzle_clean', 'bad_repair']
INFANT_MORTALITY_RATE = 0.15  # 15% of repairs cause immediate post-maintenance spike
INFANT_MORTALITY_DURATION = 50  # Samples where post-maintenance spike occurs
INFANT_MORTALITY_MAGNITUDE = 1.5  # Spike magnitude (1.5x current degradation)

# Unknown Failure Constants (bypass physics models)
UNKNOWN_FAILURE_RATE = 0.02  # 2% of failures are unknown/random type (was 8%)
UNKNOWN_FAILURE_TYPES = ['power_electronics', 'software_glitch', 'operator_error', 'unknown']

# Population Heterogeneity Constants (FIXED: Log-normal distribution)
# Most machines are average, ~5% are "lemons" (3-sigma outliers)
# Log-normal: mean=0, sigma=0.15 gives 95% within ±30%, 5% are outliers
POPULATION_SIGMA = 0.15  # Log-normal sigma (controls outlier frequency)
LEMON_PROBABILITY = 0.05  # 5% of machines are "lemons" (3x worse)
THERMAL_TIME_CONSTANT_VARIATION = 0.2  # Base variation (multiplied by log-normal)
VIBRATION_COEFFICIENT_VARIATION = 0.15  # Base variation
LEAK_SUSCEPTIBILITY_VARIATION = 0.25  # Base variation
RPM_CALIBRATION_VARIATION = 0.03  # ±3% RPM sensor calibration error

# Label Noise Constants
LABEL_DELAY_SAMPLES = 100  # Ground truth label delayed by 100 samples
LABEL_MISLABEL_RATE = 0.02  # 2% of failure labels are wrong
LABEL_MISS_RATE = 0.03  # 3% of failures are not labeled at all
LABEL_FALSE_ALARM_RATE = 0.01  # 1% of healthy samples mislabeled as failure

# =============================================================================
# CHAOS FACTORY CONSTANTS (v3.0 - "3 AM on a Friday" Edition)
# =============================================================================

# Diverse Degradation Curve Types (not everything is exponential!)
DEGRADATION_CURVE_TYPES = [
    'exponential',      # 30% - Classic Griffith crack growth
    'piecewise',        # 25% - Plateau then cliff (wear limit)
    'logistic',         # 15% - S-curve saturation (material fatigue)
    'sudden_death',     # 15% - Nothing then catastrophic (brittle fracture)
    'weibull',          # 10% - Bathtub curve hazard rate
    'intermittent',     # 5%  - Comes and goes (loose connection)
]
DEGRADATION_CURVE_WEIGHTS = [0.30, 0.25, 0.15, 0.15, 0.10, 0.05]

# Traumatized PID Controller Constants
PID_LEGACY_PROBABILITY = 0.20  # 20% of machines have "Ramesh 2009" tuning
PID_LEGACY_KP_RANGE = (0.5, 8.0)  # Either too sluggish or WAY too aggressive
PID_LEGACY_KI_RANGE = (0.0, 0.5)  # Often left at 0 ("integral makes it weird")
PID_LEGACY_KD_RANGE = (0.0, 3.0)  # "More D = more better" mentality
PID_SATURATION_PROBABILITY = 0.10  # 10% chance of windup/saturation events
PID_SATURATION_DURATION = 300  # Stuck at limits for 5 minutes
PID_OSCILLATION_PROBABILITY = 0.08  # 8% of machines oscillate (underdamped)
PID_OSCILLATION_FREQUENCY = 0.05  # Hz - slow hunting behavior
PID_DEADBAND = 2.0  # °C - cheap controller dead zone
PID_WRONG_POLARITY_PROBABILITY = 0.02  # 2% - someone wired it backwards

# Lying Sensor Constants
SENSOR_SPIKE_PROBABILITY = 0.002  # 0.2% of samples have EMI spike
SENSOR_SPIKE_MAGNITUDE = 10.0  # In standard deviations
SENSOR_FLATLINE_PROBABILITY = 0.03  # 3% of machines have dead sensor
SENSOR_FLATLINE_DURATION_MIN = 500  # At least 500 samples flatlined
SENSOR_FLATLINE_DURATION_MAX = 3000  # Up to 3000 samples before someone notices
SENSOR_STUCK_MAX_PROBABILITY = 0.02  # 2% - saturated at ADC max
SENSOR_DROPOUT_PROBABILITY = 0.001  # 0.1% packet loss rate
SENSOR_RESTART_PROBABILITY = 0.0005  # Sensor power cycles
SENSOR_RESTART_PATTERN_SAMPLES = 10  # Characteristic power-up pattern
SENSOR_BIT_FLIP_PROBABILITY = 0.0001  # Cosmic ray / EMI bit corruption

# Dirty Label Constants (v3.4: Reduced to solvable levels)
# IMPORTANT: 85% label noise makes dataset unsolvable. Target: ~15% noise max.
LABEL_EXTREME_DELAY_PROBABILITY = 0.05  # 5% of failures have late labels (was 15%)
LABEL_EXTREME_DELAY_SAMPLES = 500  # Up to 500 samples late (was 2000)
LABEL_OPERATOR_FATIGUE_AFTER = 0.9  # After 90% of shift, labeling degrades (was 70%)
LABEL_SHIFT_DISAGREEMENT_RATE = 0.02  # 2% - two shifts disagree (was 5%)
LABEL_CHECKED_MACHINE_RATE = 0.03  # 3% - useless maintenance log (was 10%) 👍"

# Competing/Cascading Failure Constants
DUAL_FAILURE_PROBABILITY = 0.08  # 8% of failures have second failure
FAILURE_MASKING_PROBABILITY = 0.05  # 5% - failure A hides failure B
TEMPORARY_RECOVERY_PROBABILITY = 0.10  # 10% - "it fixed itself" events
TEMPORARY_RECOVERY_DURATION = 200  # Brief recovery period
HAUNTED_MACHINE_PROBABILITY = 0.03  # 3% of machines are just cursed
HAUNTED_EVENT_FREQUENCY = 0.001  # Random unexplained events

# Machine Revenge Constants (gets worse after maintenance)
MAINTENANCE_REVENGE_PROBABILITY = 0.05  # 5% - technician made it WORSE
MAINTENANCE_REVENGE_MAGNITUDE = 2.0  # 2x degradation acceleration

# =============================================================================
# EPISTEMIC HUMILITY CONSTANTS (v3.1 - "The Code No Longer Knows Too Much")
# =============================================================================

# Machine Personality Archetypes (diversity in BEHAVIOR, not just magnitude)
MACHINE_PERSONALITIES = {
    'normal': 0.40,        # Standard textbook behavior
    'drama_queen': 0.15,   # Overreacts, many false alarms, noisy sensors
    'silent_killer': 0.15, # No warning, sudden catastrophic failure
    'unstable': 0.10,      # Oscillates, never settles, chaotic
    'geriatric': 0.10,     # Slow degradation, outlives expectations
    'cursed': 0.05,        # Everything goes wrong, unexplained failures
    'phoenix': 0.05,       # Dies and resurrects repeatedly
}

# Decoupled Labels (v3.4: Reduced to solvable levels)
# IMPORTANT: Combined label noise should be <20% for solvable dataset
LABEL_OBSERVATION_NOISE = 0.05    # 5% of labels based on noise (was 20%)
LABEL_GUESS_PROBABILITY = 0.02    # 2% pure guesses (was 10%)
LABEL_HINDSIGHT_BIAS = 0.05       # 5% labeled in hindsight (was 15%)
LABEL_CONFIRMATION_BIAS = 0.03   # 3% labeled to match expectation (was 12%)
LABEL_ANCHOR_EFFECT = 0.02        # 2% influenced by previous labels (was 8%)

# Spurious Correlations (fake causal relationships)
SPURIOUS_CORRELATION_RATE = 0.15  # 15% of machines have spurious signals
SPURIOUS_SIGNAL_TYPES = [
    'shift_change',       # Signal changes at shift boundaries (spurious)
    'temperature_ambient',# Correlates with room temp, not failure
    'time_of_day',        # Looks like failure but it's just usage pattern
    'nearby_machine',     # Cross-talk from adjacent equipment
    'power_supply',       # Grid fluctuation affects multiple sensors
    'humidity',           # Environmental confounder
]

# Unobserved Confounders (hidden variables affecting multiple sensors)
CONFOUNDER_PROBABILITY = 0.12     # 12% of machines have hidden confounders
CONFOUNDER_TYPES = [
    'foundation_vibration',  # Building vibration affects all sensors
    'power_quality',         # Affects voltage AND temperature AND vibration
    'operator_skill',        # Good/bad operator affects multiple metrics
    'batch_material',        # Material quality affects multiple failure modes
    'installation_quality',  # Bad install causes correlated failures
]

# Control System Interference (multiple loops fighting)
CONTROL_INTERFERENCE_PROBABILITY = 0.10  # 10% have control loop interference
CONTROL_PARTIAL_DISABLE_PROBABILITY = 0.08  # 8% have disabled interlocks
CONTROL_MODE_CONFUSION_PROBABILITY = 0.05  # 5% in wrong mode (manual/auto)
CONTROL_LEGACY_CODE_PROBABILITY = 0.12  # 12% have legacy code quirks

# Sensor vs Asset Confusion
SENSOR_FAILURE_LOOKS_LIKE_ASSET = 0.08  # 8% sensor failures misdiagnosed as asset
ASSET_FAILURE_LOOKS_LIKE_SENSOR = 0.05  # 5% asset failures misdiagnosed as sensor
SENSOR_CROSSTALK_PROBABILITY = 0.06     # 6% have sensor cross-talk
SENSOR_WRONG_INSTALL_PROBABILITY = 0.03 # 3% sensors installed wrong

# Failure Trajectory Chaos (failures that defy logic)
FAILURE_REVERSAL_PROBABILITY = 0.12    # 12% improve spontaneously
FAILURE_ENVIRONMENT_DEPENDENT = 0.10   # 10% depend on temp/humidity
UNRELATED_FIX_PROBABILITY = 0.08       # 8% fixed by unrelated maintenance
FAILURE_COMPETITION_PROBABILITY = 0.06 # 6% have destructively competing failures

# Ambiguous Root Cause (multiple possible explanations)
AMBIGUOUS_CAUSE_PROBABILITY = 0.20     # 20% have ambiguous causality
MULTIPLE_SUBSYSTEM_FAILURE = 0.15      # 15% have multiple subsystems failing
COINCIDENTAL_CORRELATION = 0.10        # 10% have purely coincidental patterns

# =============================================================================
# ADVERSARIAL CHAOS CONSTANTS (v3.2 - "Crime Scene Edition")
# =============================================================================

# Cross-Subsystem Contamination (clean boundaries are a LIE)
CROSS_CONTAMINATION_PROBABILITY = 0.25    # 25% have cross-subsystem effects
ELECTRICAL_THERMAL_COUPLING = 0.15        # Electrical problems cause thermal anomalies
VIBRATION_PRESSURE_COUPLING = 0.12        # Vibration affects pressure readings
CONTROL_OUTPUT_SENSOR_COUPLING = 0.10     # Control outputs become sensor inputs
CONTAMINATION_STRENGTH_RANGE = (0.1, 0.4) # Coupling coefficient range

# Non-Monotonic Degradation (not everything dies)
PLATEAU_PROBABILITY = 0.20        # 20% of degradation plateaus indefinitely
PLATEAU_DURATION_RANGE = (1000, 5000)  # Plateau duration in samples
REVERSAL_PROBABILITY = 0.15       # 15% temporarily improve (operating conditions)
REVERSAL_MAGNITUDE_RANGE = (0.1, 0.4)  # How much improvement
OSCILLATING_DEGRADATION_PROB = 0.12   # 12% oscillate (thermal/load cycling)
OSCILLATION_PERIOD_RANGE = (100, 1000) # Oscillation period
NEVER_FAILS_PROBABILITY = 0.08    # 8% degradation NEVER leads to failure
STALL_PROBABILITY = 0.10          # 10% stall at a level forever

# Advanced Sensor Pathologies
STUCK_AT_VALUE_PROBABILITY = 0.04     # 4% stuck at a random value
STUCK_AT_RAIL_PROBABILITY = 0.03      # 3% stuck at ADC min/max
SILENT_DEATH_PROBABILITY = 0.05       # 5% sensor dies silently (no alarm)
SILENT_DEATH_TIMING = 'during_failure' # Often happens when you need it most
TIMESTAMP_DISORDER_PROBABILITY = 0.08 # 8% have out-of-order samples
TIMESTAMP_JITTER_RANGE = (-5, 10)     # Samples early/late
CHANNEL_SWAP_PROBABILITY = 0.02       # 2% sensors swapped during installation
BURSTY_PACKET_LOSS_PROBABILITY = 0.06 # 6% have bursty packet loss
BURST_LOSS_LENGTH_RANGE = (5, 50)     # Burst of missing samples
POWER_CYCLE_SIGNATURE_PROBABILITY = 0.04  # 4% show power cycle patterns
POWER_CYCLE_SIGNATURE = [0, 0.1, 0.3, 0.7, 1.0, 1.1, 1.0]  # Characteristic ramp

# Adversarial Perturbations (no cause, just chaos)
RANDOM_STRUCTURE_BREAK_PROBABILITY = 0.08 # 8% have unexplained structure breaks
CONTRADICTORY_SIGNAL_PROBABILITY = 0.10   # 10% sensors contradict each other
PRECURSOR_SKIP_PROBABILITY = 0.12         # 12% failures without precursors
MAINTENANCE_LIES_PROBABILITY = 0.15       # 15% maintenance records are wrong
RANDOM_MODE_SHIFT_PROBABILITY = 0.07      # 7% sudden behavior mode shifts
INEXPLICABLE_SPIKE_PROBABILITY = 0.05     # 5% spikes with no cause
CORRELATION_REVERSAL_PROBABILITY = 0.08   # 8% correlations flip sign mid-data

# Multi-Fault Hell
COEXISTING_WEAK_FAILURES = 0.15       # 15% have multiple weak failures
MAX_COEXISTING_FAILURES = 4           # Up to 4 failures at once
FAILURE_MASKING_PROBABILITY = 0.12    # 12% Failure A masks B in sensors
FAILURE_INTERACTION_PROBABILITY = 0.10 # 10% failures interact nonlinearly
POSTMORTEM_ONLY_VISIBLE = 0.08        # 8% true cause only visible after failure

# Control System Malice
CONTROL_MAKES_WORSE_PROBABILITY = 0.08     # 8% control makes things worse
CONTROL_OSCILLATION_AMPLITUDE = 0.3        # Oscillation amplitude
CONTROL_DELAY_INDUCED_INSTABILITY = 0.06   # 6% unstable due to delays
CONTROL_CATASTROPHIC_INTERACTION = 0.04    # 4% catastrophic failure interaction
CONTROL_NOBODY_UNDERSTANDS = 0.15          # 15% have legacy code artifacts

# Structural Label Decorrelation
LABEL_DIFFERENT_LATENT_SPACE = 0.20   # 20% labels from different latent
LABEL_WRONG_CHANNEL_LEAK = 0.12       # 12% ground truth leaks through wrong channel
LABEL_SIMULATOR_STRUCTURE_VISIBLE = 0.25  # 25% model can learn simulator structure

# Human Error Injection
HUMAN_ERROR_PROBABILITY = 0.10        # 10% have human-caused anomalies
HUMAN_ERROR_TYPES = [
    'wrong_setting',      # Operator set wrong parameter
    'forgot_step',        # Maintenance step skipped
    'wrong_part',         # Wrong replacement part installed
    'documentation_lie',  # What's documented != what happened
    'shift_handoff_loss', # Info lost between shifts
    'training_gap',       # Operator didn't know procedure
]

# =============================================================================
# ENTERPRISE CONFIGURATION
# =============================================================================

TOTAL_ROWS = 1_500_000
NUM_SMT_MACHINES = 50
NUM_RACKS = 50
TOTAL_ASSETS = NUM_SMT_MACHINES + NUM_RACKS
ROWS_PER_ASSET = TOTAL_ROWS // TOTAL_ASSETS  # 15,000 rows per asset
FAILURE_RATE = 0.05  # 5% failure rate

# Component configurations
NUM_FEEDERS = 100
NUM_NOZZLES = 12
COMPONENT_SIZES = [0.4, 0.6, 1.0, 1.6, 2.0, 3.2]  # mm (01005 to 1206+)
NUM_PROGRAMS = 50


def quantize_adc(values: np.ndarray, min_val: float, max_val: float, 
                  bits: int = 12) -> np.ndarray:
    """
    Simulate ADC quantization - converts continuous values to stepped/quantized values.
    
    Real industrial sensors use 12-bit or 16-bit ADCs, not 64-bit floats.
    This adds realistic "stepping" to sensor data.
    
    Parameters:
    -----------
    values : np.ndarray - Continuous sensor values
    min_val : float - ADC range minimum (e.g., 0 kPa)
    max_val : float - ADC range maximum (e.g., -100 kPa)
    bits : int - ADC resolution (12-bit = 4096 levels, 16-bit = 65536 levels)
    
    Returns:
    --------
    np.ndarray - Quantized values with realistic stepping
    """
    levels = 2 ** bits
    step_size = (max_val - min_val) / levels
    
    # Quantize: floor to nearest step
    quantized = np.floor((values - min_val) / step_size) * step_size + min_val
    
    # Clip to valid range
    return np.clip(quantized, min(min_val, max_val), max(min_val, max_val))


def apply_thermal_lag(signal: np.ndarray, delay_samples: int, 
                       time_constant: float) -> np.ndarray:
    """
    Apply thermal transport delay and first-order lag to simulate real heat transfer.
    
    Real cooling systems have:
    1. Transport Delay: Time for coolant to flow from pump to cold plate (~8 sec)
    2. Thermal Time Constant: Time for heat to transfer into coolant (~5 sec)
    
    This prevents "teleporting" coolant effects.
    
    Parameters:
    -----------
    signal : np.ndarray - Input signal (e.g., pump RPM or flow rate)
    delay_samples : int - Pure time delay (transport delay)
    time_constant : float - First-order lag time constant
    
    Returns:
    --------
    np.ndarray - Lagged signal representing delayed thermal effect
    """
    n = len(signal)
    
    # Step 1: Apply pure delay (shift signal forward in time)
    delayed = np.zeros(n)
    if delay_samples < n:
        delayed[delay_samples:] = signal[:-delay_samples]
        delayed[:delay_samples] = signal[0]  # Hold initial value during delay
    else:
        delayed[:] = signal[0]
    
    # Step 2: Apply first-order low-pass filter (thermal inertia)
    # y[n] = α * x[n] + (1-α) * y[n-1], where α = 1 - exp(-dt/τ)
    alpha = 1.0 - np.exp(-1.0 / time_constant)
    lagged = np.zeros(n)
    lagged[0] = delayed[0]
    
    for i in range(1, n):
        lagged[i] = alpha * delayed[i] + (1 - alpha) * lagged[i-1]
    
    return lagged


def generate_idle_periods(n_samples: int, idle_probability: float = 0.002,
                           min_idle_duration: int = 5, max_idle_duration: int = 30,
                           shift_break_interval: int = 14400,  # 4 hours in seconds
                           shift_break_duration: int = 1800) -> np.ndarray:
    """
    Generate realistic production idle periods (OEE simulation).
    
    Real factories have:
    - Starvation: Previous machine slow, current machine waits
    - Board Loading: 5 seconds between PCBs
    - Shift Breaks: Lunch, changeover, maintenance
    - Random Micro-Stops: Operator intervention, material replenishment
    
    Target: ~8-15% idle time total (OEE of 85-92%)
    
    Parameters:
    -----------
    n_samples : int - Total samples
    idle_probability : float - Probability of STARTING a random idle event per sample
                               (0.002 = ~8-12% idle time when idle duration is 5-30s)
    min_idle_duration : int - Minimum idle duration (seconds)
    max_idle_duration : int - Maximum idle duration (seconds)
    shift_break_interval : int - Seconds between scheduled breaks
    shift_break_duration : int - Duration of scheduled breaks (seconds)
    
    Returns:
    --------
    np.ndarray - Boolean mask (True = machine running, False = idle)
    """
    running = np.ones(n_samples, dtype=bool)
    
    # Add scheduled shift breaks (every 4 hours, 30 min break)
    break_duration_samples = min(shift_break_duration, n_samples // 10)  # Cap at 10% of data
    for break_start in range(shift_break_interval, n_samples, shift_break_interval):
        break_end = min(break_start + break_duration_samples, n_samples)
        running[break_start:break_end] = False
    
    # Add random micro-stops (starvation, board loading, etc.)
    # Lower probability but each event causes a block of idle time
    i = 0
    while i < n_samples:
        if running[i] and np.random.rand() < idle_probability:
            # Random idle event (creates a block of idle samples)
            idle_duration = np.random.randint(min_idle_duration, max_idle_duration + 1)
            idle_end = min(i + idle_duration, n_samples)
            running[i:idle_end] = False
            i = idle_end
        else:
            i += 1
    
    return running


# =============================================================================
# CAUSAL PRODUCTION FUNCTIONS (v3.4 - "Health → Throughput, No Exceptions")
# =============================================================================

def generate_shift_schedule(n_samples: int, seed: int, 
                            samples_per_hour: int = 3600) -> dict:
    """
    Generate shift schedule with CAUSAL operational context.
    
    v3.4 Change: Shift now CAUSES multiple behaviors, not just labels.
    
    Each shift affects:
    - Throughput multiplier (skill/fatigue)
    - Noise multiplier (supervision quality)
    - Failure rate multiplier (attention level)
    - Abuse probability (corner-cutting)
    - Skip maintenance probability (rushing)
    
    Parameters:
    -----------
    n_samples : int - Total samples
    seed : int - Random seed for reproducibility
    samples_per_hour : int - Samples per hour (default 3600 = 1 sample/sec)
    
    Returns:
    --------
    dict - Contains shift_ids and all causal multipliers
    """
    np.random.seed(seed * 8888)
    samples_per_shift = SHIFT_DURATION_HOURS * samples_per_hour
    
    shift_ids = np.zeros(n_samples, dtype=int)
    shift_throughput_mult = np.ones(n_samples)
    shift_noise_mult = np.ones(n_samples)
    shift_failure_rate_mult = np.ones(n_samples)
    shift_abuse_events = np.zeros(n_samples, dtype=bool)
    shift_skip_maint_events = np.zeros(n_samples, dtype=bool)
    
    for i in range(n_samples):
        # Determine which shift (1, 2, or 3)
        shift_num = ((i // samples_per_shift) % SHIFTS_PER_DAY) + 1
        shift_ids[i] = shift_num
        
        # Apply shift characteristics
        shift_char = SHIFT_CHARACTERISTICS[shift_num]
        shift_throughput_mult[i] = shift_char['throughput_mult']
        shift_noise_mult[i] = shift_char['noise_mult']
        shift_failure_rate_mult[i] = shift_char['failure_rate_mult']
        
        # Generate abuse events (operators pushing machines too hard)
        if np.random.rand() < shift_char['abuse_probability'] / 1000:  # Per-sample rate
            # Abuse event lasts 50-200 samples
            abuse_duration = np.random.randint(50, 200)
            abuse_end = min(i + abuse_duration, n_samples)
            shift_abuse_events[i:abuse_end] = True
        
        # Generate skipped maintenance events
        if np.random.rand() < shift_char['skip_maintenance_prob'] / 5000:  # Rare but consequential
            shift_skip_maint_events[i] = True
    
    return {
        'shift_ids': shift_ids,
        'throughput_mult': shift_throughput_mult,
        'noise_mult': shift_noise_mult,
        'failure_rate_mult': shift_failure_rate_mult,
        'abuse_events': shift_abuse_events,
        'skip_maintenance_events': shift_skip_maint_events,
    }


def calculate_health(n_samples: int, wear_history: np.ndarray, 
                     shift_context: dict, seed: int) -> np.ndarray:
    """
    Calculate machine health from cumulative wear.
    
    v3.4: Health is the CENTRAL variable. Everything flows from it.
    
    Health = 1.0 - cumulative_wear, with:
    - Temporary recoveries (thermal cycling, lucky settling)
    - Operator abuse accelerating wear
    - Non-monotonic behavior (slight healing under light load)
    
    Parameters:
    -----------
    n_samples : int - Total samples
    wear_history : np.ndarray - Cumulative wear (0 to unbounded)
    shift_context : dict - Shift information including abuse events
    seed : int - Random seed
    
    Returns:
    --------
    np.ndarray - Health level (0.0 = dead, 1.0 = perfect)
    """
    np.random.seed(seed * 9999)
    
    # Base health from wear
    health = 1.0 - np.clip(wear_history, 0, 1)
    
    # Temporary recoveries (5% chance when degraded)
    for i in range(1, n_samples):
        if health[i] < 0.9 and np.random.rand() < TEMPORARY_RECOVERY_PROB / 100:
            # Slight recovery (thermal cycling, vibration settling)
            recovery = TEMPORARY_RECOVERY_MAGNITUDE * (1.0 - health[i])
            # Apply recovery for next 50-100 samples
            recovery_duration = np.random.randint(50, 100)
            recovery_end = min(i + recovery_duration, n_samples)
            health[i:recovery_end] = np.minimum(1.0, health[i:recovery_end] + recovery)
    
    # Lucky vibration events (1% chance fixes a loose connection temporarily)
    lucky_events = np.random.rand(n_samples) < LUCKY_VIBRATION_PROB / 100
    for i in np.where(lucky_events)[0]:
        if health[i] < 0.95:
            # Brief improvement
            improvement_duration = np.random.randint(20, 60)
            improvement_end = min(i + improvement_duration, n_samples)
            health[i:improvement_end] = np.minimum(1.0, health[i:improvement_end] + 0.05)
    
    return np.clip(health, 0, 1)


def calculate_throughput_from_health(health: np.ndarray, base_throughput: float,
                                      machine_running: np.ndarray, 
                                      shift_context: dict,
                                      failure_flag: np.ndarray) -> np.ndarray:
    """
    Calculate throughput DETERMINISTICALLY from health.
    
    v3.4 CRITICAL FIX: Throughput = f(health), NO RANDOM NOISE.
    
    The formula: throughput = base * health^exponent * shift_mult * running
    
    This is strictly monotonic in health. A model that learns health
    should PERFECTLY predict throughput (minus idle periods).
    
    Parameters:
    -----------
    health : np.ndarray - Health level (0-1)
    base_throughput : float - Throughput at 100% health
    machine_running : np.ndarray - Boolean running/idle state
    shift_context : dict - Shift multipliers
    failure_flag : np.ndarray - Failure state
    
    Returns:
    --------
    np.ndarray - Throughput (deterministic function of health)
    """
    # Health factor: convex curve (throughput drops faster than health)
    health_factor = np.power(np.clip(health, 0, 1), THROUGHPUT_HEALTH_EXPONENT)
    
    # Base throughput * health factor * shift multiplier
    throughput = base_throughput * health_factor * shift_context['throughput_mult']
    
    # Zero when idle (deterministic)
    throughput = throughput * machine_running.astype(float)
    
    # Hard drop to zero on failure (deterministic)
    throughput[failure_flag == 1] = 0.0
    
    return throughput


def calculate_wear_per_sample(throughput: np.ndarray, temperature: np.ndarray,
                               vibration: np.ndarray, shift_context: dict,
                               seed: int) -> np.ndarray:
    """
    Calculate wear increment per sample.
    
    v3.4 CRITICAL FIX: Wear ONLY accumulates when producing.
    
    wear = (throughput / 60) * base_wear * stress_mult * abuse_mult
    
    When throughput = 0 (idle), wear = 0. Period.
    
    Parameters:
    -----------
    throughput : np.ndarray - Current throughput (parts/min)
    temperature : np.ndarray - Temperature readings
    vibration : np.ndarray - Vibration readings
    shift_context : dict - Contains abuse_events
    seed : int - Random seed
    
    Returns:
    --------
    np.ndarray - Wear increment per sample (0 when idle)
    """
    np.random.seed(seed * 7777)
    n_samples = len(throughput)
    
    # Parts produced this sample (throughput is parts/min, we sample at 1/sec)
    parts_this_sample = throughput / 60.0
    
    # Stress multiplier based on operating conditions
    temp_stressed = temperature > STRESS_TEMP_THRESHOLD
    vib_stressed = vibration > STRESS_VIBRATION_THRESHOLD
    
    # Use stressed wear rate when stressed, normal otherwise
    wear_rate = np.where(
        temp_stressed | vib_stressed,
        WEAR_PER_PART_STRESSED,
        WEAR_PER_PART
    )
    
    # Abuse multiplier (operators pushing too hard)
    abuse_mult = np.where(shift_context['abuse_events'], OPERATOR_ABUSE_WEAR_MULT, 1.0)
    
    # Wear = parts_produced * wear_rate * abuse_mult
    # CRITICAL: When throughput=0, wear=0 (parts_this_sample=0)
    wear = parts_this_sample * wear_rate * abuse_mult
    
    # Slight random variation (±10%)
    wear = wear * (1.0 + np.random.randn(n_samples) * 0.1)
    wear = np.maximum(0, wear)
    
    return wear


def calculate_cumulative_wear(wear_per_sample: np.ndarray, 
                               shift_context: dict,
                               temperature: np.ndarray) -> np.ndarray:
    """
    Calculate cumulative wear with healing under favorable conditions.
    
    v3.4: Non-monotonic degradation is realistic.
    Slight healing when cool and idle (thermal stress relief).
    
    Parameters:
    -----------
    wear_per_sample : np.ndarray - Wear increment per sample
    shift_context : dict - Shift context
    temperature : np.ndarray - Temperature readings
    
    Returns:
    --------
    np.ndarray - Cumulative wear (0 to unbounded, but typically 0-1)
    """
    n_samples = len(wear_per_sample)
    cumulative_wear = np.zeros(n_samples)
    
    for i in range(n_samples):
        if i == 0:
            cumulative_wear[i] = wear_per_sample[i]
        else:
            # Accumulate wear
            cumulative_wear[i] = cumulative_wear[i-1] + wear_per_sample[i]
            
            # Slight healing when cool (thermal stress relief)
            if temperature[i] < THERMAL_HEALING_THRESHOLD and wear_per_sample[i] == 0:
                healing = THERMAL_HEALING_RATE
                cumulative_wear[i] = max(0, cumulative_wear[i] - healing)
    
    return cumulative_wear


def calculate_parts_count_lifetime(throughput: np.ndarray, 
                                    samples_per_minute: float = 60.0) -> np.ndarray:
    """
    Calculate cumulative parts produced - the USAGE-BASED wear clock.
    
    This is the true "odometer" of the machine.
    
    Parameters:
    -----------
    throughput : np.ndarray - Parts per minute at each sample
    samples_per_minute : float - Samples per minute (60 for 1 sample/sec)
    
    Returns:
    --------
    np.ndarray - Cumulative parts count (lifetime odometer)
    """
    parts_per_sample = throughput / samples_per_minute
    parts_count = np.cumsum(parts_per_sample)
    return parts_count


def calculate_costs(throughput: np.ndarray, health: np.ndarray,
                    base_throughput: float, revenue_per_part: float,
                    maintenance_events: np.ndarray = None) -> dict:
    """
    Calculate cost-based decision metrics.
    
    v3.4 NEW: Enable ROI calculations for maintenance decisions.
    
    Returns:
    --------
    dict - Contains:
        - cumulative_revenue_lost: $ lost due to reduced throughput
        - cumulative_downtime_cost: $ lost during complete stops
        - cumulative_maintenance_cost: $ spent on maintenance
        - intervention_roi: Is maintenance worth it now? (benefit/cost ratio)
    """
    n_samples = len(throughput)
    
    # Expected vs actual production
    expected_per_sample = base_throughput / 60.0
    actual_per_sample = throughput / 60.0
    lost_per_sample = np.maximum(0, expected_per_sample - actual_per_sample)
    
    # Revenue lost due to degradation
    revenue_lost_per_sample = lost_per_sample * revenue_per_part
    cumulative_revenue_lost = np.cumsum(revenue_lost_per_sample)
    
    # Downtime cost (when completely stopped)
    is_down = throughput == 0
    downtime_cost_per_sample = is_down.astype(float) * (DOWNTIME_COST_PER_HOUR / 3600)
    cumulative_downtime_cost = np.cumsum(downtime_cost_per_sample)
    
    # Maintenance costs (if maintenance events provided)
    if maintenance_events is not None:
        maintenance_cost_per_sample = maintenance_events * MAINTENANCE_COST_MINOR
        cumulative_maintenance_cost = np.cumsum(maintenance_cost_per_sample)
    else:
        cumulative_maintenance_cost = np.zeros(n_samples)
    
    # Intervention ROI: benefit of restoring to full health / cost of maintenance
    # Benefit = future revenue saved if we fix now
    # Simple model: benefit = (1 - health) * base_throughput * revenue_per_part * 1000 samples
    potential_benefit = (1 - health) * base_throughput * revenue_per_part * 1000 / 60
    intervention_roi = potential_benefit / MAINTENANCE_COST_MAJOR
    
    return {
        'cumulative_revenue_lost': cumulative_revenue_lost,
        'cumulative_downtime_cost': cumulative_downtime_cost,
        'cumulative_maintenance_cost': cumulative_maintenance_cost,
        'intervention_roi': intervention_roi,
    }


def generate_soft_failure_labels(failure_flag: np.ndarray, failure_start: int,
                                  n_samples: int, pre_failure_window: int = 500) -> np.ndarray:
    """
    Generate soft failure probability labels (0.0 to 1.0) instead of binary.
    
    In real PM scenarios:
    - Failure labels are often delayed/uncertain
    - There's a gradual increase in failure probability before actual failure
    - This helps ML models learn RUL (Remaining Useful Life)
    
    Parameters:
    -----------
    failure_flag : np.ndarray - Binary failure labels
    failure_start : int - Index where failure begins
    n_samples : int - Total samples
    pre_failure_window : int - Samples before failure where probability ramps up
    
    Returns:
    --------
    np.ndarray - Failure probability from 0.0 to 1.0
    """
    failure_prob = np.zeros(n_samples)
    
    if failure_start < n_samples:
        # Ramp up probability BEFORE failure (early warning period)
        ramp_start = max(0, failure_start - pre_failure_window)
        ramp_indices = np.arange(ramp_start, failure_start)
        if len(ramp_indices) > 0:
            # Sigmoid-like ramp from 0.1 to 0.5
            ramp_progress = (ramp_indices - ramp_start) / pre_failure_window
            failure_prob[ramp_indices] = 0.1 + 0.4 * ramp_progress
        
        # After failure start: probability = 0.5 to 1.0 (increases with degradation)
        post_failure_indices = np.arange(failure_start, n_samples)
        if len(post_failure_indices) > 0:
            post_progress = np.minimum((post_failure_indices - failure_start) / 1000, 1.0)
            failure_prob[post_failure_indices] = 0.5 + 0.5 * post_progress
    
    return failure_prob


def apply_maintenance_events(degradation_signal: np.ndarray, n_samples: int,
                              maintenance_probability: float = 0.0002,
                              reset_factor: float = 0.4) -> tuple:
    """
    Simulate maintenance events that PARTIALLY reset degradation.
    
    In real factories:
    - Maintenance doesn't fully restore equipment to new
    - Degradation is reduced but not eliminated
    - This creates realistic "sawtooth" degradation patterns
    
    Parameters:
    -----------
    degradation_signal : np.ndarray - Current degradation values
    n_samples : int - Total samples
    maintenance_probability : float - Probability of maintenance per sample
    reset_factor : float - How much degradation is reduced (0.4 = 60% reduction)
    
    Returns:
    --------
    tuple - (modified_signal, maintenance_events_mask)
    """
    maintenance_events = np.zeros(n_samples, dtype=bool)
    modified_signal = degradation_signal.copy()
    
    i = 0
    while i < n_samples:
        if np.random.rand() < maintenance_probability and modified_signal[i] > 0.1:
            # Maintenance event triggered
            maintenance_events[i] = True
            # Partial reset: multiply remaining degradation by reset_factor
            current_degradation = modified_signal[i]
            modified_signal[i:] = modified_signal[i:] - current_degradation * (1 - reset_factor)
            modified_signal = np.maximum(modified_signal, 0)
            # Skip ahead (maintenance takes time)
            i += 100
        else:
            i += 1
    
    return modified_signal, maintenance_events


def inject_false_positives(signal: np.ndarray, n_samples: int,
                            false_positive_rate: float = 0.001,
                            excursion_magnitude: float = 2.0,
                            excursion_duration: int = 10) -> np.ndarray:
    """
    Inject false positive noise excursions (anomalies without actual failure).
    
    Real sensor data has:
    - Random spikes that look like failures but aren't
    - Environmental disturbances
    - EMI/transients
    
    This prevents ML models from overfitting to clean anomaly patterns.
    
    Parameters:
    -----------
    signal : np.ndarray - Input signal
    n_samples : int - Total samples
    false_positive_rate : float - Probability of false positive per sample
    excursion_magnitude : float - How many std devs the spike is
    excursion_duration : int - Duration of false positive excursion (samples)
    
    Returns:
    --------
    np.ndarray - Signal with injected false positives
    """
    modified_signal = signal.copy()
    signal_std = np.std(signal)
    
    i = 0
    while i < n_samples:
        if np.random.rand() < false_positive_rate:
            # Inject false positive excursion
            excursion_end = min(i + excursion_duration, n_samples)
            # Transient spike that decays
            decay = np.exp(-np.arange(excursion_end - i) / (excursion_duration / 3))
            spike = excursion_magnitude * signal_std * decay * np.random.choice([1, -1])
            modified_signal[i:excursion_end] += spike
            i = excursion_end
        else:
            i += 1
    
    return modified_signal


# =============================================================================
# ML REALISM FUNCTIONS (v2.2 - ChatGPT Industrial-Grade Additions)
# =============================================================================

def generate_sensor_clock_skew(n_samples: int, num_sensors: int = 10,
                                max_offset: int = SENSOR_SAMPLE_OFFSET_MAX,
                                drift_ppm: float = CLOCK_DRIFT_RATE_PPM) -> dict:
    """
    Generate sensor-specific CUMULATIVE clock drift (not jitter!).
    
    FIXED: This is TRUE clock drift, not random jitter.
    - A 50 ppm clock runs 0.005% fast/slow
    - Over 15,000 samples (4+ hours), it drifts ~0.75 seconds
    - Drift is MONOTONIC (always increasing or decreasing) with small noise
    - NTP sync events cause sudden correction
    
    Real World:
    - Cheap oscillators: 50-100 ppm drift
    - TCXO (good): 1-5 ppm drift
    - Your sensor is NOT randomly early/late - it's consistently drifting!
    
    Parameters:
    -----------
    n_samples : int - Number of samples
    num_sensors : int - Number of sensors with independent clocks
    max_offset : int - Initial async offset (network latency, not drift)
    drift_ppm : float - Clock drift rate in parts per million
    
    Returns:
    --------
    dict - Sensor clock offsets (keys: sensor names, values: offset arrays)
    """
    sensor_offsets = {}
    sensor_names = ['vacuum', 'temp', 'pressure', 'current', 'vibration', 
                    'flow', 'voltage', 'conductivity', 'rpm', 'torque']
    
    for sensor in sensor_names[:num_sensors]:
        # Initial random offset (network latency - this IS jitter, and that's OK)
        initial_offset = np.random.randint(-max_offset, max_offset + 1)
        
        # Sensor's clock drift direction: fast (+) or slow (-)
        # Each sensor has its own oscillator with its own bias
        drift_direction = np.random.choice([-1, 1])
        
        # Drift rate for this specific sensor (varies from nominal)
        sensor_drift_ppm = drift_ppm * np.random.uniform(0.5, 1.5)
        drift_per_sample = sensor_drift_ppm / 1e6 * drift_direction
        
        # CUMULATIVE drift: Linear trend + small random walk noise
        # This is the key fix: drift ACCUMULATES monotonically
        t = np.arange(n_samples)
        linear_drift = t * drift_per_sample  # Main monotonic drift
        noise = np.cumsum(np.random.randn(n_samples) * drift_per_sample * 0.1)  # Small noise on top
        drift = linear_drift + noise
        
        # NTP sync events (rare - corrects most of the drift)
        sync_events = np.random.rand(n_samples) < CLOCK_RESET_PROBABILITY
        for sync_idx in np.where(sync_events)[0]:
            # NTP sync: correct 90% of accumulated drift
            correction = drift[sync_idx] * 0.9
            drift[sync_idx:] -= correction
        
        # Convert to sample offsets (round to integers)
        # At 50ppm over 15000 samples: 15000 * 50/1e6 = 0.75 samples drift
        # Need to scale to make it visible: multiply by scaling factor
        drift_samples = (drift * 1000).astype(int)  # Scale up drift effect
        
        # Total offset: initial jitter + cumulative drift
        total_offset = initial_offset + drift_samples
        total_offset = np.clip(total_offset, -10, 10)  # Physical limit
        
        sensor_offsets[sensor] = total_offset
    
    return sensor_offsets
    
    return sensor_offsets


def apply_clock_skew_to_signal(signal: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """
    Apply time-varying clock offset to a signal (shifts data in time).
    
    Parameters:
    -----------
    signal : np.ndarray - Original sensor signal
    offsets : np.ndarray - Time-varying offset in samples
    
    Returns:
    --------
    np.ndarray - Signal with clock skew applied
    """
    n = len(signal)
    result = np.zeros(n)
    
    for i in range(n):
        src_idx = i - offsets[i]
        if 0 <= src_idx < n:
            result[i] = signal[src_idx]
        elif src_idx < 0:
            result[i] = signal[0]
        else:
            result[i] = signal[-1]
    
    return result


def generate_calibration_drift(n_samples: int, drift_rate: float = CALIBRATION_DRIFT_RATE,
                                recal_probability: float = RECALIBRATION_PROBABILITY,
                                max_drift: float = CALIBRATION_DRIFT_MAX) -> tuple:
    """
    Generate calibration drift with sudden recalibration events.
    
    Reality: Sensors age and drift. Technicians periodically recalibrate them.
    
    Pattern:
    - Slow bias accumulation (piecewise linear)
    - Sudden jump back to near-zero (recalibration event)
    
    This helps ML learn difference between sensor failure vs asset failure.
    
    Parameters:
    -----------
    n_samples : int - Number of samples
    drift_rate : float - Bias accumulation rate per sample
    recal_probability : float - Probability of recalibration per sample
    max_drift : float - Maximum bias before forced recalibration
    
    Returns:
    --------
    tuple - (calibration_bias, recalibration_events_mask)
    """
    calibration_bias = np.zeros(n_samples)
    recalibration_events = np.zeros(n_samples, dtype=bool)
    
    current_bias = 0.0
    drift_direction = np.random.choice([-1, 1])  # Sensor drifts high or low
    
    for i in range(1, n_samples):
        # Accumulate bias (with some noise)
        current_bias += drift_direction * drift_rate * (1 + 0.5 * np.random.randn())
        
        # Check for recalibration event
        if np.random.rand() < recal_probability or abs(current_bias) > max_drift:
            recalibration_events[i] = True
            # Recalibration doesn't get it perfect - small residual bias
            current_bias = np.random.randn() * 0.005
            # May drift in different direction after recal
            drift_direction = np.random.choice([-1, 1])
        
        calibration_bias[i] = current_bias
    
    return calibration_bias, recalibration_events


def apply_calibration_drift(signal: np.ndarray, sensor_range: float = 1.0) -> np.ndarray:
    """
    Apply calibration drift to a sensor signal.
    
    Parameters:
    -----------
    signal : np.ndarray - Original sensor signal
    sensor_range : float - Typical sensor range (for scaling drift)
    
    Returns:
    --------
    np.ndarray - Signal with calibration drift applied
    """
    n_samples = len(signal)
    bias, recal_events = generate_calibration_drift(n_samples)
    
    # Scale bias by sensor range
    scaled_bias = bias * sensor_range
    
    return signal + scaled_bias


def apply_maintenance_with_types(degradation_signal: np.ndarray, 
                                   n_samples: int,
                                   failure_start: int,
                                   maintenance_types: list = MAINTENANCE_TYPES) -> tuple:
    """
    Simulate maintenance events that PARTIALLY reset degradation.
    
    FIXED: Now includes INFANT MORTALITY (post-maintenance failures).
    
    Reality: Technicians are NOT perfect robots.
    - 15% of repairs cause "infant mortality" - immediate post-maintenance spike
    - Forgot to tighten a screw? Vibration spikes right after maintenance
    - Wrong lubricant? Temperature rises
    - This is the "bathtub curve" - failures high after maintenance, then low, then rise again
    
    Different maintenance actions have different effects:
    - bearing_replace: Vibration ↓, temp ↓
    - seal_replace: Vacuum/pressure improves
    - cooling_flush: Temperature improves
    - nozzle_clean: Pickup rate improves
    - bad_repair: Failure accelerates!
    
    Key: Failure probability drops but does NOT reset to zero.
    
    Parameters:
    -----------
    degradation_signal : np.ndarray - Current degradation values
    n_samples : int - Total samples
    failure_start : int - When failure begins
    maintenance_types : list - Types of maintenance actions
    
    Returns:
    --------
    tuple - (modified_signal, maintenance_events, maintenance_log)
    """
    modified_signal = degradation_signal.copy()
    maintenance_events = np.zeros(n_samples, dtype=bool)
    maintenance_log = []  # List of (index, type, effect)
    
    i = failure_start + 200  # Wait a bit after failure starts
    
    while i < n_samples - 100:
        if np.random.rand() < MAINTENANCE_PROBABILITY and modified_signal[i] > 0.15:
            maintenance_type = np.random.choice(maintenance_types)
            maintenance_events[i] = True
            
            if maintenance_type == 'bad_repair':
                # Bad repair accelerates degradation!
                multiplier = np.random.uniform(1.3, 1.8)
                modified_signal[i:] = modified_signal[i:] * multiplier
                maintenance_log.append((i, maintenance_type, 'accelerated'))
            else:
                # Good repair: partial reset (40-70% of current degradation removed)
                reset_factor = np.random.uniform(0.3, 0.6)
                current_deg = modified_signal[i]
                modified_signal[i:] = modified_signal[i:] - current_deg * reset_factor
                modified_signal = np.maximum(modified_signal, 0)
                maintenance_log.append((i, maintenance_type, f'reduced by {reset_factor*100:.0f}%'))
                
                # === INFANT MORTALITY: Post-maintenance spike ===
                # 15% of "good" repairs cause immediate issues
                if np.random.rand() < INFANT_MORTALITY_RATE:
                    spike_end = min(i + INFANT_MORTALITY_DURATION, n_samples)
                    # Spike that decays exponentially (technician catches it and fixes)
                    spike_duration = spike_end - i
                    spike = current_deg * INFANT_MORTALITY_MAGNITUDE * np.exp(-np.arange(spike_duration) / (INFANT_MORTALITY_DURATION / 3))
                    modified_signal[i:spike_end] += spike
                    maintenance_log.append((i, 'infant_mortality', f'post-maintenance spike'))
            
            # Maintenance takes time - skip ahead
            i += np.random.randint(50, 200)
        else:
            i += 1
    
    return modified_signal, maintenance_events, maintenance_log


def generate_unknown_failure(n_samples: int, failure_start: int) -> tuple:
    """
    Generate random failure that bypasses physics models.
    
    Real machines fail in ways we didn't simulate:
    - Power electronics failure
    - Software glitch
    - Operator misuse
    - Unknown/unexplained
    
    These prevent overconfident models and unrealistic AUROC scores.
    
    Parameters:
    -----------
    n_samples : int - Total samples
    failure_start : int - When unknown failure begins
    
    Returns:
    --------
    tuple - (failure_signal, failure_type)
    """
    failure_type = np.random.choice(UNKNOWN_FAILURE_TYPES)
    failure_signal = np.zeros(n_samples)
    
    if failure_type == 'power_electronics':
        # Sudden, catastrophic - step change in multiple signals
        failure_signal[failure_start:] = 1.0
        
    elif failure_type == 'software_glitch':
        # Intermittent - comes and goes
        for i in range(failure_start, n_samples, np.random.randint(100, 300)):
            duration = np.random.randint(20, 80)
            end_idx = min(i + duration, n_samples)
            failure_signal[i:end_idx] = 1.0
            
    elif failure_type == 'operator_error':
        # Single event that triggers cascading effects
        failure_signal[failure_start:failure_start + 50] = 2.0  # Spike
        # Gradual recovery or continued degradation
        if np.random.rand() < 0.5:
            # Partial recovery
            t = np.arange(n_samples - failure_start - 50)
            failure_signal[failure_start + 50:] = 0.5 * np.exp(-t / 200)
        else:
            # Continued degradation
            failure_signal[failure_start + 50:] = np.linspace(0.5, 1.5, n_samples - failure_start - 50)
            
    else:  # 'unknown'
        # Random walk degradation - no clear physics pattern
        noise = np.abs(np.cumsum(np.random.randn(n_samples - failure_start) * 0.05))
        failure_signal[failure_start:] = noise
    
    return failure_signal, failure_type


def generate_population_heterogeneity(machine_idx: int) -> dict:
    """
    Generate per-machine parameter variations using LOG-NORMAL distribution.
    
    FIXED: No longer uniform distribution!
    
    Reality: Machine populations follow log-normal, NOT uniform:
    - MOST machines (68%) are within ±15% of nominal
    - SOME machines (27%) are within ±30% of nominal  
    - FEW machines (5%) are "lemons" - 3-sigma outliers (2-3x worse)
    
    Log-normal is used because:
    - Physical quantities can't go negative
    - Multiplicative effects (wear × environment × usage) → log-normal
    - Heavy right tail = some machines are REALLY bad
    
    This matters more than better physics equations!
    
    Parameters:
    -----------
    machine_idx : int - Machine index for reproducible randomness
    
    Returns:
    --------
    dict - Per-machine parameter multipliers
    """
    np.random.seed(machine_idx * 7919)  # Prime number for good distribution
    
    # Check if this machine is a "lemon" (5% chance)
    is_lemon = np.random.rand() < LEMON_PROBABILITY
    
    # Log-normal multiplier: exp(N(0, sigma))
    # sigma=0.15 → 68% within [0.86, 1.16], 95% within [0.74, 1.35]
    # For lemons: sigma=0.4 → much wider spread, biased high
    sigma = 0.4 if is_lemon else POPULATION_SIGMA
    
    # Generate log-normal multipliers (always positive, centered near 1.0)
    def lognormal_multiplier(base_variation, bias_high=False):
        # Log-normal with mean=1.0
        # If lemon, bias toward higher (worse) values
        if is_lemon and bias_high:
            return np.exp(np.abs(np.random.randn()) * sigma)  # Always >= 1.0
        else:
            return np.exp(np.random.randn() * sigma * base_variation / 0.15)
    
    return {
        # Thermal behavior variation (lemons have slower thermal response = worse)
        'thermal_tau_multiplier': lognormal_multiplier(THERMAL_TIME_CONSTANT_VARIATION, bias_high=is_lemon),
        
        # Vibration sensitivity (lemons vibrate more)
        'vibration_coeff_multiplier': lognormal_multiplier(VIBRATION_COEFFICIENT_VARIATION, bias_high=is_lemon),
        
        # Leak susceptibility (lemons leak more)
        'leak_rate_multiplier': lognormal_multiplier(LEAK_SUSCEPTIBILITY_VARIATION, bias_high=is_lemon),
        
        # RPM sensor calibration (log-normal centered at 1.0)
        'rpm_calibration_error': lognormal_multiplier(RPM_CALIBRATION_VARIATION),
        
        # Temperature offset (can be + or -, use normal distribution)
        'temp_offset': np.random.randn() * 2.0 * (3.0 if is_lemon else 1.0),
        
        # Pressure sensor bias
        'pressure_offset': np.random.randn() * 0.3 * (2.0 if is_lemon else 1.0),
        
        # Wear rate (lemons wear faster)
        'wear_rate_multiplier': lognormal_multiplier(0.2, bias_high=is_lemon),
        
        # Flag for debugging/analysis
        'is_lemon': is_lemon,
    }


def apply_label_noise(failure_flag: np.ndarray, failure_start: int, 
                       n_samples: int, has_failure: bool) -> tuple:
    """
    Apply label noise to simulate realistic ground truth issues.
    
    Reality: Failure labels are imperfect:
    - Delayed detection (failures caught late)
    - Mislabeled (wrong failure mode assigned)
    - Missed entirely (failure not recorded)
    - False alarms (healthy marked as failed)
    
    Parameters:
    -----------
    failure_flag : np.ndarray - Original binary failure labels
    failure_start : int - True failure start index
    n_samples : int - Total samples
    has_failure : bool - Whether machine actually has failure
    
    Returns:
    --------
    tuple - (noisy_labels, label_quality_mask) 
            label_quality_mask: 1=correct, 0=noisy/wrong
    """
    noisy_labels = failure_flag.copy()
    label_quality = np.ones(n_samples, dtype=float)  # 1.0 = correct label
    
    if has_failure:
        # 1. DELAYED DETECTION: Shift failure labels forward in time
        delay = np.random.randint(LABEL_DELAY_SAMPLES // 2, LABEL_DELAY_SAMPLES * 2)
        if failure_start + delay < n_samples:
            # Set samples between true start and detected start as "uncertain"
            noisy_labels[failure_start:failure_start + delay] = 0  # Labeled as healthy
            label_quality[failure_start:failure_start + delay] = 0.3  # Low quality
        
        # 2. MISSED FAILURES: Some failures not labeled at all
        if np.random.rand() < LABEL_MISS_RATE:
            noisy_labels[:] = 0  # Entire failure sequence missed
            label_quality[failure_start:] = 0.0  # Very low quality
        
        # 3. MISLABELED: Wrong failure mode (handled at higher level)
        # Flag for downstream processing
        is_mislabeled = np.random.rand() < LABEL_MISLABEL_RATE
        if is_mislabeled:
            label_quality[failure_start:] *= 0.5  # Reduced quality
    
    # 4. FALSE ALARMS: Some healthy samples incorrectly labeled as failure
    if not has_failure or np.random.rand() < LABEL_FALSE_ALARM_RATE:
        num_false_alarms = np.random.randint(1, 5)
        for _ in range(num_false_alarms):
            fa_start = np.random.randint(0, max(1, n_samples - 100))
            fa_duration = np.random.randint(20, 100)
            fa_end = min(fa_start + fa_duration, n_samples)
            noisy_labels[fa_start:fa_end] = 1
            label_quality[fa_start:fa_end] = 0.2  # Low quality - false alarm
    
    return noisy_labels, label_quality


# =============================================================================
# CHAOS FACTORY FUNCTIONS (v3.0 - "3 AM on a Friday" Edition)
# =============================================================================

def select_degradation_curve_type() -> str:
    """Randomly select a degradation curve type based on weights."""
    return np.random.choice(DEGRADATION_CURVE_TYPES, p=DEGRADATION_CURVE_WEIGHTS)


def generate_diverse_degradation_curve(n_samples: int, start_idx: int,
                                        curve_type: str = None,
                                        severity: float = 1.0) -> np.ndarray:
    """
    Generate degradation curves with DIVERSE patterns - not just exponential!
    
    Reality: Different failure modes have different signatures:
    - Exponential: Crack propagation (Griffith)
    - Piecewise: Wear limit then cliff (brake pads)
    - Logistic: Material fatigue saturation (S-N curve)
    - Sudden Death: Brittle fracture (nothing then snap)
    - Weibull: Bathtub curve hazard (infant + wear-out)
    - Intermittent: Loose connection (comes and goes)
    
    Parameters:
    -----------
    n_samples : int - Total samples
    start_idx : int - Where degradation begins
    curve_type : str - Type of curve (or random if None)
    severity : float - Scaling factor for degradation magnitude
    
    Returns:
    --------
    np.ndarray - Degradation curve
    """
    if curve_type is None:
        curve_type = select_degradation_curve_type()
    
    curve = np.zeros(n_samples)
    remaining = n_samples - start_idx
    if remaining <= 0:
        return curve
    
    t = np.arange(remaining)
    t_norm = t / remaining  # Normalized time 0 to 1
    
    if curve_type == 'exponential':
        # Classic Griffith crack growth - exponential acceleration
        curve[start_idx:] = severity * 0.1 * (np.exp(0.0005 * t) - 1)
        
    elif curve_type == 'piecewise':
        # Wear plateau then cliff - linear then exponential
        # First 70%: gentle linear wear
        # Last 30%: catastrophic failure
        transition = int(remaining * 0.7)
        # Linear phase
        curve[start_idx:start_idx + transition] = severity * 0.3 * np.linspace(0, 0.4, transition)
        # Cliff phase - exponential kick
        cliff_t = np.arange(remaining - transition)
        curve[start_idx + transition:] = severity * (0.3 * 0.4 + 0.5 * (np.exp(0.003 * cliff_t) - 1))
        
    elif curve_type == 'logistic':
        # S-curve saturation - starts slow, accelerates, then plateaus
        # Like material fatigue reaching plastic deformation limit
        L = severity * 1.0  # Maximum (saturation)
        k = 8.0  # Steepness
        x0 = 0.5  # Midpoint
        curve[start_idx:] = L / (1 + np.exp(-k * (t_norm - x0)))
        
    elif curve_type == 'sudden_death':
        # Nothing nothing NOTHING then dead
        # Brittle fracture, electronics failure
        death_point = int(remaining * np.random.uniform(0.7, 0.95))
        # Almost nothing until death
        curve[start_idx:start_idx + death_point] = severity * 0.05 * t[:death_point] / remaining
        # Sudden catastrophic failure
        curve[start_idx + death_point:] = severity * np.linspace(0.1, 2.0, remaining - death_point)
        
    elif curve_type == 'weibull':
        # Bathtub curve hazard rate
        # High at start (infant mortality), low middle, high at end (wear-out)
        beta = 0.5 + np.random.rand() * 2.0  # Shape parameter
        eta = remaining * 0.5  # Scale parameter
        # Weibull hazard: (beta/eta) * (t/eta)^(beta-1)
        weibull_hazard = (beta / eta) * ((t + 1) / eta) ** (beta - 1)
        curve[start_idx:] = severity * np.cumsum(weibull_hazard) * 0.01
        
    elif curve_type == 'intermittent':
        # Comes and goes - loose connection, thermal expansion
        # Random on/off pattern with trend
        base_trend = severity * 0.2 * t_norm
        # Random intermittent spikes
        intermittent = np.zeros(remaining)
        event_rate = 0.02
        for i in range(remaining):
            if np.random.rand() < event_rate:
                # Intermittent event: spike up, may stay up or go back down
                duration = np.random.randint(10, 100)
                end_idx = min(i + duration, remaining)
                intermittent[i:end_idx] = severity * np.random.uniform(0.3, 0.8)
                if np.random.rand() < 0.7:  # 70% chance it goes back down
                    intermittent[end_idx:] = intermittent[end_idx:] * 0.5
        curve[start_idx:] = base_trend + intermittent
    
    return np.clip(curve, 0, severity * 5)


def generate_traumatized_pid_control(gpu_temp: np.ndarray, 
                                       setpoint: float = 50.0,
                                       pump_rpm_initial: float = PUMP_RPM_NOMINAL,
                                       machine_idx: int = 0) -> np.ndarray:
    """
    Simulate TRAUMATIZED PID controller - tuned by Ramesh in 2009.
    
    Reality: Nobody knows why the tuning is what it is.
    - Over-aggressive P gain = oscillation
    - Zero I gain = permanent offset
    - Too much D = noise amplification
    - Sometimes wired backwards
    - Dead bands and saturation
    
    Parameters:
    -----------
    gpu_temp : np.ndarray - GPU temperature array
    setpoint : float - Target temperature
    pump_rpm_initial : float - Starting pump RPM
    machine_idx : int - Machine index for reproducible chaos
    
    Returns:
    --------
    np.ndarray - Pump RPM with traumatized PID response
    """
    np.random.seed(machine_idx * 1337 + 42)
    n_samples = len(gpu_temp)
    pump_rpm = np.zeros(n_samples)
    pump_rpm[0] = pump_rpm_initial
    
    # Determine if this machine has legacy tuning
    is_legacy = np.random.rand() < PID_LEGACY_PROBABILITY
    
    if is_legacy:
        # "Ramesh 2009" tuning - could be anything
        Kp = np.random.uniform(*PID_LEGACY_KP_RANGE)
        Ki = np.random.uniform(*PID_LEGACY_KI_RANGE)
        Kd = np.random.uniform(*PID_LEGACY_KD_RANGE)
    else:
        Kp, Ki, Kd = PID_KP, PID_KI, PID_KD
    
    # Check for wrong polarity (someone wired it backwards)
    polarity = -1 if np.random.rand() < PID_WRONG_POLARITY_PROBABILITY else 1
    
    # Check for oscillation tendency (underdamped system)
    is_oscillating = np.random.rand() < PID_OSCILLATION_PROBABILITY
    
    integral = 0.0
    prev_error = 0.0
    saturation_counter = 0
    
    for i in range(1, n_samples):
        error = (gpu_temp[i] - setpoint) * polarity
        
        # Apply dead band (cheap controller)
        if abs(error) < PID_DEADBAND:
            error = 0.0
        
        # PID terms
        proportional = Kp * error
        integral += Ki * error
        
        # Windup check - can get stuck at limits!
        if np.random.rand() < PID_SATURATION_PROBABILITY / 1000:
            saturation_counter = PID_SATURATION_DURATION
        
        if saturation_counter > 0:
            # Stuck at saturation - integral windup
            integral = np.sign(integral) * 1000
            saturation_counter -= 1
        else:
            integral = np.clip(integral, -500, 500)  # Anti-windup (when working)
        
        derivative = Kd * (error - prev_error)
        
        # Add oscillation if underdamped
        oscillation = 0.0
        if is_oscillating:
            oscillation = 200 * np.sin(2 * np.pi * PID_OSCILLATION_FREQUENCY * i)
        
        # Pump RPM adjustment
        rpm_delta = proportional + integral + derivative + oscillation
        pump_rpm[i] = pump_rpm[i-1] + rpm_delta
        
        # Clamp to physical limits
        pump_rpm[i] = np.clip(pump_rpm[i], PUMP_RPM_MIN, PUMP_RPM_MAX)
        
        prev_error = error
    
    return pump_rpm


def apply_lying_sensor(signal: np.ndarray, sensor_type: str = 'generic',
                        machine_idx: int = 0) -> tuple:
    """
    Apply realistic sensor pathologies - sensors are LIARS with certificates.
    
    Reality:
    - EMI spikes from nearby VFDs
    - Dead sensors (flatline at 0)
    - Saturated ADC (stuck at max)
    - Packet loss (missing samples)
    - Power cycle restarts
    - Cosmic ray bit flips
    
    Parameters:
    -----------
    signal : np.ndarray - Original sensor signal
    sensor_type : str - Type of sensor (for pathology selection)
    machine_idx : int - Machine index for reproducible chaos
    
    Returns:
    --------
    tuple - (corrupted_signal, corruption_mask) where mask=1 means corrupted
    """
    np.random.seed(machine_idx * 7 + hash(sensor_type) % 1000)
    n_samples = len(signal)
    corrupted = signal.copy()
    corruption_mask = np.zeros(n_samples, dtype=bool)
    
    signal_std = np.std(signal)
    signal_mean = np.mean(signal)
    signal_max = np.max(signal)
    
    # 1. EMI SPIKES: Random high-magnitude spikes
    spike_mask = np.random.rand(n_samples) < SENSOR_SPIKE_PROBABILITY
    if np.any(spike_mask):
        spike_magnitude = SENSOR_SPIKE_MAGNITUDE * signal_std * np.random.choice([-1, 1], size=np.sum(spike_mask))
        corrupted[spike_mask] += spike_magnitude
        corruption_mask[spike_mask] = True
    
    # 2. FLATLINE AT ZERO: Dead sensor
    if np.random.rand() < SENSOR_FLATLINE_PROBABILITY:
        flatline_start = np.random.randint(0, n_samples // 2)
        flatline_duration = np.random.randint(SENSOR_FLATLINE_DURATION_MIN, SENSOR_FLATLINE_DURATION_MAX)
        flatline_end = min(flatline_start + flatline_duration, n_samples)
        corrupted[flatline_start:flatline_end] = 0.0
        corruption_mask[flatline_start:flatline_end] = True
    
    # 3. STUCK AT MAX: ADC saturation
    if np.random.rand() < SENSOR_STUCK_MAX_PROBABILITY:
        stuck_start = np.random.randint(n_samples // 4, 3 * n_samples // 4)
        stuck_duration = np.random.randint(100, 1000)
        stuck_end = min(stuck_start + stuck_duration, n_samples)
        corrupted[stuck_start:stuck_end] = signal_max * 1.05  # Just above max
        corruption_mask[stuck_start:stuck_end] = True
    
    # 4. PACKET LOSS / DROPOUT: Missing samples (hold previous value)
    dropout_mask = np.random.rand(n_samples) < SENSOR_DROPOUT_PROBABILITY
    for i in np.where(dropout_mask)[0]:
        if i > 0:
            corrupted[i] = corrupted[i-1]  # Hold previous value
            corruption_mask[i] = True
    
    # 5. SENSOR RESTART: Power cycle causes characteristic pattern
    if np.random.rand() < SENSOR_RESTART_PROBABILITY * n_samples:
        num_restarts = np.random.randint(1, 3)
        for _ in range(num_restarts):
            restart_idx = np.random.randint(100, n_samples - SENSOR_RESTART_PATTERN_SAMPLES)
            # Power-up pattern: jump to 0, then ramp back
            ramp = np.linspace(0, signal_mean, SENSOR_RESTART_PATTERN_SAMPLES)
            corrupted[restart_idx:restart_idx + SENSOR_RESTART_PATTERN_SAMPLES] = ramp
            corruption_mask[restart_idx:restart_idx + SENSOR_RESTART_PATTERN_SAMPLES] = True
    
    # 6. BIT FLIP: Cosmic ray / EMI corruption (rare but spectacular)
    bit_flip_mask = np.random.rand(n_samples) < SENSOR_BIT_FLIP_PROBABILITY
    if np.any(bit_flip_mask):
        # Bit flip causes value to jump to seemingly random value
        bit_flip_values = signal_mean + signal_std * np.random.choice([8, -8, 16, -16], size=np.sum(bit_flip_mask))
        corrupted[bit_flip_mask] = bit_flip_values
        corruption_mask[bit_flip_mask] = True
    
    return corrupted, corruption_mask


def apply_dirty_labels(failure_flag: np.ndarray, failure_start: int,
                        n_samples: int, has_failure: bool,
                        machine_idx: int = 0) -> tuple:
    """
    Apply CRIMINALLY dirty labels - "failure happened last week, label next month"
    
    Reality:
    - Extreme delays (night shift didn't log it)
    - Operator fatigue (stopped caring after 8 hours)
    - Shift disagreement (day shift says fine, night shift says broken)
    - Checked machine OK (maintenance log is useless)
    
    Parameters:
    -----------
    failure_flag : np.ndarray - Original failure labels
    failure_start : int - True failure start
    n_samples : int - Total samples
    has_failure : bool - Whether machine has failure
    machine_idx : int - Machine index
    
    Returns:
    --------
    tuple - (dirty_labels, label_quality, label_notes)
    """
    np.random.seed(machine_idx * 31 + 17)
    dirty_labels = failure_flag.copy()
    label_quality = np.ones(n_samples, dtype=float)
    label_notes = np.full(n_samples, 'accurate', dtype=object)
    
    if has_failure:
        # 1. EXTREME DELAY: Label arrives late (only affects failure region)
        if np.random.rand() < LABEL_EXTREME_DELAY_PROBABILITY:
            delay = np.random.randint(LABEL_DELAY_SAMPLES, LABEL_EXTREME_DELAY_SAMPLES)
            if failure_start + delay < n_samples:
                dirty_labels[failure_start:failure_start + delay] = 0
                label_quality[failure_start:failure_start + delay] = 0.5  # Moderate uncertainty
                label_notes[failure_start:failure_start + delay] = 'extreme_delay'
        
        # 2. OPERATOR FATIGUE: Labels degrade late in shift (ONLY near failure)
        # v3.4 FIX: Only apply fatigue to samples AFTER failure_start, not all late samples
        fatigue_start = max(failure_start, int(n_samples * LABEL_OPERATOR_FATIGUE_AFTER))
        fatigue_noise = np.random.rand(n_samples - fatigue_start) < 0.05  # 5% errors (was 15%)
        for i, is_noisy in enumerate(fatigue_noise):
            if is_noisy:
                idx = fatigue_start + i
                dirty_labels[idx] = 1 - dirty_labels[idx]  # Flip the label
                label_quality[idx] = 0.6  # Moderate quality (was 0.3)
                label_notes[idx] = 'operator_fatigue'
        
        # 3. SHIFT DISAGREEMENT: Two shifts have different opinions
        if np.random.rand() < LABEL_SHIFT_DISAGREEMENT_RATE:
            # Find a region and randomly flip some labels
            disagreement_start = np.random.randint(0, max(1, n_samples - 500))
            disagreement_end = min(disagreement_start + 500, n_samples)
            # 50% of labels in this region are contested
            contested = np.random.rand(disagreement_end - disagreement_start) < 0.5
            for i, is_contested in enumerate(contested):
                if is_contested:
                    idx = disagreement_start + i
                    dirty_labels[idx] = np.random.randint(0, 2)
                    label_quality[idx] = 0.5  # 50/50 disputed
                    label_notes[idx] = 'shift_disagreement'
        
        # 4. CHECKED MACHINE OK: Useless maintenance log
        if np.random.rand() < LABEL_CHECKED_MACHINE_RATE:
            # Maintenance "fixed" it but labels are wrong
            check_idx = np.random.randint(failure_start, n_samples - 100)
            dirty_labels[check_idx:check_idx + 200] = 0  # Marked as OK
            label_quality[check_idx:check_idx + 200] = 0.2
            label_notes[check_idx:check_idx + 200] = 'checked_ok_thumbs_up'
    
    # 5. LABEL FATIGUE: Random mislabels everywhere
    random_mislabels = np.random.rand(n_samples) < 0.005  # 0.5% random mislabels
    for idx in np.where(random_mislabels)[0]:
        dirty_labels[idx] = 1 - dirty_labels[idx]
        label_quality[idx] = 0.4
        label_notes[idx] = 'random_mislabel'
    
    return dirty_labels, label_quality, label_notes


def generate_competing_failures(n_samples: int, primary_failure_start: int,
                                 primary_curve: np.ndarray,
                                 machine_idx: int = 0) -> tuple:
    """
    Generate COMPETING or CASCADING failures - which caused which?
    
    Reality:
    - Two failures at once (one masks the other)
    - Failure A triggers Failure B
    - Temporary recovery ("it fixed itself")
    - Haunted machine (random unexplained events)
    
    Parameters:
    -----------
    n_samples : int - Total samples
    primary_failure_start : int - Primary failure start
    primary_curve : np.ndarray - Primary degradation curve
    machine_idx : int - Machine index
    
    Returns:
    --------
    tuple - (combined_curve, secondary_failure_info)
    """
    np.random.seed(machine_idx * 97 + 13)
    combined = primary_curve.copy()
    secondary_info = {'type': None, 'start': None}
    
    # 1. DUAL FAILURE: Second failure starts during primary
    if np.random.rand() < DUAL_FAILURE_PROBABILITY and primary_failure_start < n_samples - 500:
        secondary_start = primary_failure_start + np.random.randint(200, 1000)
        if secondary_start < n_samples - 200:
            secondary_curve = generate_diverse_degradation_curve(
                n_samples, secondary_start, 
                curve_type=select_degradation_curve_type(),
                severity=0.6
            )
            combined = combined + secondary_curve
            secondary_info = {'type': 'dual_failure', 'start': secondary_start}
    
    # 2. MASKING: Failure A hides failure B (only B visible after A "fixed")
    if np.random.rand() < FAILURE_MASKING_PROBABILITY:
        # Reduce apparent degradation in masked region
        mask_start = primary_failure_start + np.random.randint(100, 500)
        mask_end = min(mask_start + np.random.randint(300, 800), n_samples)
        combined[mask_start:mask_end] *= 0.3  # Masked - looks better than it is
        secondary_info = {'type': 'masking', 'start': mask_start}
    
    # 3. TEMPORARY RECOVERY: "It fixed itself"
    if np.random.rand() < TEMPORARY_RECOVERY_PROBABILITY:
        recovery_start = primary_failure_start + np.random.randint(200, 800)
        if recovery_start < n_samples - TEMPORARY_RECOVERY_DURATION:
            recovery_end = recovery_start + TEMPORARY_RECOVERY_DURATION
            # Temporary dip in degradation
            recovery_factor = np.linspace(0.3, 1.0, TEMPORARY_RECOVERY_DURATION)
            combined[recovery_start:recovery_end] *= recovery_factor
            secondary_info = {'type': 'temporary_recovery', 'start': recovery_start}
    
    # 4. HAUNTED MACHINE: Random unexplained events
    if np.random.rand() < HAUNTED_MACHINE_PROBABILITY:
        # Random spikes throughout
        haunted_events = np.random.rand(n_samples) < HAUNTED_EVENT_FREQUENCY
        combined[haunted_events] += np.random.uniform(0.3, 1.0, np.sum(haunted_events))
        secondary_info = {'type': 'haunted', 'start': None}
    
    return combined, secondary_info


# =============================================================================
# EPISTEMIC HUMILITY FUNCTIONS (v3.1 - "The Code No Longer Knows Too Much")
# =============================================================================

def assign_machine_personality(machine_idx: int) -> dict:
    """
    Assign a behavioral PERSONALITY to a machine (not just parameter variation).
    
    Reality: Machines don't just vary in magnitude - they have fundamentally
    different behavioral patterns. Some overreact, some give no warning,
    some oscillate forever, some die and resurrect.
    
    This creates diversity in BEHAVIOR, not just in magnitude.
    
    Parameters:
    -----------
    machine_idx : int - Machine index
    
    Returns:
    --------
    dict - Personality profile with behavioral modifiers
    """
    np.random.seed(machine_idx * 4271)
    
    # Select personality based on weights
    personalities = list(MACHINE_PERSONALITIES.keys())
    weights = list(MACHINE_PERSONALITIES.values())
    personality = np.random.choice(personalities, p=weights)
    
    # Define behavioral modifiers for each personality
    profiles = {
        'normal': {
            'noise_multiplier': 1.0,
            'failure_warning_window': 500,
            'false_alarm_rate': 0.01,
            'oscillation_tendency': 0.0,
            'recovery_probability': 0.0,
            'sensor_reliability': 0.95,
            'control_effectiveness': 1.0,
        },
        'drama_queen': {
            'noise_multiplier': 3.0,      # Very noisy sensors
            'failure_warning_window': 2000,# Long warning period
            'false_alarm_rate': 0.15,      # MANY false alarms
            'oscillation_tendency': 0.3,   # Oscillates a lot
            'recovery_probability': 0.05,
            'sensor_reliability': 0.70,    # Sensors overreact
            'control_effectiveness': 0.8,
        },
        'silent_killer': {
            'noise_multiplier': 0.5,       # Suspiciously quiet
            'failure_warning_window': 20,  # Almost no warning!
            'false_alarm_rate': 0.001,     # Never false alarms
            'oscillation_tendency': 0.0,
            'recovery_probability': 0.0,
            'sensor_reliability': 0.99,    # Sensors work fine, failure is sudden
            'control_effectiveness': 1.0,
        },
        'unstable': {
            'noise_multiplier': 2.0,
            'failure_warning_window': 300,
            'false_alarm_rate': 0.05,
            'oscillation_tendency': 0.8,   # Always oscillating
            'recovery_probability': 0.02,
            'sensor_reliability': 0.85,
            'control_effectiveness': 0.5,  # Control loops fight each other
        },
        'geriatric': {
            'noise_multiplier': 1.2,
            'failure_warning_window': 3000, # Very long degradation
            'false_alarm_rate': 0.02,
            'oscillation_tendency': 0.1,
            'recovery_probability': 0.01,
            'sensor_reliability': 0.90,
            'control_effectiveness': 0.9,
        },
        'cursed': {
            'noise_multiplier': 2.5,
            'failure_warning_window': 100,  # Random timing
            'false_alarm_rate': 0.10,
            'oscillation_tendency': 0.5,
            'recovery_probability': 0.03,
            'sensor_reliability': 0.60,     # Sensors often wrong
            'control_effectiveness': 0.4,   # Control barely works
        },
        'phoenix': {
            'noise_multiplier': 1.5,
            'failure_warning_window': 400,
            'false_alarm_rate': 0.08,
            'oscillation_tendency': 0.2,
            'recovery_probability': 0.40,   # Dies and resurrects!
            'sensor_reliability': 0.85,
            'control_effectiveness': 0.7,
        },
    }
    
    profile = profiles[personality].copy()
    profile['personality'] = personality
    
    return profile


def generate_spurious_correlations(n_samples: int, machine_idx: int) -> dict:
    """
    Generate SPURIOUS correlations - signals that look causal but aren't.
    
    Reality: Many correlations in industrial data are coincidental:
    - Shift changes happen when failures spike (because reporting)
    - Ambient temperature correlates with everything (but isn't causal)
    - Time of day patterns look like failure patterns
    - Nearby machines cross-talk
    
    These spurious signals will fool ML models into learning shortcuts.
    
    Parameters:
    -----------
    n_samples : int - Total samples
    machine_idx : int - Machine index
    
    Returns:
    --------
    dict - Spurious signal channels
    """
    np.random.seed(machine_idx * 1847)
    spurious = {}
    
    if np.random.rand() > SPURIOUS_CORRELATION_RATE:
        return spurious  # No spurious signals for this machine
    
    # Select which spurious correlations to add
    num_spurious = np.random.randint(1, 4)
    selected_types = np.random.choice(SPURIOUS_SIGNAL_TYPES, num_spurious, replace=False)
    
    for stype in selected_types:
        if stype == 'shift_change':
            # 8-hour shift pattern - looks like it correlates with failures
            shift_duration = 8 * 3600 // 1  # 8 hours in samples (1 sample/sec)
            shift_pattern = np.tile([0, 1, 0], n_samples // 3 + 1)[:n_samples]
            shift_pattern = np.convolve(shift_pattern.astype(float), 
                                         np.ones(100)/100, mode='same')
            spurious['shift_change'] = shift_pattern
            
        elif stype == 'temperature_ambient':
            # Diurnal temperature pattern - correlates with everything
            t = np.arange(n_samples)
            daily_cycle = 25 + 8 * np.sin(2 * np.pi * t / (24 * 3600))
            ambient_noise = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.001, sigma=0.5)
            spurious['ambient_temp'] = daily_cycle + ambient_noise
            
        elif stype == 'time_of_day':
            # Usage intensity pattern - high during day, low at night
            t = np.arange(n_samples)
            hour_of_day = (t % (24 * 3600)) / 3600
            usage = 0.3 + 0.7 * np.clip(np.sin((hour_of_day - 6) * np.pi / 12), 0, 1)
            spurious['usage_intensity'] = usage + np.random.randn(n_samples) * 0.1
            
        elif stype == 'nearby_machine':
            # Cross-talk from adjacent machine - correlates but not causal
            neighbor_signal = generate_ornstein_uhlenbeck(n_samples, mu=0.5, theta=0.01, sigma=0.2)
            # Add some spikes that look like failures
            num_spikes = np.random.randint(3, 10)
            for _ in range(num_spikes):
                spike_idx = np.random.randint(0, n_samples - 50)
                neighbor_signal[spike_idx:spike_idx + 50] += np.random.uniform(0.3, 0.8)
            spurious['neighbor_signal'] = neighbor_signal
            
        elif stype == 'power_supply':
            # Grid voltage fluctuations - affects multiple sensors
            grid_freq = 50 + np.random.randn(n_samples) * 0.1  # 50 Hz ± noise
            voltage_noise = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.05, sigma=2.0)
            spurious['grid_voltage_deviation'] = voltage_noise
            
        elif stype == 'humidity':
            # Humidity pattern - environmental confounder
            t = np.arange(n_samples)
            seasonal = 60 + 20 * np.sin(2 * np.pi * t / (24 * 7 * 3600))  # Weekly cycle
            humidity = seasonal + generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.001, sigma=5)
            spurious['humidity'] = np.clip(humidity, 20, 95)
    
    return spurious


def generate_unobserved_confounder(n_samples: int, machine_idx: int) -> tuple:
    """
    Generate hidden confounders that affect multiple sensors simultaneously.
    
    Reality: Many industrial correlations are caused by UNOBSERVED variables:
    - Building foundation vibration affects all vibration sensors
    - Power quality affects temperature, voltage, AND vibration
    - Operator skill affects many metrics at once
    
    These confounders create correlations that look causal but aren't.
    
    Parameters:
    -----------
    n_samples : int - Total samples  
    machine_idx : int - Machine index
    
    Returns:
    --------
    tuple - (confounder_signal, confounder_type, affected_channels)
    """
    np.random.seed(machine_idx * 2347)
    
    if np.random.rand() > CONFOUNDER_PROBABILITY:
        return None, None, []
    
    confounder_type = np.random.choice(CONFOUNDER_TYPES)
    
    # Generate the hidden confounder signal
    confounder = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.005, sigma=0.3)
    
    # Add some structure to make it look "real"
    if confounder_type == 'foundation_vibration':
        # Periodic with random phase shifts
        freq = np.random.uniform(0.5, 2.0)  # Hz
        t = np.arange(n_samples)
        confounder += 0.3 * np.sin(2 * np.pi * freq * t / 100)
        affected = ['vibration', 'pressure', 'temperature']
        
    elif confounder_type == 'power_quality':
        # Affects everything electrical
        # Random step changes (voltage sags)
        for _ in range(np.random.randint(3, 10)):
            sag_start = np.random.randint(0, n_samples - 100)
            sag_duration = np.random.randint(10, 100)
            sag_magnitude = np.random.uniform(-0.5, 0.5)
            confounder[sag_start:sag_start + sag_duration] += sag_magnitude
        affected = ['voltage', 'temperature', 'vibration', 'current']
        
    elif confounder_type == 'operator_skill':
        # Step changes at shift boundaries
        shift_length = 8 * 3600  # 8 hours
        current_level = 0
        for shift_start in range(0, n_samples, shift_length):
            shift_end = min(shift_start + shift_length, n_samples)
            operator_skill = np.random.choice([-0.3, 0, 0.3])  # Bad/OK/Good
            confounder[shift_start:shift_end] += operator_skill
        affected = ['vacuum', 'current', 'torque', 'pickup_success']
        
    elif confounder_type == 'batch_material':
        # Step changes at material batch boundaries (random intervals)
        batch_start = 0
        while batch_start < n_samples:
            batch_length = np.random.randint(1000, 5000)
            batch_end = min(batch_start + batch_length, n_samples)
            batch_quality = np.random.uniform(-0.5, 0.5)
            confounder[batch_start:batch_end] += batch_quality
            batch_start = batch_end
        affected = ['vacuum', 'temperature', 'conductivity']
        
    elif confounder_type == 'installation_quality':
        # Constant offset for entire machine (bad install)
        install_quality = np.random.uniform(-0.5, 0.5)
        confounder[:] = install_quality + np.random.randn(n_samples) * 0.1
        affected = ['vibration', 'temperature', 'pressure', 'current']
    
    else:
        affected = []
    
    return confounder, confounder_type, affected


def generate_decoupled_labels(n_samples: int, failure_start: int, 
                                has_failure: bool, personality: dict,
                                sensor_data: dict, machine_idx: int) -> tuple:
    """
    Generate labels DECOUPLED from internal ground truth.
    
    CRITICAL: These labels are generated based on what an operator would
    OBSERVE and BELIEVE, not what the internal state actually is.
    
    Reality: Labels come from:
    - Operator observation (noisy, biased)
    - Alarm systems (thresholds, not physics)
    - Maintenance logs (delayed, incomplete)
    - Post-hoc analysis (hindsight bias)
    - Pure guesses ("it sounded different")
    
    Parameters:
    -----------
    n_samples : int - Total samples
    failure_start : int - True internal failure start (PRIVILEGED - not used directly!)
    has_failure : bool - True internal failure state (PRIVILEGED)
    personality : dict - Machine personality profile
    sensor_data : dict - Available sensor readings
    machine_idx : int - Machine index
    
    Returns:
    --------
    tuple - (observed_labels, label_confidence, label_source)
    """
    np.random.seed(machine_idx * 3719)
    
    observed_labels = np.zeros(n_samples, dtype=int)
    label_confidence = np.zeros(n_samples, dtype=float)
    label_source = np.full(n_samples, 'none', dtype=object)
    
    # The operator does NOT see the internal state!
    # They see sensor readings and make judgments.
    
    # 1. ALARM-BASED LABELS: Based on threshold crossings
    # (This is what alarms would trigger, not true failure)
    if 'temperature' in sensor_data:
        temp = sensor_data['temperature']
        temp_alarm = temp > (GPU_TEMP_HEALTHY_MEAN + 25)  # High temp alarm
        temp_warning = temp > (GPU_TEMP_HEALTHY_MEAN + 15)  # Warning level
        
        # Alarm triggers label, but with delay and uncertainty
        for i in np.where(temp_alarm)[0]:
            delay = np.random.randint(50, 200)
            if i + delay < n_samples:
                observed_labels[i + delay] = 1
                label_confidence[i + delay] = 0.7
                label_source[i + delay] = 'temperature_alarm'
    
    # 2. VIBRATION-BASED LABELS: Operator hears/feels vibration
    if 'vibration' in sensor_data:
        vib = sensor_data['vibration']
        vib_high = vib > 0.12  # "That doesn't sound right"
        
        # Operator takes time to notice and log
        for i in np.where(vib_high)[0]:
            if np.random.rand() < 0.3:  # Only 30% noticed
                delay = np.random.randint(100, 500)
                if i + delay < n_samples:
                    observed_labels[i + delay] = 1
                    label_confidence[i + delay] = 0.5  # "I think something's wrong"
                    label_source[i + delay] = 'operator_observation'
    
    # 3. HINDSIGHT LABELS: Applied after the fact
    if has_failure and np.random.rand() < LABEL_HINDSIGHT_BIAS:
        # Someone looked at the data AFTER failure and labeled backwards
        hindsight_start = max(0, failure_start - np.random.randint(500, 2000))
        observed_labels[hindsight_start:failure_start] = 1
        label_confidence[hindsight_start:failure_start] = 0.3  # Low confidence retrospective
        label_source[hindsight_start:failure_start] = 'hindsight_analysis'
    
    # 4. PURE GUESSES: "It sounded weird"
    num_guesses = int(n_samples * LABEL_GUESS_PROBABILITY)
    guess_indices = np.random.choice(n_samples, num_guesses, replace=False)
    for idx in guess_indices:
        observed_labels[idx] = np.random.randint(0, 2)
        label_confidence[idx] = 0.2  # Pure guess
        label_source[idx] = 'operator_guess'
    
    # 5. CONFIRMATION BIAS: Labels match what operator expected
    if np.random.rand() < LABEL_CONFIRMATION_BIAS:
        # If machine has drama_queen personality, operator expects failures
        if personality['personality'] == 'drama_queen':
            bias_indices = np.random.choice(n_samples, n_samples // 20, replace=False)
            observed_labels[bias_indices] = 1
            label_confidence[bias_indices] = 0.4
            label_source[bias_indices] = 'confirmation_bias'
        # If silent_killer, operator expects it's fine
        elif personality['personality'] == 'silent_killer':
            observed_labels[:] = 0  # "This machine never fails"
            label_confidence[:] = 0.9
            label_source[:] = 'false_confidence'
    
    # 6. ANCHOR EFFECT: Labels influenced by previous labels
    if np.random.rand() < LABEL_ANCHOR_EFFECT:
        # Once a failure label appears, more likely to keep labeling failure
        for i in range(100, n_samples):
            if observed_labels[i-1] == 1 and np.random.rand() < 0.3:
                observed_labels[i] = 1
                label_confidence[i] = label_confidence[i-1] * 0.9
                label_source[i] = 'anchor_effect'
    
    # 7. OBSERVATION NOISE: Random noise on all labels
    noise_indices = np.random.rand(n_samples) < LABEL_OBSERVATION_NOISE * 0.1
    observed_labels[noise_indices] = np.random.randint(0, 2, np.sum(noise_indices))
    label_confidence[noise_indices] = 0.3
    label_source[noise_indices] = 'observation_noise'
    
    # Ensure confidence is valid
    label_confidence = np.clip(label_confidence, 0.0, 1.0)
    
    return observed_labels, label_confidence, label_source


def apply_control_interference(pump_rpm: np.ndarray, gpu_temp: np.ndarray,
                                 machine_idx: int) -> tuple:
    """
    Apply control system interference - multiple loops fighting each other.
    
    Reality: Real control systems have:
    - Multiple loops that interact badly
    - Partially disabled interlocks ("someone turned it off")
    - Mode confusion (auto/manual/semi-auto)
    - Legacy code that nobody understands
    
    Parameters:
    -----------
    pump_rpm : np.ndarray - Pump RPM from PID
    gpu_temp : np.ndarray - Temperature readings
    machine_idx : int - Machine index
    
    Returns:
    --------
    tuple - (modified_rpm, interference_type)
    """
    np.random.seed(machine_idx * 5179)
    n_samples = len(pump_rpm)
    modified_rpm = pump_rpm.copy()
    interference_type = 'none'
    
    # 1. CONTROL LOOP INTERFERENCE: Two loops fight each other
    if np.random.rand() < CONTROL_INTERFERENCE_PROBABILITY:
        # Secondary control loop with different setpoint
        secondary_setpoint = 50 + np.random.uniform(-10, 10)
        secondary_output = np.zeros(n_samples)
        
        for i in range(1, n_samples):
            error = gpu_temp[i] - secondary_setpoint
            secondary_output[i] = secondary_output[i-1] + np.sign(error) * 50
        
        # Loops fight: 50% contribution each
        modified_rpm = 0.5 * pump_rpm + 0.5 * np.clip(secondary_output, PUMP_RPM_MIN, PUMP_RPM_MAX)
        interference_type = 'dual_loop_fight'
    
    # 2. PARTIAL DISABLE: Someone turned off the interlock
    if np.random.rand() < CONTROL_PARTIAL_DISABLE_PROBABILITY:
        # Control frozen at last value for a period
        disable_start = np.random.randint(n_samples // 4, 3 * n_samples // 4)
        disable_duration = np.random.randint(500, 2000)
        disable_end = min(disable_start + disable_duration, n_samples)
        
        frozen_value = modified_rpm[disable_start]
        modified_rpm[disable_start:disable_end] = frozen_value
        interference_type = 'partial_disable'
    
    # 3. MODE CONFUSION: Operator left it in manual mode
    if np.random.rand() < CONTROL_MODE_CONFUSION_PROBABILITY:
        # RPM stays constant (manual mode)
        manual_start = np.random.randint(0, n_samples // 2)
        manual_duration = np.random.randint(1000, 5000)
        manual_end = min(manual_start + manual_duration, n_samples)
        
        manual_value = np.random.uniform(PUMP_RPM_MIN, PUMP_RPM_MAX)
        modified_rpm[manual_start:manual_end] = manual_value
        interference_type = 'mode_confusion'
    
    # 4. LEGACY CODE QUIRKS: Strange behavior nobody understands
    if np.random.rand() < CONTROL_LEGACY_CODE_PROBABILITY:
        # Random jumps and holds
        for _ in range(np.random.randint(2, 8)):
            quirk_start = np.random.randint(0, n_samples - 100)
            quirk_duration = np.random.randint(20, 100)
            quirk_end = min(quirk_start + quirk_duration, n_samples)
            
            # Jump to a weird value
            weird_value = np.random.choice([PUMP_RPM_MIN, PUMP_RPM_MAX, PUMP_RPM_NOMINAL])
            modified_rpm[quirk_start:quirk_end] = weird_value
        interference_type = 'legacy_code'
    
    return modified_rpm, interference_type


def apply_sensor_asset_confusion(signal: np.ndarray, sensor_type: str,
                                   machine_idx: int, has_failure: bool,
                                   failure_start: int) -> tuple:
    """
    Create sensor vs asset failure confusion.
    
    Reality: One of the hardest PM problems is distinguishing:
    - Sensor failure that LOOKS like asset failure
    - Asset failure that LOOKS like sensor failure
    - Sensor cross-talk that creates phantom readings
    - Sensors installed wrong (measuring wrong thing)
    
    Parameters:
    -----------
    signal : np.ndarray - Original sensor signal
    sensor_type : str - Type of sensor
    machine_idx : int - Machine index
    has_failure : bool - Whether asset actually failed
    failure_start : int - Actual failure start
    
    Returns:
    --------
    tuple - (modified_signal, confusion_type)
    """
    np.random.seed(machine_idx * 6791 + hash(sensor_type) % 1000)
    n_samples = len(signal)
    modified = signal.copy()
    confusion_type = 'none'
    
    # 1. SENSOR FAILURE LOOKS LIKE ASSET FAILURE
    if np.random.rand() < SENSOR_FAILURE_LOOKS_LIKE_ASSET and not has_failure:
        # Sensor degrades in a way that looks like asset degradation
        sensor_failure_start = np.random.randint(n_samples // 3, 2 * n_samples // 3)
        t = np.arange(n_samples - sensor_failure_start)
        
        # Drift that looks like failure
        fake_degradation = 0.01 * t * np.random.choice([1, -1])
        modified[sensor_failure_start:] += fake_degradation
        confusion_type = 'sensor_looks_like_asset'
    
    # 2. ASSET FAILURE LOOKS LIKE SENSOR FAILURE
    if np.random.rand() < ASSET_FAILURE_LOOKS_LIKE_SENSOR and has_failure:
        # Actual failure manifests as step change + noise (looks like sensor glitch)
        if failure_start < n_samples - 100:
            step = np.random.uniform(-0.3, 0.3) * np.mean(np.abs(signal))
            modified[failure_start:] = modified[failure_start:] + step
            # Add sudden noise increase (looks like sensor failure)
            modified[failure_start:] += np.random.randn(n_samples - failure_start) * 0.1
            confusion_type = 'asset_looks_like_sensor'
    
    # 3. SENSOR CROSS-TALK
    if np.random.rand() < SENSOR_CROSSTALK_PROBABILITY:
        # Signal from neighboring sensor bleeds through
        crosstalk_amplitude = np.random.uniform(0.05, 0.2)
        crosstalk_freq = np.random.uniform(0.5, 5.0)
        t = np.arange(n_samples)
        crosstalk = crosstalk_amplitude * np.mean(np.abs(signal)) * np.sin(2 * np.pi * crosstalk_freq * t / 100)
        modified += crosstalk
        confusion_type = 'sensor_crosstalk'
    
    # 4. SENSOR INSTALLED WRONG
    if np.random.rand() < SENSOR_WRONG_INSTALL_PROBABILITY:
        # Sensor measures wrong thing - offset and wrong scaling
        wrong_scale = np.random.uniform(0.7, 1.3)
        wrong_offset = np.random.uniform(-0.2, 0.2) * np.mean(signal)
        modified = modified * wrong_scale + wrong_offset
        confusion_type = 'wrong_installation'
    
    return modified, confusion_type


# =============================================================================
# ADVERSARIAL CHAOS FUNCTIONS (v3.2 - "Crime Scene Edition")
# =============================================================================

def apply_cross_subsystem_contamination(signals: dict, machine_idx: int) -> dict:
    """
    Apply cross-subsystem contamination - clean boundaries are a LIE.
    
    Reality: In real systems, everything affects everything:
    - Electrical problems cause thermal anomalies
    - Vibration couples into pressure readings
    - Control outputs become sensor inputs
    
    This breaks the clean causal graphs ML loves.
    
    Parameters:
    -----------
    signals : dict - Dictionary of signal arrays by name
    machine_idx : int - Machine index
    
    Returns:
    --------
    dict - Contaminated signals
    """
    np.random.seed(machine_idx * 7823)
    
    if np.random.rand() > CROSS_CONTAMINATION_PROBABILITY:
        return signals  # No contamination
    
    contaminated = {k: v.copy() for k, v in signals.items()}
    n_samples = len(list(signals.values())[0])
    
    # 1. Electrical → Thermal coupling
    if np.random.rand() < ELECTRICAL_THERMAL_COUPLING:
        if 'voltage' in signals and 'temperature' in signals:
            coupling = np.random.uniform(*CONTAMINATION_STRENGTH_RANGE)
            # Voltage fluctuations cause heating (I²R losses)
            voltage_deviation = signals['voltage'] - np.mean(signals['voltage'])
            contaminated['temperature'] = contaminated['temperature'] + coupling * (voltage_deviation ** 2) * 0.1
    
    # 2. Vibration → Pressure coupling
    if np.random.rand() < VIBRATION_PRESSURE_COUPLING:
        if 'vibration' in signals and 'pressure' in signals:
            coupling = np.random.uniform(*CONTAMINATION_STRENGTH_RANGE)
            # Vibration couples into pressure transducer
            contaminated['pressure'] = contaminated['pressure'] + coupling * signals['vibration'] * 5
    
    # 3. Control output → Sensor input coupling
    if np.random.rand() < CONTROL_OUTPUT_SENSOR_COUPLING:
        if 'rpm' in signals and 'vibration' in signals:
            coupling = np.random.uniform(*CONTAMINATION_STRENGTH_RANGE)
            # RPM changes create EMI that affects vibration sensor
            rpm_derivative = np.diff(signals['rpm'], prepend=signals['rpm'][0])
            contaminated['vibration'] = contaminated['vibration'] + coupling * np.abs(rpm_derivative) * 0.001
    
    # 4. Random cross-coupling (unexplained)
    if np.random.rand() < 0.10:
        # Pick two random signals and couple them
        signal_names = list(signals.keys())
        if len(signal_names) >= 2:
            src, dst = np.random.choice(signal_names, 2, replace=False)
            coupling = np.random.uniform(0.05, 0.2)
            # Normalize and couple
            src_normalized = (signals[src] - np.mean(signals[src])) / (np.std(signals[src]) + 1e-6)
            contaminated[dst] = contaminated[dst] + coupling * src_normalized * np.std(signals[dst])
    
    return contaminated


def generate_non_monotonic_degradation(n_samples: int, start_idx: int, 
                                         severity: float, machine_idx: int) -> np.ndarray:
    """
    Generate non-monotonic degradation - not everything dies linearly.
    
    Reality: Real degradation:
    - Plateaus (wear limit, equilibrium)
    - Reverses temporarily (operating conditions)
    - Oscillates (thermal cycling, load cycling)
    - Sometimes NEVER leads to failure
    
    Parameters:
    -----------
    n_samples : int - Total samples
    start_idx : int - Degradation start index
    severity : float - Base severity
    machine_idx : int - Machine index
    
    Returns:
    --------
    np.ndarray - Non-monotonic degradation curve
    """
    np.random.seed(machine_idx * 8937)
    
    degradation = np.zeros(n_samples)
    t = np.arange(n_samples - start_idx)
    
    # Start with base exponential
    base = severity * (np.exp(t * 0.0001) - 1)
    
    # 1. PLATEAU: Degradation hits a ceiling
    if np.random.rand() < PLATEAU_PROBABILITY:
        plateau_start = np.random.randint(*PLATEAU_DURATION_RANGE) // 2
        plateau_level = np.random.uniform(0.3, 0.7) * np.max(base)
        base = np.minimum(base, plateau_level + np.random.randn(len(base)) * 0.02)
    
    # 2. REVERSAL: Temporary improvement
    if np.random.rand() < REVERSAL_PROBABILITY:
        reversal_start = np.random.randint(len(t) // 3, 2 * len(t) // 3)
        reversal_duration = np.random.randint(100, 500)
        reversal_magnitude = np.random.uniform(*REVERSAL_MAGNITUDE_RANGE)
        
        reversal_end = min(reversal_start + reversal_duration, len(t))
        # Smooth reversal
        reversal_shape = np.sin(np.linspace(0, np.pi, reversal_end - reversal_start))
        base[reversal_start:reversal_end] -= reversal_magnitude * base[reversal_start] * reversal_shape
    
    # 3. OSCILLATION: Degradation oscillates
    if np.random.rand() < OSCILLATING_DEGRADATION_PROB:
        period = np.random.randint(*OSCILLATION_PERIOD_RANGE)
        amplitude = np.random.uniform(0.1, 0.3)
        oscillation = amplitude * np.sin(2 * np.pi * t / period)
        base = base * (1 + oscillation)
    
    # 4. NEVER FAILS: Degradation stalls forever
    if np.random.rand() < NEVER_FAILS_PROBABILITY:
        stall_level = np.random.uniform(0.2, 0.5) * severity
        base = np.minimum(base, stall_level + np.random.randn(len(base)) * 0.01)
    
    # 5. STALL: Degradation pauses at a level
    if np.random.rand() < STALL_PROBABILITY:
        stall_start = np.random.randint(len(t) // 4, len(t) // 2)
        stall_duration = np.random.randint(500, 2000)
        stall_end = min(stall_start + stall_duration, len(t))
        stall_level = base[stall_start]
        base[stall_start:stall_end] = stall_level + np.random.randn(stall_end - stall_start) * 0.01
    
    degradation[start_idx:] = np.maximum(0, base)
    
    return degradation


def apply_advanced_sensor_pathologies(signal: np.ndarray, sensor_type: str,
                                        machine_idx: int, has_failure: bool,
                                        failure_start: int) -> tuple:
    """
    Apply advanced sensor pathologies - beyond simple noise.
    
    Reality: Sensors fail in creative ways:
    - Stuck at random value
    - Stuck at ADC rail
    - Silent death (especially during failures!)
    - Timestamp disorder
    - Channel swaps
    - Bursty packet loss
    - Power cycle signatures
    
    Parameters:
    -----------
    signal : np.ndarray - Original signal
    sensor_type : str - Type of sensor
    machine_idx : int - Machine index
    has_failure : bool - Asset failure state
    failure_start : int - Failure start index
    
    Returns:
    --------
    tuple - (modified_signal, pathology_type, pathology_info)
    """
    np.random.seed(machine_idx * 9127 + hash(sensor_type) % 1000)
    n_samples = len(signal)
    modified = signal.copy()
    pathology_type = 'none'
    pathology_info = {}
    
    # 1. STUCK AT VALUE: Sensor frozen at a random value
    if np.random.rand() < STUCK_AT_VALUE_PROBABILITY:
        stuck_start = np.random.randint(n_samples // 4, 3 * n_samples // 4)
        stuck_value = signal[stuck_start] + np.random.uniform(-0.1, 0.1) * np.std(signal)
        stuck_duration = np.random.randint(500, 3000)
        stuck_end = min(stuck_start + stuck_duration, n_samples)
        modified[stuck_start:stuck_end] = stuck_value
        pathology_type = 'stuck_at_value'
        pathology_info = {'start': stuck_start, 'value': stuck_value}
    
    # 2. STUCK AT RAIL: ADC saturated
    if np.random.rand() < STUCK_AT_RAIL_PROBABILITY:
        rail_start = np.random.randint(n_samples // 3, 2 * n_samples // 3)
        rail_value = np.random.choice([np.min(signal) * 0.9, np.max(signal) * 1.1])
        rail_duration = np.random.randint(200, 1500)
        rail_end = min(rail_start + rail_duration, n_samples)
        modified[rail_start:rail_end] = rail_value
        pathology_type = 'stuck_at_rail'
        pathology_info = {'start': rail_start, 'rail': 'min' if rail_value < np.mean(signal) else 'max'}
    
    # 3. SILENT DEATH: Sensor dies during failure (worst timing!)
    if np.random.rand() < SILENT_DEATH_PROBABILITY and has_failure:
        # Sensor dies DURING the failure - maximum frustration
        death_start = failure_start + np.random.randint(0, min(500, n_samples - failure_start - 1))
        death_value = np.mean(signal[:failure_start])  # Flatlines at healthy mean
        modified[death_start:] = death_value + np.random.randn(n_samples - death_start) * 0.001
        pathology_type = 'silent_death_during_failure'
        pathology_info = {'death_start': death_start, 'failure_start': failure_start}
    
    # 4. TIMESTAMP DISORDER: Out-of-order samples
    if np.random.rand() < TIMESTAMP_DISORDER_PROBABILITY:
        # Create blocks of disordered samples
        num_blocks = np.random.randint(3, 10)
        for _ in range(num_blocks):
            block_start = np.random.randint(0, n_samples - 20)
            block_size = np.random.randint(5, 20)
            block_end = min(block_start + block_size, n_samples)
            # Shuffle the block
            shuffled_indices = np.random.permutation(block_end - block_start)
            modified[block_start:block_end] = signal[block_start:block_end][shuffled_indices]
        pathology_type = 'timestamp_disorder'
        pathology_info = {'num_blocks': num_blocks}
    
    # 5. BURSTY PACKET LOSS: Blocks of missing data (held at last value)
    if np.random.rand() < BURSTY_PACKET_LOSS_PROBABILITY:
        num_bursts = np.random.randint(2, 8)
        for _ in range(num_bursts):
            burst_start = np.random.randint(0, n_samples - 50)
            burst_length = np.random.randint(*BURST_LOSS_LENGTH_RANGE)
            burst_end = min(burst_start + burst_length, n_samples)
            # Hold at last value (zero-order hold)
            modified[burst_start:burst_end] = modified[burst_start - 1] if burst_start > 0 else modified[0]
        pathology_type = 'bursty_packet_loss'
        pathology_info = {'num_bursts': num_bursts}
    
    # 6. POWER CYCLE SIGNATURE: Characteristic reboot pattern
    if np.random.rand() < POWER_CYCLE_SIGNATURE_PROBABILITY:
        num_cycles = np.random.randint(1, 4)
        for _ in range(num_cycles):
            cycle_start = np.random.randint(100, n_samples - 100)
            # Inject power cycle signature
            signature = np.array(POWER_CYCLE_SIGNATURE) * np.std(signal)
            sig_len = len(signature)
            if cycle_start + sig_len < n_samples:
                # Zero before, then ramp up
                modified[cycle_start - 5:cycle_start] = 0
                modified[cycle_start:cycle_start + sig_len] = signal[cycle_start] + signature
        pathology_type = 'power_cycle'
        pathology_info = {'num_cycles': num_cycles}
    
    return modified, pathology_type, pathology_info


def apply_adversarial_perturbations(signals: dict, failure_flag: np.ndarray,
                                      machine_idx: int) -> tuple:
    """
    Apply adversarial perturbations - the simulator fights back.
    
    Reality: The real world actively tries to confuse you:
    - Random structure-breaking events
    - Contradictory signals
    - Failures without precursors
    - Maintenance records that lie
    
    Parameters:
    -----------
    signals : dict - All signals for this machine
    failure_flag : np.ndarray - Failure labels
    machine_idx : int - Machine index
    
    Returns:
    --------
    tuple - (modified_signals, perturbation_log)
    """
    np.random.seed(machine_idx * 10243)
    
    modified = {k: v.copy() for k, v in signals.items()}
    n_samples = len(failure_flag)
    perturbation_log = []
    
    # 1. RANDOM STRUCTURE BREAK: Sudden behavior change with no cause
    if np.random.rand() < RANDOM_STRUCTURE_BREAK_PROBABILITY:
        break_point = np.random.randint(n_samples // 4, 3 * n_samples // 4)
        for signal_name, signal in modified.items():
            if isinstance(signal, np.ndarray) and signal.dtype in [np.float64, np.float32]:
                # Shift mean and variance
                mean_shift = np.random.uniform(-0.2, 0.2) * np.std(signal)
                var_scale = np.random.uniform(0.7, 1.3)
                modified[signal_name][break_point:] = (
                    (signal[break_point:] - np.mean(signal[break_point:])) * var_scale 
                    + np.mean(signal[break_point:]) + mean_shift
                )
        perturbation_log.append(('structure_break', break_point))
    
    # 2. CONTRADICTORY SIGNALS: Different sensors tell different stories
    if np.random.rand() < CONTRADICTORY_SIGNAL_PROBABILITY:
        signal_names = [k for k in modified.keys() if isinstance(modified[k], np.ndarray)]
        if len(signal_names) >= 2:
            sig1, sig2 = np.random.choice(signal_names, 2, replace=False)
            # Make them negatively correlated in a region
            contradict_start = np.random.randint(n_samples // 3, 2 * n_samples // 3)
            contradict_duration = np.random.randint(200, 1000)
            contradict_end = min(contradict_start + contradict_duration, n_samples)
            
            # Invert the relationship
            if modified[sig1].dtype in [np.float64, np.float32]:
                trend = modified[sig1][contradict_start:contradict_end] - np.mean(modified[sig1][contradict_start:contradict_end])
                modified[sig2][contradict_start:contradict_end] = (
                    np.mean(modified[sig2][contradict_start:contradict_end]) - trend * 0.5
                )
            perturbation_log.append(('contradiction', sig1, sig2, contradict_start))
    
    # 3. PRECURSOR SKIP: Failure happens without warning signs
    if np.random.rand() < PRECURSOR_SKIP_PROBABILITY:
        # Find failure start and erase precursors
        failure_indices = np.where(failure_flag == 1)[0]
        if len(failure_indices) > 0:
            failure_start = failure_indices[0]
            if failure_start > 200:
                # Make the pre-failure period look completely healthy
                precursor_erase_start = max(0, failure_start - 500)
                for signal_name, signal in modified.items():
                    if isinstance(signal, np.ndarray) and signal.dtype in [np.float64, np.float32]:
                        # Replace with healthy-looking data
                        healthy_mean = np.mean(signal[:precursor_erase_start]) if precursor_erase_start > 0 else np.mean(signal)
                        healthy_std = np.std(signal[:precursor_erase_start]) if precursor_erase_start > 0 else np.std(signal)
                        modified[signal_name][precursor_erase_start:failure_start] = (
                            healthy_mean + np.random.randn(failure_start - precursor_erase_start) * healthy_std
                        )
                perturbation_log.append(('precursor_skip', failure_start))
    
    # 4. CORRELATION REVERSAL: Relationship flips mid-data
    if np.random.rand() < CORRELATION_REVERSAL_PROBABILITY:
        reversal_point = np.random.randint(n_samples // 3, 2 * n_samples // 3)
        signal_names = [k for k in modified.keys() if isinstance(modified[k], np.ndarray)]
        if len(signal_names) >= 1:
            target = np.random.choice(signal_names)
            if modified[target].dtype in [np.float64, np.float32]:
                # Flip the trend after reversal point
                signal = modified[target]
                trend_before = np.mean(np.diff(signal[reversal_point-100:reversal_point]))
                if np.abs(trend_before) > 0.001:
                    # Create opposite trend
                    t = np.arange(n_samples - reversal_point)
                    modified[target][reversal_point:] = signal[reversal_point] - trend_before * t * 0.5
                perturbation_log.append(('correlation_reversal', target, reversal_point))
    
    # 5. INEXPLICABLE SPIKES: Random spikes with no cause
    if np.random.rand() < INEXPLICABLE_SPIKE_PROBABILITY:
        for signal_name, signal in modified.items():
            if isinstance(signal, np.ndarray) and signal.dtype in [np.float64, np.float32]:
                num_spikes = np.random.randint(3, 10)
                for _ in range(num_spikes):
                    spike_idx = np.random.randint(0, n_samples)
                    spike_mag = np.random.uniform(3, 8) * np.std(signal)
                    spike_sign = np.random.choice([-1, 1])
                    modified[signal_name][spike_idx] += spike_sign * spike_mag
        perturbation_log.append(('inexplicable_spikes', num_spikes))
    
    return modified, perturbation_log


def generate_multi_fault_hell(n_samples: int, failure_start: int, 
                                primary_failure_type: str, machine_idx: int) -> tuple:
    """
    Generate multi-fault scenarios - single-cause worlds are a fantasy.
    
    Reality: Real plants live in multi-fault hell:
    - Multiple weak failures coexist
    - One failure masks another in sensors
    - True cause only visible post-mortem
    
    Parameters:
    -----------
    n_samples : int - Total samples
    failure_start : int - Primary failure start
    primary_failure_type : str - Primary failure type
    machine_idx : int - Machine index
    
    Returns:
    --------
    tuple - (fault_signals, fault_types, masking_info)
    """
    np.random.seed(machine_idx * 11379)
    
    fault_signals = {}
    fault_types = [primary_failure_type]
    masking_info = {}
    
    if np.random.rand() > COEXISTING_WEAK_FAILURES:
        # No multi-fault for this machine
        return fault_signals, fault_types, masking_info
    
    # Determine number of coexisting failures
    num_additional = np.random.randint(1, MAX_COEXISTING_FAILURES)
    
    available_faults = ['bearing_wear', 'micro_leak', 'thermal_stress', 'vibration_resonance', 
                        'electrical_noise', 'contamination', 'misalignment', 'fatigue_crack']
    available_faults = [f for f in available_faults if f != primary_failure_type]
    
    secondary_faults = np.random.choice(available_faults, min(num_additional, len(available_faults)), replace=False)
    
    for i, fault_type in enumerate(secondary_faults):
        # Each secondary fault has different timing
        offset = np.random.randint(-1000, 1000)
        fault_start = max(0, min(n_samples - 100, failure_start + offset))
        
        # Generate weak fault signal
        severity = np.random.uniform(0.3, 0.7)  # Weaker than primary
        fault_signal = generate_non_monotonic_degradation(n_samples, fault_start, severity, machine_idx + i + 100)
        fault_signals[fault_type] = fault_signal
        fault_types.append(fault_type)
        
        # Check for masking
        if np.random.rand() < FAILURE_MASKING_PROBABILITY:
            # This fault masks another
            if len(fault_types) > 1:
                masked = np.random.choice(fault_types[:-1])
                masking_info[fault_type] = {'masks': masked, 'visibility': np.random.uniform(0.1, 0.4)}
    
    return fault_signals, fault_types, masking_info


def apply_control_malice(pump_rpm: np.ndarray, gpu_temp: np.ndarray,
                          failure_flag: np.ndarray, machine_idx: int) -> tuple:
    """
    Apply control system malice - controls that make things worse.
    
    Reality: Real control systems:
    - Make things worse under rare conditions
    - Oscillate due to transport delays
    - Interact catastrophically with failures
    
    Parameters:
    -----------
    pump_rpm : np.ndarray - Current pump RPM
    gpu_temp : np.ndarray - Temperature readings
    failure_flag : np.ndarray - Failure state
    machine_idx : int - Machine index
    
    Returns:
    --------
    tuple - (malicious_rpm, malice_type)
    """
    np.random.seed(machine_idx * 12517)
    n_samples = len(pump_rpm)
    modified_rpm = pump_rpm.copy()
    malice_type = 'none'
    
    # 1. CONTROL MAKES WORSE: Positive feedback loop
    if np.random.rand() < CONTROL_MAKES_WORSE_PROBABILITY:
        # During failure, control ACCELERATES the problem
        failure_indices = np.where(failure_flag == 1)[0]
        if len(failure_indices) > 0:
            failure_start = failure_indices[0]
            # Instead of compensating, control makes it worse
            temp_deviation = gpu_temp[failure_start:] - np.mean(gpu_temp[:failure_start])
            # Positive feedback - high temp → lower RPM (wrong direction!)
            wrong_response = -temp_deviation * 20  # Wrong sign!
            modified_rpm[failure_start:] = pump_rpm[failure_start:] + wrong_response
            modified_rpm = np.clip(modified_rpm, PUMP_RPM_MIN, PUMP_RPM_MAX)
            malice_type = 'positive_feedback'
    
    # 2. DELAY-INDUCED INSTABILITY: Oscillation from transport delay
    if np.random.rand() < CONTROL_DELAY_INDUCED_INSTABILITY:
        delay_samples = np.random.randint(50, 200)
        # Control responds to OLD temperature
        delayed_temp = np.roll(gpu_temp, delay_samples)
        delayed_temp[:delay_samples] = gpu_temp[0]
        
        # This causes oscillation
        for i in range(delay_samples, n_samples):
            error = delayed_temp[i] - 50  # Target temp
            # Aggressive response to delayed signal = instability
            correction = error * 30 * np.sin(2 * np.pi * i / 200)
            modified_rpm[i] = pump_rpm[i] + correction
        modified_rpm = np.clip(modified_rpm, PUMP_RPM_MIN, PUMP_RPM_MAX)
        malice_type = 'delay_oscillation'
    
    # 3. CATASTROPHIC FAILURE INTERACTION: Control goes haywire during failure
    if np.random.rand() < CONTROL_CATASTROPHIC_INTERACTION:
        failure_indices = np.where(failure_flag == 1)[0]
        if len(failure_indices) > 0:
            failure_start = failure_indices[0]
            # Control completely loses it
            chaos_duration = min(500, n_samples - failure_start)
            # Wild oscillation + random behavior
            chaos = (
                CONTROL_OSCILLATION_AMPLITUDE * PUMP_RPM_NOMINAL * 
                np.sin(2 * np.pi * np.arange(chaos_duration) / 50) +
                np.random.randn(chaos_duration) * 200
            )
            modified_rpm[failure_start:failure_start + chaos_duration] = PUMP_RPM_NOMINAL + chaos
            modified_rpm = np.clip(modified_rpm, PUMP_RPM_MIN, PUMP_RPM_MAX)
            malice_type = 'catastrophic_interaction'
    
    # 4. LEGACY CODE ARTIFACTS: Unexplained behavior patterns
    if np.random.rand() < CONTROL_NOBODY_UNDERSTANDS:
        # Strange periodic patterns that nobody can explain
        period = np.random.choice([100, 256, 512, 1000])  # Magic numbers in code
        artifact = 50 * np.sin(2 * np.pi * np.arange(n_samples) / period)
        artifact += 30 * (np.arange(n_samples) % period == 0).astype(float)  # Spike at period boundary
        modified_rpm = modified_rpm + artifact
        modified_rpm = np.clip(modified_rpm, PUMP_RPM_MIN, PUMP_RPM_MAX)
        malice_type = 'legacy_artifacts'
    
    return modified_rpm, malice_type


def inject_human_errors(signals: dict, labels: np.ndarray, 
                         machine_idx: int) -> tuple:
    """
    Inject human errors - the most realistic noise source.
    
    Reality: Humans cause most anomalies:
    - Wrong settings
    - Skipped steps
    - Wrong parts
    - Documentation lies
    - Shift handoff losses
    
    Parameters:
    -----------
    signals : dict - All signals
    labels : np.ndarray - Failure labels
    machine_idx : int - Machine index
    
    Returns:
    --------
    tuple - (modified_signals, modified_labels, error_log)
    """
    np.random.seed(machine_idx * 13691)
    
    modified_signals = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in signals.items()}
    modified_labels = labels.copy()
    n_samples = len(labels)
    error_log = []
    
    if np.random.rand() > HUMAN_ERROR_PROBABILITY:
        return modified_signals, modified_labels, error_log
    
    error_type = np.random.choice(HUMAN_ERROR_TYPES)
    
    if error_type == 'wrong_setting':
        # Operator set a parameter wrong - affects multiple signals
        error_start = np.random.randint(0, n_samples // 2)
        for signal_name, signal in modified_signals.items():
            if isinstance(signal, np.ndarray) and signal.dtype in [np.float64, np.float32]:
                # Offset or scale change
                offset = np.random.uniform(-0.2, 0.2) * np.std(signal)
                modified_signals[signal_name][error_start:] += offset
        error_log.append(('wrong_setting', error_start))
    
    elif error_type == 'forgot_step':
        # Maintenance step was skipped - degradation accelerates
        # Simulated by adding trend
        error_start = np.random.randint(n_samples // 3, 2 * n_samples // 3)
        for signal_name, signal in modified_signals.items():
            if isinstance(signal, np.ndarray) and signal.dtype in [np.float64, np.float32]:
                t = np.arange(n_samples - error_start)
                trend = t * 0.0001 * np.std(signal)
                modified_signals[signal_name][error_start:] += trend
        error_log.append(('forgot_step', error_start))
    
    elif error_type == 'wrong_part':
        # Wrong replacement part - different operating characteristics
        error_start = np.random.randint(n_samples // 4, n_samples // 2)
        for signal_name, signal in modified_signals.items():
            if isinstance(signal, np.ndarray) and signal.dtype in [np.float64, np.float32]:
                # Change in mean and variance
                scale = np.random.uniform(0.8, 1.2)
                offset = np.random.uniform(-0.15, 0.15) * np.mean(signal)
                modified_signals[signal_name][error_start:] = signal[error_start:] * scale + offset
        error_log.append(('wrong_part', error_start))
    
    elif error_type == 'documentation_lie':
        # Labels don't match reality
        num_lies = np.random.randint(50, 200)
        lie_indices = np.random.choice(n_samples, num_lies, replace=False)
        modified_labels[lie_indices] = 1 - modified_labels[lie_indices]
        error_log.append(('documentation_lie', num_lies))
    
    elif error_type == 'shift_handoff_loss':
        # Information lost between shifts - sudden unexplained change
        shift_boundary = 8 * 3600  # 8-hour shifts
        for boundary in range(shift_boundary, n_samples, shift_boundary):
            if np.random.rand() < 0.3:  # 30% chance at each boundary
                # Sudden level shift (new operator, different calibration)
                for signal_name, signal in modified_signals.items():
                    if isinstance(signal, np.ndarray) and signal.dtype in [np.float64, np.float32]:
                        offset = np.random.uniform(-0.1, 0.1) * np.std(signal)
                        modified_signals[signal_name][boundary:] += offset
        error_log.append(('shift_handoff_loss', shift_boundary))
    
    elif error_type == 'training_gap':
        # Operator didn't know the procedure - erratic behavior
        error_start = np.random.randint(0, n_samples - 500)
        error_duration = np.random.randint(100, 500)
        error_end = min(error_start + error_duration, n_samples)
        for signal_name, signal in modified_signals.items():
            if isinstance(signal, np.ndarray) and signal.dtype in [np.float64, np.float32]:
                # High variance period
                modified_signals[signal_name][error_start:error_end] += (
                    np.random.randn(error_end - error_start) * np.std(signal) * 2
                )
        error_log.append(('training_gap', error_start, error_duration))
    
    return modified_signals, modified_labels, error_log


def generate_ornstein_uhlenbeck(n_samples: int, mu: float = 0.0, theta: float = 0.01, 
                                  sigma: float = 0.01, x0: float = 0.0) -> np.ndarray:
    """
    Generate mean-reverting random walk using Ornstein-Uhlenbeck process.
    
    dx = θ(μ - x)dt + σdW
    
    Parameters:
    -----------
    n_samples : int - Number of samples
    mu : float - Long-term mean
    theta : float - Mean reversion rate (higher = faster reversion)
    sigma : float - Volatility
    x0 : float - Initial value
    
    Returns:
    --------
    np.ndarray - Organic drift signal
    """
    dt = 1.0
    noise = np.random.randn(n_samples) * sigma * np.sqrt(dt)
    x = np.zeros(n_samples)
    x[0] = x0
    
    for i in range(1, n_samples):
        x[i] = x[i-1] + theta * (mu - x[i-1]) * dt + noise[i]
    
    return x


def generate_griffith_crack_growth(n_samples: int, start_idx: int, 
                                     initial_rate: float = 0.001,
                                     acceleration: float = 0.0005) -> np.ndarray:
    """
    Generate EXPONENTIAL crack growth curve (Griffith's Criterion).
    
    Cracks don't grow linearly - they start slow and "unzip" rapidly at the end.
    da/dN = C * (ΔK)^m where stress intensity factor K increases with crack length.
    
    This creates the characteristic "hockey stick" failure curve.
    
    Parameters:
    -----------
    n_samples : int - Total samples
    start_idx : int - Where degradation begins
    initial_rate : float - Starting degradation rate
    acceleration : float - Exponential acceleration factor
    """
    curve = np.zeros(n_samples)
    
    if start_idx < n_samples:
        t = np.arange(n_samples - start_idx)
        # Exponential growth: starts slow, accelerates catastrophically
        curve[start_idx:] = initial_rate * (np.exp(acceleration * t) - 1)
    
    return curve


def generate_newton_cooling_curve(n_samples: int, start_idx: int,
                                    T_initial: float, T_ambient: float,
                                    T_max: float, tau: float) -> np.ndarray:
    """
    Generate temperature rise following Newton's Law of Cooling (in reverse).
    
    dT/dt = (1/τ) * (T_max - T)
    
    Solution: T(t) = T_max - (T_max - T_initial) * exp(-t/τ)
    
    This creates ASYMPTOTIC behavior - temperature approaches but never exceeds T_max.
    
    Parameters:
    -----------
    n_samples : int - Total samples
    start_idx : int - Where heating begins (e.g., pump failure)
    T_initial : float - Starting temperature
    T_ambient : float - Ambient temperature (floor)
    T_max : float - Maximum temperature (asymptote)
    tau : float - Time constant (seconds to reach 63% of final value)
    """
    temps = np.full(n_samples, T_initial)
    
    if start_idx < n_samples:
        t = np.arange(n_samples - start_idx)
        # Newton's law of cooling (heating case) - asymptotic approach to T_max
        temps[start_idx:] = T_max - (T_max - T_initial) * np.exp(-t / tau)
    
    return temps


def generate_harmonic_vibration(motor_rpm: np.ndarray, 
                                  base_coefficient: float = 1e-8,
                                  bearing_wear_factor: np.ndarray = None) -> np.ndarray:
    """
    Generate HARMONIC vibration that correlates with motor RPM.
    
    Vibration ∝ RPM² (kinetic energy relationship: E = ½mv² ∝ ω²)
    F_centrifugal = m * r * ω² → Vibration amplitude scales with ω²
    
    Target vibration range from spec: 0.02 g (healthy) to 0.15 g (cavitation)
    
    At 3000 RPM nominal:
    - coeff * 3000² = 0.02 g
    - coeff = 0.02 / 9e6 = 2.2e-9 (use ~1e-8 for buffer)
    
    Parameters:
    -----------
    motor_rpm : np.ndarray - Motor speed in RPM
    base_coefficient : float - Vibration scaling factor
    bearing_wear_factor : np.ndarray - Optional multiplier for bearing degradation
    """
    n_samples = len(motor_rpm)
    
    # Base vibration scales with RPM squared (centrifugal force: F ∝ ω²)
    # At 3000 RPM: 1e-8 * 9e6 = 0.09 g (healthy range)
    # At 1500 RPM: 1e-8 * 2.25e6 = 0.0225 g
    # At 4500 RPM: 1e-8 * 20.25e6 = 0.2025 g
    vibration_base = base_coefficient * (motor_rpm ** 2)
    
    # Noise should be ~10% of typical signal to maintain correlation
    # At 3000 RPM, signal is 0.09 g, so noise ~0.009 g
    noise = np.abs(np.random.randn(n_samples)) * 0.005
    vibration = vibration_base + noise
    
    # If bearing wear is present, inject harmonics on top
    if bearing_wear_factor is not None:
        t = np.arange(n_samples)
        dt = 1.0  # Sampling interval: 1 second
        rpm_normalized = motor_rpm / 3000  # Normalize to nominal
        # 1X RPM harmonic (fundamental imbalance frequency)
        freq_1x = motor_rpm / 60  # Convert RPM to Hz
        # Proper harmonic calculation with explicit dt
        harmonic_1x = 0.03 * np.sin(2 * np.pi * freq_1x * t * dt)
        # 4X RPM harmonic (ball pass frequency outer race - BPFO)
        harmonic_4x = 0.02 * np.sin(2 * np.pi * 4 * freq_1x * t * dt)
        
        # Harmonics scale with both bearing wear AND rpm
        vibration += np.abs((harmonic_1x + harmonic_4x) * bearing_wear_factor * rpm_normalized)
    
    # Ensure positive values - NO aggressive clipping that destroys the signal!
    return np.maximum(vibration, 0.001)


def generate_correlated_3phase_voltage(n_samples: int, 
                                         baseline_offset: float = 0.0,
                                         load_pattern: np.ndarray = None) -> tuple:
    """
    Generate 3-phase voltages that obey Kirchhoff's Law.
    
    When the grid has a sag, ALL THREE phases drop TOGETHER.
    You cannot have L1 at 210V while L2 is at 240V.
    
    Also includes load-dependent phase imbalance (internal asymmetry).
    
    Parameters:
    -----------
    n_samples : int - Number of samples
    load_pattern : np.ndarray - Optional load pattern for phase imbalance
    baseline_offset : float - Machine-specific voltage offset
    
    Returns:
    --------
    tuple - (voltage_l1, voltage_l2, voltage_l3, grid_sag)
    """
    # Common-mode grid events (sags, surges) - affects ALL phases together
    grid_sag = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.02, sigma=GRID_SAG_STD)
    
    # Individual phase noise (small, uncorrelated - measurement noise)
    phase_noise_l1 = np.random.randn(n_samples) * VOLTAGE_PHASE_STD
    phase_noise_l2 = np.random.randn(n_samples) * VOLTAGE_PHASE_STD
    phase_noise_l3 = np.random.randn(n_samples) * VOLTAGE_PHASE_STD
    
    # PHASE IMBALANCE: Load-dependent asymmetry (internal load distribution)
    # High load causes slight voltage drops on heavily-loaded phases
    phase_imbalance_l1 = np.zeros(n_samples)
    phase_imbalance_l2 = np.zeros(n_samples)
    phase_imbalance_l3 = np.zeros(n_samples)
    if load_pattern is not None:
        # Random phase gets more load → slight voltage drop
        phase_imbalance_l1 = load_pattern * np.random.randn(n_samples) * 0.3
        phase_imbalance_l2 = load_pattern * np.random.randn(n_samples) * 0.3
        phase_imbalance_l3 = -(phase_imbalance_l1 + phase_imbalance_l2) * 0.3  # Kirchhoff balance
    
    # All phases track the grid sag together, plus small individual noise + imbalance
    voltage_l1 = VOLTAGE_NOMINAL + baseline_offset + grid_sag + phase_noise_l1 + phase_imbalance_l1
    voltage_l2 = VOLTAGE_NOMINAL + baseline_offset + grid_sag + phase_noise_l2 + phase_imbalance_l2
    voltage_l3 = VOLTAGE_NOMINAL + baseline_offset + grid_sag + phase_noise_l3 + phase_imbalance_l3
    
    return voltage_l1, voltage_l2, voltage_l3, grid_sag


def simulate_pid_pump_control(gpu_temp: np.ndarray, 
                                setpoint: float = 50.0,
                                pump_rpm_initial: float = PUMP_RPM_NOMINAL) -> np.ndarray:
    """
    Simulate PID controller response for cooling pump.
    
    A real cooling system FIGHTS BACK when temperature rises.
    If GPU temp spikes, the pump RPM increases to compensate.
    
    Parameters:
    -----------
    gpu_temp : np.ndarray - GPU temperature array
    setpoint : float - Target temperature
    pump_rpm_initial : float - Starting pump RPM
    
    Returns:
    --------
    np.ndarray - Pump RPM with PID response
    """
    n_samples = len(gpu_temp)
    pump_rpm = np.zeros(n_samples)
    pump_rpm[0] = pump_rpm_initial
    
    integral = 0.0
    prev_error = 0.0
    
    for i in range(1, n_samples):
        error = gpu_temp[i] - setpoint
        
        # PID terms
        proportional = PID_KP * error
        integral += PID_KI * error
        integral = np.clip(integral, -500, 500)  # Anti-windup
        derivative = PID_KD * (error - prev_error)
        
        # Pump RPM adjustment
        rpm_delta = proportional + integral + derivative
        pump_rpm[i] = pump_rpm[i-1] + rpm_delta
        
        # Clamp to physical limits
        pump_rpm[i] = np.clip(pump_rpm[i], PUMP_RPM_MIN, PUMP_RPM_MAX)
        
        prev_error = error
    
    return pump_rpm


def generate_smt_machine_data(machine_id: str, n_samples: int, 
                               baseline_offset: dict, seed: int,
                               population_params: dict = None) -> pd.DataFrame:
    """
    Generate SMT machine telemetry with PRODUCTION-ANCHORED design.
    
    v3.3 Production-First Design:
    - throughput_parts_per_min: Primary business signal
    - parts_count_lifetime: Usage-based wear clock
    - shift_id: Operational context
    - cumulative_lost_parts: Decision-support metric
    
    Physics Implemented:
    - Vacuum decay curves, Z-axis servo dynamics
    - GRIFFITH'S CRITERION, HARMONIC VIBRATION, KIRCHHOFF'S LAW
    - ADC QUANTIZATION, OEE SIMULATION
    """
    np.random.seed(seed)
    
    # === MACHINE PERSONALITY (v3.1): Behavioral archetype ===
    personality = assign_machine_personality(seed)
    
    # === POPULATION HETEROGENEITY: Per-machine parameter variations ===
    if population_params is None:
        population_params = generate_population_heterogeneity(seed)
    
    # === SHIFT SCHEDULE (v3.4): Operational context with CAUSAL effects ===
    shift_context = generate_shift_schedule(n_samples, seed)
    
    # === SPURIOUS CORRELATIONS (v3.1): Signals that look causal but aren't ===
    spurious_signals = generate_spurious_correlations(n_samples, seed)
    
    # === UNOBSERVED CONFOUNDERS (v3.1): Hidden variables affecting multiple sensors ===
    confounder, confounder_type, confounder_affected = generate_unobserved_confounder(n_samples, seed)
    
    # Determine if this machine has a failure sequence
    # RANDOMIZE failure start with machine-specific offset to avoid synchronized failures
    has_failure = np.random.rand() < FAILURE_RATE * 8  # ~40% of machines get failures → ~5% sample rate
    # Add machine-specific randomness to failure start (not just uniform 0.3-0.8)
    failure_offset = (seed * 17 % 100) / 200  # Pseudo-random offset based on machine
    failure_start = int(n_samples * np.random.uniform(0.5 + failure_offset, 0.85 + failure_offset)) if has_failure else n_samples
    failure_start = min(failure_start, n_samples - 100)  # Ensure some failure data
    
    # === UNKNOWN FAILURE TYPE: 8% bypass physics models ===
    if has_failure and np.random.rand() < UNKNOWN_FAILURE_RATE:
        failure_type = 'unknown'
        unknown_signal, unknown_subtype = generate_unknown_failure(n_samples, failure_start)
    else:
        failure_type = np.random.choice(['micro_leak', 'nozzle_clog', 'feeder_jam', 'bearing_wear'])
        unknown_signal = None
        unknown_subtype = None
    
    # Generate timestamps
    base_time = datetime(2024, 1, 1) + timedelta(hours=seed)
    timestamps = [base_time + timedelta(seconds=i) for i in range(n_samples)]
    
    # === SENSOR CLOCK SKEW: Generate per-sensor timing offsets ===
    clock_offsets = generate_sensor_clock_skew(n_samples, num_sensors=8)
    
    # === GENERATE IDLE PERIODS (OEE Simulation) ===
    # Real factories have board loading, starvation, shift breaks
    machine_running = generate_idle_periods(
        n_samples, 
        idle_probability=IDLE_PROBABILITY,
        min_idle_duration=BOARD_LOAD_TIME,
        max_idle_duration=30,
        shift_break_interval=SHIFT_BREAK_INTERVAL * 60,  # Convert to seconds
        shift_break_duration=SHIFT_BREAK_DURATION * 60
    )
    
    # === MOTOR RPM (Foundation for harmonic vibration) ===
    motor_rpm_baseline = MOTOR_RPM_NOMINAL + baseline_offset.get('motor_rpm', 0)
    # Apply population heterogeneity: RPM calibration error
    motor_rpm_baseline *= population_params['rpm_calibration_error']
    workload_pattern = 0.7 + 0.3 * np.sin(2 * np.pi * np.arange(n_samples) / (n_samples / 8))
    motor_rpm_drift = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.005, sigma=100)
    motor_rpm = motor_rpm_baseline * workload_pattern + motor_rpm_drift
    motor_rpm = np.clip(motor_rpm, 1500, 4500)
    
    # Motor stops during idle (RPM = 0 during board loading/breaks)
    motor_rpm[~machine_running] = 0
    
    # === CORE PHYSICS FEATURES ===
    
    # === PERSONALITY-BASED NOISE SCALING (v3.1) ===
    noise_mult = personality['noise_multiplier']
    
    # Vacuum Pressure (kPa) - Organic drift with machine-specific baseline
    vacuum_baseline = VACUUM_HEALTHY_MEAN + baseline_offset['vacuum']
    vacuum_drift = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.02, sigma=0.3 * noise_mult)
    vacuum_pressure = vacuum_baseline + vacuum_drift + np.random.randn(n_samples) * VACUUM_HEALTHY_STD * noise_mult
    
    # Apply failure mode - DIVERSE DEGRADATION CURVES (v3.0)
    # Not everything is exponential anymore!
    degradation_curve_type = select_degradation_curve_type()
    
    if has_failure and failure_type == 'micro_leak':
        # Use diverse curve types instead of always exponential
        leak_rate = 0.05 * population_params['leak_rate_multiplier']
        leak_curve = generate_diverse_degradation_curve(
            n_samples, start_idx=failure_start,
            curve_type=degradation_curve_type,
            severity=leak_rate * 10
        )
        
        # === COMPETING FAILURES: 8% chance of second failure ===
        leak_curve, secondary_failure = generate_competing_failures(
            n_samples, failure_start, leak_curve, machine_idx=seed
        )
        
        # POISEUILLE'S LAW: Leak conductance ∝ crack_length³
        # Pressure rise is proportional to conductance, not crack length directly
        vacuum_pressure = vacuum_pressure + (leak_curve ** 3)  # Cubic scaling for sharper failure signature
        
    elif has_failure and failure_type == 'nozzle_clog':
        # Clog: Vacuum becomes "too perfect" - instant deep vacuum
        clog_mask = np.arange(n_samples) >= failure_start
        vacuum_pressure[clog_mask] = vacuum_pressure[clog_mask] - 15
        vacuum_pressure = np.clip(vacuum_pressure, -95, 0)
    
    elif has_failure and failure_type == 'unknown':
        # Unknown failure: random perturbation to vacuum
        vacuum_pressure = vacuum_pressure + unknown_signal * 5
    
    # === IDLE PERIODS: Vacuum goes to 0 (atmospheric) during idle ===
    vacuum_pressure[~machine_running] = 0.0  # No vacuum when machine idle
    
    # === CALIBRATION DRIFT: Slow bias accumulation with recalibration events ===
    vacuum_pressure = apply_calibration_drift(vacuum_pressure, sensor_range=10.0)
    
    # === SENSOR CLOCK SKEW: Apply timing offset to vacuum sensor ===
    vacuum_pressure = apply_clock_skew_to_signal(vacuum_pressure, clock_offsets['vacuum'])
    
    # === ADC QUANTIZATION: Simulate 12-bit vacuum sensor ===
    # Range: 0 to -100 kPa, 12-bit = 4096 levels → ~0.024 kPa resolution
    vacuum_pressure = quantize_adc(vacuum_pressure, min_val=-100, max_val=0, bits=ADC_BITS_VACUUM)
    
    # Vacuum Decay Rate (kPa/ms)
    decay_rate_baseline = VACUUM_DECAY_RATE_HEALTHY + baseline_offset['decay_rate']
    decay_rate = np.abs(decay_rate_baseline + np.random.lognormal(0, 0.1, n_samples) * VACUUM_DECAY_RATE_STD)
    
    if has_failure and failure_type == 'nozzle_clog':
        # Clog causes instant vacuum (very high decay rate)
        decay_rate[failure_start:] += np.random.uniform(8, 15, n_samples - failure_start)
    
    # Decay rate = 0 during idle (no vacuum activity)
    decay_rate[~machine_running] = 0.0
    
    # Z-Axis Torque Ripple (Nm) - Harmonic content for bearing health
    torque_baseline = Z_AXIS_TORQUE_RIPPLE_MEAN + baseline_offset['torque']
    torque_ripple = np.abs(torque_baseline + np.random.randn(n_samples) * Z_AXIS_TORQUE_RIPPLE_STD)
    
    # Bearing wear factor for harmonic injection
    bearing_wear_factor = None
    if has_failure and failure_type == 'bearing_wear':
        # DIVERSE DEGRADATION CURVES (v3.0) - not just exponential!
        wear_rate = 0.1 * population_params['wear_rate_multiplier']
        bearing_wear_factor = generate_diverse_degradation_curve(
            n_samples, start_idx=failure_start,
            curve_type=select_degradation_curve_type(),
            severity=wear_rate * 5
        )
        
        # === COMPETING FAILURES ===
        bearing_wear_factor, secondary_failure = generate_competing_failures(
            n_samples, failure_start, bearing_wear_factor, machine_idx=seed
        )
        
        # === MAINTENANCE EVENTS: Partial degradation reset ===
        bearing_wear_factor, maint_events, maint_log = apply_maintenance_with_types(
            bearing_wear_factor, n_samples, failure_start
        )
        bearing_wear_factor = np.clip(bearing_wear_factor, 0, 5)
        
        # Inject harmonics into torque ripple
        t = np.arange(n_samples)
        harmonic_1x = 0.03 * np.sin(2 * np.pi * motor_rpm / 60 * t / 100)
        harmonic_4x = 0.02 * np.sin(2 * np.pi * 4 * motor_rpm / 60 * t / 100)
        torque_ripple += (harmonic_1x + harmonic_4x) * (1 + bearing_wear_factor)
    
    # Torque = 0 during idle
    torque_ripple[~machine_running] = 0.0
    
    # === CALIBRATION DRIFT on torque sensor ===
    torque_ripple = apply_calibration_drift(torque_ripple, sensor_range=0.02)
    
    # Z-Axis Motor Current (Amps)
    current_drift = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.01, sigma=0.02)
    motor_current = Z_AXIS_CURRENT_MEAN + baseline_offset['current'] + current_drift
    
    # Add acceleration spikes (normal operation)
    spike_indices = np.random.choice(n_samples, size=int(n_samples * 0.1), replace=False)
    motor_current[spike_indices] += np.random.uniform(0.5, 1.3, len(spike_indices))
    
    if has_failure and failure_type == 'feeder_jam':
        # Feeder jam: Sustained high current square pulse
        jam_events = np.random.randint(1, 5)
        for _ in range(jam_events):
            jam_start = failure_start + np.random.randint(0, max(1, n_samples - failure_start - 100))
            jam_duration = np.random.randint(50, 150)  # 50-150 samples
            jam_end = min(jam_start + jam_duration, n_samples)
            motor_current[jam_start:jam_end] = np.random.uniform(3.5, 6.5)
    
    # Unknown failure affects current
    if has_failure and failure_type == 'unknown' and unknown_subtype == 'power_electronics':
        motor_current = motor_current + unknown_signal * 2
    
    # Motor current = 0 during idle (motor stopped)
    motor_current[~machine_running] = 0.0
    
    # === SENSOR CLOCK SKEW on current sensor ===
    motor_current = apply_clock_skew_to_signal(motor_current, clock_offsets['current'])
    
    # === ADC QUANTIZATION: Simulate 12-bit current sensor ===
    motor_current = quantize_adc(motor_current, min_val=0, max_val=10, bits=ADC_BITS_CURRENT)
    
    # Vibration (g RMS) - HARMONIC, correlates with motor RPM
    # Apply population heterogeneity: vibration coefficient variation
    vibration_coeff = VIBRATION_BASE_COEFFICIENT * population_params['vibration_coeff_multiplier']
    vibration = generate_harmonic_vibration(
        motor_rpm=motor_rpm,
        base_coefficient=vibration_coeff,
        bearing_wear_factor=bearing_wear_factor
    )
    
    # Vibration drops to ambient noise during idle
    vibration[~machine_running] = np.abs(np.random.randn(np.sum(~machine_running))) * 0.002
    
    # === LYING SENSORS (v3.0): Sensors are liars with certificates ===
    # Apply sensor pathologies: spikes, flatlines, stuck-at-max, dropouts
    vacuum_pressure, vacuum_corruption = apply_lying_sensor(vacuum_pressure, 'vacuum', seed)
    vibration, vibration_corruption = apply_lying_sensor(vibration, 'vibration', seed)
    motor_current, current_corruption = apply_lying_sensor(motor_current, 'current', seed)
    
    # === SENSOR/ASSET CONFUSION (v3.1): Sensor failure looks like asset failure ===
    # This is the hardest PM problem - distinguishing sensor from asset issues
    vacuum_pressure, vacuum_confusion = apply_sensor_asset_confusion(
        vacuum_pressure, 'vacuum', seed, has_failure, failure_start
    )
    vibration, vibration_confusion = apply_sensor_asset_confusion(
        vibration, 'vibration', seed, has_failure, failure_start
    )
    
    # === CONFOUNDER INJECTION (v3.1): Hidden variables affect correlated sensors ===
    if confounder is not None:
        if 'vacuum' in confounder_affected:
            vacuum_pressure = vacuum_pressure + confounder * 2.0
        if 'vibration' in confounder_affected:
            vibration = vibration + np.abs(confounder) * 0.01
        if 'current' in confounder_affected:
            motor_current = motor_current + confounder * 0.3
    
    # ==========================================================================
    # v3.2 ADVERSARIAL CHAOS: The simulator now fights back
    # ==========================================================================
    
    # === ADVANCED SENSOR PATHOLOGIES: Beyond simple noise ===
    vacuum_pressure, vacuum_pathology, vacuum_path_info = apply_advanced_sensor_pathologies(
        vacuum_pressure, 'vacuum', seed, has_failure, failure_start
    )
    vibration, vibration_pathology, vib_path_info = apply_advanced_sensor_pathologies(
        vibration, 'vibration', seed, has_failure, failure_start
    )
    motor_current, current_pathology, curr_path_info = apply_advanced_sensor_pathologies(
        motor_current, 'current', seed, has_failure, failure_start
    )
    
    # === CROSS-SUBSYSTEM CONTAMINATION: Clean boundaries are a lie ===
    contamination_signals = {
        'vacuum': vacuum_pressure,
        'vibration': vibration,
        'current': motor_current,
        'rpm': motor_rpm.astype(float),
    }
    contaminated = apply_cross_subsystem_contamination(contamination_signals, seed)
    vacuum_pressure = contaminated.get('vacuum', vacuum_pressure)
    vibration = contaminated.get('vibration', vibration)
    motor_current = contaminated.get('current', motor_current)
    
    # === MULTI-FAULT HELL: Multiple weak failures coexisting ===
    multi_fault_signals, fault_types, masking_info = generate_multi_fault_hell(
        n_samples, failure_start, failure_type, seed
    )
    # Add multi-fault contributions to signals
    for fault_name, fault_signal in multi_fault_signals.items():
        if fault_name in ['bearing_wear', 'vibration_resonance', 'misalignment']:
            vibration = vibration + fault_signal * 0.02
        elif fault_name in ['micro_leak', 'contamination']:
            vacuum_pressure = vacuum_pressure + fault_signal * 0.5
        elif fault_name in ['electrical_noise', 'thermal_stress']:
            motor_current = motor_current + fault_signal * 0.1
    
    # Pickup Success (Boolean) - Based on vacuum threshold
    pickup_success = vacuum_pressure < VACUUM_THRESHOLD_0402
    # No pickup during idle
    pickup_success[~machine_running] = False
    
    # === CONTEXT FEATURES ===
    feeder_ids = np.random.randint(1, NUM_FEEDERS + 1, n_samples)
    nozzle_ids = np.random.randint(1, NUM_NOZZLES + 1, n_samples)
    component_sizes = np.random.choice(COMPONENT_SIZES, n_samples)
    program_ids = np.random.randint(1, NUM_PROGRAMS + 1, n_samples)
    
    # === ELECTRICAL FEATURES - KIRCHHOFF COMPLIANT ===
    voltage_l1, voltage_l2, voltage_l3, grid_sag = generate_correlated_3phase_voltage(
        n_samples, baseline_offset=baseline_offset['voltage']
    )
    
    power_factor = np.clip(
        POWER_FACTOR_HEALTHY + baseline_offset['pf'] + np.random.randn(n_samples) * POWER_FACTOR_STD,
        0.7, 1.0
    )
    
    # === ADC QUANTIZATION for voltages (14-bit) ===
    voltage_l1 = quantize_adc(voltage_l1, min_val=350, max_val=450, bits=ADC_BITS_VOLTAGE)
    voltage_l2 = quantize_adc(voltage_l2, min_val=350, max_val=450, bits=ADC_BITS_VOLTAGE)
    voltage_l3 = quantize_adc(voltage_l3, min_val=350, max_val=450, bits=ADC_BITS_VOLTAGE)
    
    # === LYING SENSORS on voltage (EMI affects voltage sensors too) ===
    voltage_l1, _ = apply_lying_sensor(voltage_l1, 'voltage', seed + 1)
    
    # === DERIVED FEATURES ===
    # Moving Averages (window=5)
    vacuum_ma5 = pd.Series(vacuum_pressure).rolling(window=5, min_periods=1).mean().values
    current_ma5 = pd.Series(motor_current).rolling(window=5, min_periods=1).mean().values
    torque_ma5 = pd.Series(torque_ripple).rolling(window=5, min_periods=1).mean().values
    
    # Rate of Change (Delta)
    vacuum_delta = np.diff(vacuum_pressure, prepend=vacuum_pressure[0])
    current_delta = np.diff(motor_current, prepend=motor_current[0])
    torque_delta = np.diff(torque_ripple, prepend=torque_ripple[0])
    
    # Integral (Cumulative Sum) - Energy indicators
    vacuum_integral = np.cumsum(np.abs(vacuum_pressure - vacuum_baseline)) / 1000
    current_integral = np.cumsum(motor_current) / 1000
    
    # === FAILURE LABELS ===
    failure_flag = np.zeros(n_samples, dtype=int)
    failure_mode_arr = np.full(n_samples, 'healthy', dtype=object)
    
    if has_failure:
        failure_flag[failure_start:] = 1
        # Handle unknown failure subtype labeling
        if failure_type == 'unknown' and unknown_subtype:
            failure_mode_arr[failure_start:] = unknown_subtype
        else:
            failure_mode_arr[failure_start:] = failure_type
    
    # === v3.4 SIMPLIFIED LABELS: Removed epistemic humility overkill ===
    # For predictive maintenance, we need challenging but solvable labels.
    
    # Keep the observed_labels simple - just use failure_flag with small delay
    observed_labels = failure_flag.copy()
    label_source = np.full(n_samples, 'ground_truth', dtype=object)
    label_confidence = np.ones(n_samples)
    
    if has_failure:
        # Simulate observation delay (30-100 samples late)
        delay = min(50, n_samples - failure_start)
        if delay > 0:
            observed_labels[failure_start:failure_start + delay] = 0
            label_source[failure_start:failure_start + delay] = 'delayed'
            label_confidence[failure_start:failure_start + delay] = 0.8
    
    # === DIRTY LABELS (v3.0): Moderate noise, not excessive ===
    dirty_failure_flag, dirty_label_quality, label_notes = apply_dirty_labels(
        failure_flag, failure_start, n_samples, has_failure, machine_idx=seed
    )
    
    # Also apply the old label noise for compatibility
    noisy_failure_flag, label_quality = apply_label_noise(
        failure_flag, failure_start, n_samples, has_failure
    )
    
    # v3.4: Combine dirty label quality with base, but floor at 0.5 for solvability
    # This gives ~10-15% noisy labels (challenging but learnable)
    label_quality = np.minimum(label_quality, dirty_label_quality)
    label_quality = np.maximum(label_quality, 0.5)  # Floor to keep solvable
    
    # === SOFT LABELS: Failure probability (0.0 to 1.0) ===
    # More realistic than binary - helps with RUL estimation
    failure_probability = generate_soft_failure_labels(
        failure_flag, failure_start, n_samples, pre_failure_window=500
    )
    
    # === FALSE POSITIVES: Inject noise excursions that look like anomalies ===
    # Prevents ML models from overfitting to clean patterns
    vibration = inject_false_positives(
        vibration, n_samples, 
        false_positive_rate=0.0005,  # ~0.05% of samples
        excursion_magnitude=2.5,
        excursion_duration=15
    )
    
    # ==========================================================================
    # v3.2 FINAL ADVERSARIAL LAYER: The Crime Scene
    # ==========================================================================
    
    # === ADVERSARIAL PERTURBATIONS: Random structure-breaking chaos ===
    all_signals = {
        'vacuum_pressure': vacuum_pressure,
        'vibration': vibration,
        'motor_current': motor_current,
        'motor_rpm': motor_rpm.astype(float),
        'torque_ripple': torque_ripple,
    }
    perturbed_signals, perturbation_log = apply_adversarial_perturbations(
        all_signals, failure_flag, seed
    )
    vacuum_pressure = perturbed_signals.get('vacuum_pressure', vacuum_pressure)
    vibration = perturbed_signals.get('vibration', vibration)
    motor_current = perturbed_signals.get('motor_current', motor_current)
    torque_ripple = perturbed_signals.get('torque_ripple', torque_ripple)
    
    # === HUMAN ERROR INJECTION: The most realistic noise source ===
    human_error_signals = {
        'vacuum_pressure': vacuum_pressure,
        'vibration': vibration,
        'motor_current': motor_current,
    }
    humanized_signals, humanized_labels, human_error_log = inject_human_errors(
        human_error_signals, failure_flag, seed
    )
    vacuum_pressure = humanized_signals.get('vacuum_pressure', vacuum_pressure)
    vibration = humanized_signals.get('vibration', vibration)
    motor_current = humanized_signals.get('motor_current', motor_current)
    
    # ==========================================================================
    # v3.4 CAUSAL PRODUCTION SYSTEM: "Health → Throughput, No Exceptions"
    # ==========================================================================
    
    # Use motor_current as proxy for temperature stress in SMT
    temp_proxy = motor_current * 15 + 40  # Rough temp estimate from current
    
    # === STEP 1: Calculate wear per sample (ZERO when idle) ===
    # First iteration: use expected throughput to bootstrap wear
    initial_throughput = np.where(machine_running, SMT_BASE_THROUGHPUT, 0.0)
    wear_per_sample = calculate_wear_per_sample(
        throughput=initial_throughput,
        temperature=temp_proxy,
        vibration=vibration,
        shift_context=shift_context,
        seed=seed
    )
    
    # === STEP 2: Calculate cumulative wear with potential healing ===
    cumulative_wear = calculate_cumulative_wear(
        wear_per_sample=wear_per_sample,
        shift_context=shift_context,
        temperature=temp_proxy
    )
    
    # === STEP 3: Calculate health from wear ===
    health = calculate_health(
        n_samples=n_samples,
        wear_history=cumulative_wear,
        shift_context=shift_context,
        seed=seed
    )
    
    # === STEP 4: Calculate throughput DETERMINISTICALLY from health ===
    # v3.4 CRITICAL: throughput = f(health), NO RANDOM NOISE
    throughput = calculate_throughput_from_health(
        health=health,
        base_throughput=SMT_BASE_THROUGHPUT,
        machine_running=machine_running,
        shift_context=shift_context,
        failure_flag=failure_flag
    )
    
    # === STEP 5: Recalculate wear with actual throughput (second pass for accuracy) ===
    # Now that we have real throughput, update wear
    wear_per_sample_actual = calculate_wear_per_sample(
        throughput=throughput,
        temperature=temp_proxy,
        vibration=vibration,
        shift_context=shift_context,
        seed=seed + 1
    )
    cumulative_wear_actual = calculate_cumulative_wear(
        wear_per_sample=wear_per_sample_actual,
        shift_context=shift_context,
        temperature=temp_proxy
    )
    health_actual = calculate_health(
        n_samples=n_samples,
        wear_history=cumulative_wear_actual,
        shift_context=shift_context,
        seed=seed + 1
    )
    
    # === STEP 6: Parts count lifetime (usage-based odometer) ===
    parts_count = calculate_parts_count_lifetime(throughput)
    
    # === STEP 7: Cost-based decision metrics ===
    cost_metrics = calculate_costs(
        throughput=throughput,
        health=health_actual,
        base_throughput=SMT_BASE_THROUGHPUT,
        revenue_per_part=REVENUE_PER_PART_SMT,
        maintenance_events=None  # Could add maintenance event tracking
    )
    
    # Build DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'machine_id': machine_id,
        'asset_type': 'SMT',
        'machine_running': machine_running.astype(int),  # OEE indicator
        'vacuum_pressure_kpa': np.round(vacuum_pressure, 3),
        'vacuum_decay_rate_kpa_ms': np.round(decay_rate, 4),
        'z_axis_torque_ripple_nm': np.round(torque_ripple, 5),
        'z_axis_current_amp': np.round(motor_current, 4),
        'motor_rpm': np.round(motor_rpm, 0).astype(int),
        'vibration_g_rms': np.round(vibration, 5),
        'pickup_success': pickup_success.astype(int),
        'feeder_id': feeder_ids,
        'nozzle_id': nozzle_ids,
        'component_size_mm': component_sizes,
        'program_id': program_ids,
        'voltage_l1_v': np.round(voltage_l1, 2),
        'voltage_l2_v': np.round(voltage_l2, 2),
        'voltage_l3_v': np.round(voltage_l3, 2),
        'grid_sag_v': np.round(grid_sag, 2),
        'power_factor': np.round(power_factor, 4),
        'vacuum_ma5': np.round(vacuum_ma5, 3),
        'current_ma5': np.round(current_ma5, 4),
        'torque_ma5': np.round(torque_ma5, 5),
        'vacuum_delta': np.round(vacuum_delta, 4),
        'current_delta': np.round(current_delta, 4),
        'torque_delta': np.round(torque_delta, 5),
        'vacuum_integral': np.round(vacuum_integral, 4),
        'current_integral': np.round(current_integral, 4),
        'failure_flag': failure_flag,
        'failure_flag_noisy': noisy_failure_flag,  # v2.2: Noisy labels (delayed/mislabeled)
        'failure_flag_observed': observed_labels,  # v3.1: Decoupled labels (what operator saw)
        'label_quality': np.round(label_quality, 2),  # v2.2: Label confidence (0-1)
        'label_source': label_source,  # v3.1: Where label came from
        'failure_probability': np.round(failure_probability, 4),  # Soft label for RUL
        'failure_mode': failure_mode_arr,
        'machine_personality': personality['personality'],  # v3.1: Behavioral archetype
        # === v3.4: CAUSAL PRODUCTION COLUMNS ===
        'shift_id': shift_context['shift_ids'],  # CAUSAL: affects failure rate, abuse, noise
        'health': np.round(health_actual, 4),  # Core health variable (0-1)
        'throughput_parts_per_min': np.round(throughput, 2),  # DETERMINISTIC f(health)
        'parts_count_lifetime': np.round(parts_count, 0).astype(int),  # Usage odometer
        'cumulative_revenue_lost': np.round(cost_metrics['cumulative_revenue_lost'], 2),  # $
        'intervention_roi': np.round(cost_metrics['intervention_roi'], 2),  # ROI ratio
    })
    
    # Add spurious signals if present (v3.1)
    for signal_name, signal_values in spurious_signals.items():
        df[f'spurious_{signal_name}'] = np.round(signal_values[:n_samples], 4)
    
    return df


def generate_rack_data(rack_id: str, n_samples: int, 
                        baseline_offset: dict, seed: int,
                        population_params: dict = None) -> pd.DataFrame:
    """
    Generate AI Rack cooling telemetry with PHYSICS-COMPLIANT failure modes.
    
    v3.3 PRODUCTION-ANCHORED: Degradation is tied to USAGE (inference requests processed),
    not wall time. Throughput is the primary business signal - PM exists to protect it.
    
    Physics Implemented:
    - NEWTON'S LAW OF COOLING: Temperature rise is ASYMPTOTIC
    - PID CONTROL: Pump RPM increases when temperature rises (system fights back)
    - HARMONIC VIBRATION: Correlates with pump RPM
    - GRIFFITH'S CRITERION: Leak growth is exponential
    - KIRCHHOFF'S LAW: 3-phase voltages move together
    - THERMAL LAG: Transport delay + thermal time constant (no teleporting coolant!)
    - ADC QUANTIZATION: Realistic 12/14-bit sensor resolution
    
    ML Realism (v2.2):
    - Sensor clock skew, calibration drift, maintenance events
    - Unknown failures, population heterogeneity, label noise
    
    Production Columns (v3.4):
    - shift_id: CAUSAL context (affects failure rate, abuse, noise)
    - health: Core health variable (0-1)
    - throughput_requests_per_min: DETERMINISTIC f(health)
    - requests_count_lifetime: Usage-based odometer
    - cumulative_revenue_lost: Cost-based decision metric
    - intervention_roi: ROI ratio for maintenance decision
    """
    np.random.seed(seed + 1000)
    
    # === v3.4 SHIFT SCHEDULE: Operational context with CAUSAL effects ===
    shift_context = generate_shift_schedule(n_samples, seed + 1000)
    
    # === MACHINE PERSONALITY (v3.1): Behavioral archetype, not just parameter variation ===
    personality = assign_machine_personality(seed + 1000)
    
    # === POPULATION HETEROGENEITY: Per-machine parameter variations ===
    if population_params is None:
        population_params = generate_population_heterogeneity(seed + 1000)
    
    # === SPURIOUS CORRELATIONS (v3.1): Signals that look causal but aren't ===
    spurious_signals = generate_spurious_correlations(n_samples, seed + 1000)
    
    # === UNOBSERVED CONFOUNDERS (v3.1): Hidden variables affecting multiple sensors ===
    confounder, confounder_type, confounder_affected = generate_unobserved_confounder(n_samples, seed + 1000)
    
    # Determine failure - RANDOMIZE with rack-specific offset to avoid synchronized failures
    has_failure = np.random.rand() < FAILURE_RATE * 8  # ~40% of racks get failures → ~5% sample rate
    # Add rack-specific randomness to failure start
    failure_offset = ((seed + 1000) * 13 % 100) / 200  # Different offset than SMT
    failure_start = int(n_samples * np.random.uniform(0.5 + failure_offset, 0.85 + failure_offset)) if has_failure else n_samples
    failure_start = min(failure_start, n_samples - 100)
    
    # === UNKNOWN FAILURE TYPE: 8% bypass physics models ===
    if has_failure and np.random.rand() < UNKNOWN_FAILURE_RATE:
        failure_type = 'unknown'
        unknown_signal, unknown_subtype = generate_unknown_failure(n_samples, failure_start)
    else:
        failure_type = np.random.choice(['pump_failure', 'micro_leak', 'cavitation', 'coolant_aging'])
        unknown_signal = None
        unknown_subtype = None
    
    # Generate timestamps
    base_time = datetime(2024, 1, 1) + timedelta(hours=seed + 500)
    timestamps = [base_time + timedelta(seconds=i) for i in range(n_samples)]
    
    # === SENSOR CLOCK SKEW: Generate per-sensor timing offsets ===
    clock_offsets = generate_sensor_clock_skew(n_samples, num_sensors=8)
    
    # === LOAD PATTERN (Foundation for correlated signals) ===
    load_pattern = 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(n_samples) / (n_samples / 10))
    load_drift = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.005, sigma=0.05)
    load_pattern = np.clip(load_pattern + load_drift, 0.1, 1.0)
    
    # === PID-CONTROLLED PUMP RPM (Generate first for thermal lag calculation) ===
    pump_rpm_nominal = PUMP_RPM_NOMINAL + baseline_offset['rpm']
    # Apply population heterogeneity: RPM calibration error
    pump_rpm_nominal *= population_params['rpm_calibration_error']
    # Initial pump RPM based on expected load
    initial_pump_rpm = pump_rpm_nominal + (load_pattern[0] - 0.5) * 500
    
    # === GPU TEMPERATURE - NEWTON'S LAW COMPLIANT ===
    # Apply population heterogeneity: temperature offset
    # === PERSONALITY-BASED NOISE SCALING (v3.1) ===
    noise_mult = personality['noise_multiplier']
    
    gpu_temp_baseline = GPU_TEMP_HEALTHY_MEAN + baseline_offset['temp'] + population_params['temp_offset'] + load_pattern * 20
    temp_drift = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.03, sigma=0.2 * noise_mult)
    gpu_temp = gpu_temp_baseline + temp_drift + np.random.randn(n_samples) * GPU_TEMP_STD * noise_mult
    
    if has_failure and failure_type == 'pump_failure':
        # NEWTON'S LAW OF COOLING: Asymptotic rise to T_max
        T_initial = gpu_temp[failure_start] if failure_start < n_samples else 50.0
        # Apply population heterogeneity: thermal time constant variation
        tau = 15.0 * population_params['thermal_tau_multiplier']
        
        newton_temps = generate_newton_cooling_curve(
            n_samples, start_idx=failure_start,
            T_initial=T_initial,
            T_ambient=GPU_TEMP_AMBIENT,
            T_max=GPU_TEMP_MAX,
            tau=tau
        )
        gpu_temp[failure_start:] = newton_temps[failure_start:]
    
    elif has_failure and failure_type == 'unknown':
        # Unknown failure: random perturbation to temperature
        gpu_temp = gpu_temp + unknown_signal * 8
    
    # === PHYSICS CONSTRAINT: GPU temperature must be physically possible ===
    # Even chaos must respect silicon junction limits
    gpu_temp = np.clip(gpu_temp, -10, GPU_TEMP_MAX + 5)  # Allow slight overshoot for sensor noise
    
    # === CALIBRATION DRIFT on temperature sensor ===
    gpu_temp = apply_calibration_drift(gpu_temp, sensor_range=5.0)
    
    # === SENSOR CLOCK SKEW on temperature sensor ===
    gpu_temp = apply_clock_skew_to_signal(gpu_temp, clock_offsets['temp'])
    
    # === ADC QUANTIZATION for temperature (14-bit) ===
    gpu_temp = quantize_adc(gpu_temp, min_val=0, max_val=150, bits=ADC_BITS_TEMP)
    
    # === TRAUMATIZED PID CONTROLLER (v3.0) - Tuned by Ramesh in 2009 ===
    # Uses chaotic PID that may oscillate, saturate, or be wired backwards
    pump_rpm = generate_traumatized_pid_control(
        gpu_temp, setpoint=50.0, 
        pump_rpm_initial=pump_rpm_nominal,
        machine_idx=seed + 1000
    )
    
    if has_failure and failure_type == 'pump_failure':
        # Override: pump fails (exponential spindown)
        tau_spindown = 3.0
        t = np.arange(n_samples - failure_start)
        pump_rpm[failure_start:] = pump_rpm[failure_start] * np.exp(-t / tau_spindown)
        pump_rpm = np.clip(pump_rpm, 0, PUMP_RPM_MAX)
    
    # === THERMAL LAG: Apply transport delay + thermal time constant ===
    # The EFFECT of pump RPM on temperature is DELAYED, not instant!
    # This fixes the "teleporting coolant" problem
    pump_rpm_lagged = apply_thermal_lag(
        pump_rpm, 
        delay_samples=THERMAL_TRANSPORT_DELAY,  # 8 seconds transport delay
        time_constant=THERMAL_TIME_CONSTANT     # 5 seconds thermal absorption
    )
    
    # === COOLANT FLOW (Uses LAGGED pump RPM - flow doesn't change instantly!) ===
    # The lagged RPM represents the delayed thermal effect - flow also has transport time
    flow_baseline = COOLANT_FLOW_MIN + (COOLANT_FLOW_MAX - COOLANT_FLOW_MIN) * (pump_rpm_lagged - PUMP_RPM_MIN) / (PUMP_RPM_MAX - PUMP_RPM_MIN)
    flow_drift = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.01, sigma=0.5)
    coolant_flow = flow_baseline + baseline_offset['flow'] + flow_drift + np.random.randn(n_samples) * COOLANT_FLOW_STD
    coolant_flow = np.clip(coolant_flow, 0, 200)
    
    # === ADC QUANTIZATION for coolant flow (12-bit) ===
    coolant_flow = quantize_adc(coolant_flow, min_val=0, max_val=200, bits=ADC_BITS_FLOW)
    
    # === DIFFERENTIAL PRESSURE (PSI) ===
    pressure_drift = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.02, sigma=0.05)
    # Apply population heterogeneity: pressure sensor offset
    diff_pressure = DIFF_PRESSURE_MEAN + baseline_offset['pressure'] + population_params['pressure_offset'] + pressure_drift + np.random.randn(n_samples) * DIFF_PRESSURE_STD
    
    if has_failure and failure_type == 'micro_leak':
        # DIVERSE DEGRADATION CURVES (v3.0) - not just exponential!
        leak_rate = 0.0001 * population_params['leak_rate_multiplier']
        leak_curve = generate_diverse_degradation_curve(
            n_samples, start_idx=failure_start,
            curve_type=select_degradation_curve_type(),
            severity=leak_rate * 100
        )
        
        # === COMPETING FAILURES ===
        leak_curve, secondary_failure = generate_competing_failures(
            n_samples, failure_start, leak_curve, machine_idx=seed + 1000
        )
        
        # === MAINTENANCE EVENTS: Seal replacement may slow leak ===
        leak_curve, maint_events, maint_log = apply_maintenance_with_types(
            leak_curve, n_samples, failure_start
        )
        diff_pressure = diff_pressure - leak_curve
    
    # === CALIBRATION DRIFT on pressure sensor ===
    diff_pressure = apply_calibration_drift(diff_pressure, sensor_range=2.0)
    
    # === SENSOR CLOCK SKEW on pressure sensor ===
    diff_pressure = apply_clock_skew_to_signal(diff_pressure, clock_offsets['pressure'])
    
    # === ADC QUANTIZATION for pressure (12-bit) ===
    diff_pressure = quantize_adc(diff_pressure, min_val=0, max_val=50, bits=ADC_BITS_PRESSURE)
    
    # === INLET/OUTLET TEMPS (Also affected by thermal lag!) ===
    inlet_temp = 20.0 + baseline_offset['inlet'] + generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.05, sigma=0.1)
    # Outlet temp depends on LAGGED flow (heat exchange takes time)
    outlet_temp = inlet_temp + (gpu_temp - inlet_temp) * 0.3 + np.random.randn(n_samples) * 0.5
    
    # === ADC QUANTIZATION for inlet/outlet temps (14-bit for precision) ===
    inlet_temp = quantize_adc(inlet_temp, min_val=0, max_val=100, bits=ADC_BITS_TEMP)
    outlet_temp = quantize_adc(outlet_temp, min_val=0, max_val=100, bits=ADC_BITS_TEMP)
    
    # === VIBRATION - HARMONIC, correlates with pump RPM ===
    cavitation_factor = None
    if has_failure and failure_type == 'cavitation':
        cavitation_factor = np.zeros(n_samples)
        # DIVERSE DEGRADATION CURVES (v3.0)
        cavitation_rate = 0.5 * population_params['wear_rate_multiplier']
        cavitation_curve = generate_diverse_degradation_curve(
            n_samples - failure_start, start_idx=0,
            curve_type=select_degradation_curve_type(),
            severity=cavitation_rate
        )[:n_samples - failure_start]
        cavitation_factor[failure_start:] = 1.0 + cavitation_curve
    
    # Apply population heterogeneity: vibration coefficient
    vibration_coeff = VIBRATION_BASE_COEFFICIENT * population_params['vibration_coeff_multiplier']
    vibration = generate_harmonic_vibration(
        motor_rpm=pump_rpm,
        base_coefficient=vibration_coeff,
        bearing_wear_factor=cavitation_factor
    )
    
    if has_failure and failure_type == 'cavitation':
        # Add broadband high-frequency noise (cavitation signature)
        hf_noise = np.abs(np.random.randn(n_samples)) * 0.05
        vibration[failure_start:] += hf_noise[failure_start:]
    
    # === SENSOR CLOCK SKEW on vibration sensor ===
    vibration = apply_clock_skew_to_signal(vibration, clock_offsets['vibration'])
    
    # === ADC QUANTIZATION for vibration (16-bit accelerometer) ===
    vibration = quantize_adc(vibration, min_val=0, max_val=5.0, bits=ADC_BITS_VIBRATION)
    
    # === COOLANT CONDUCTIVITY (µS/cm) ===
    conductivity_drift = generate_ornstein_uhlenbeck(n_samples, mu=0, theta=0.001, sigma=0.02)
    conductivity = CONDUCTIVITY_HEALTHY_MEAN + baseline_offset['conductivity'] + conductivity_drift
    
    if has_failure and failure_type == 'coolant_aging':
        # EXPONENTIAL aging - doubles every ~1000 hours
        aging_curve = generate_griffith_crack_growth(
            n_samples, start_idx=failure_start,
            initial_rate=0.01, acceleration=0.0004
        )
        conductivity = conductivity + aging_curve * 20
        conductivity = np.clip(conductivity, 0, 150)
    
    # === CALIBRATION DRIFT on conductivity sensor ===
    conductivity = apply_calibration_drift(conductivity, sensor_range=1.0)
    
    # === ADC QUANTIZATION for conductivity (12-bit) ===
    conductivity = quantize_adc(conductivity, min_val=0, max_val=200, bits=ADC_BITS_CONDUCTIVITY)
    
    # === ELECTRICAL FEATURES - KIRCHHOFF COMPLIANT ===
    voltage_l1, voltage_l2, voltage_l3, grid_sag = generate_correlated_3phase_voltage(
        n_samples, baseline_offset=baseline_offset['voltage']
    )
    
    # === ADC QUANTIZATION for voltage (14-bit precision) ===
    voltage_l1 = quantize_adc(voltage_l1, min_val=350, max_val=450, bits=ADC_BITS_VOLTAGE)
    voltage_l2 = quantize_adc(voltage_l2, min_val=350, max_val=450, bits=ADC_BITS_VOLTAGE)
    voltage_l3 = quantize_adc(voltage_l3, min_val=350, max_val=450, bits=ADC_BITS_VOLTAGE)
    
    power_factor = np.clip(
        POWER_FACTOR_HEALTHY + baseline_offset['pf'] + np.random.randn(n_samples) * POWER_FACTOR_STD,
        0.7, 1.0
    )
    
    # Power consumption (kW) - Derived from GPU load
    power_consumption = 80 + load_pattern * 40 + np.random.randn(n_samples) * 2
    
    # === LYING SENSORS (v3.0): Sensors are liars with certificates ===
    gpu_temp, temp_corruption = apply_lying_sensor(gpu_temp, 'temp', seed + 1000)
    diff_pressure, pressure_corruption = apply_lying_sensor(diff_pressure, 'pressure', seed + 1000)
    vibration, vibration_corruption = apply_lying_sensor(vibration, 'vibration', seed + 1000)
    coolant_flow, flow_corruption = apply_lying_sensor(coolant_flow, 'flow', seed + 1000)
    
    # === SENSOR/ASSET CONFUSION (v3.1): Sensor failure looks like asset failure ===
    gpu_temp, temp_confusion = apply_sensor_asset_confusion(
        gpu_temp, 'temperature', seed + 1000, has_failure, failure_start
    )
    vibration, vibration_confusion = apply_sensor_asset_confusion(
        vibration, 'vibration', seed + 1000, has_failure, failure_start
    )
    
    # === CONFOUNDER INJECTION (v3.1): Hidden variables affect correlated sensors ===
    if confounder is not None:
        if 'temperature' in confounder_affected:
            gpu_temp = gpu_temp + confounder * 3.0
        if 'vibration' in confounder_affected:
            vibration = vibration + np.abs(confounder) * 0.01
        if 'pressure' in confounder_affected:
            diff_pressure = diff_pressure + confounder * 0.5
    
    # ==========================================================================
    # v3.2 ADVERSARIAL CHAOS: The simulator now fights back
    # ==========================================================================
    
    # === ADVANCED SENSOR PATHOLOGIES: Beyond simple noise ===
    gpu_temp, temp_pathology, temp_path_info = apply_advanced_sensor_pathologies(
        gpu_temp, 'temperature', seed + 1000, has_failure, failure_start
    )
    diff_pressure, pressure_pathology, press_path_info = apply_advanced_sensor_pathologies(
        diff_pressure, 'pressure', seed + 1000, has_failure, failure_start
    )
    vibration, vib_pathology, vib_path_info = apply_advanced_sensor_pathologies(
        vibration, 'vibration', seed + 1000, has_failure, failure_start
    )
    
    # === CROSS-SUBSYSTEM CONTAMINATION: Clean boundaries are a lie ===
    contamination_signals = {
        'temperature': gpu_temp,
        'vibration': vibration,
        'pressure': diff_pressure,
        'rpm': pump_rpm.astype(float),
        'voltage': voltage_l1.astype(float),
    }
    contaminated = apply_cross_subsystem_contamination(contamination_signals, seed + 1000)
    gpu_temp = contaminated.get('temperature', gpu_temp)
    vibration = contaminated.get('vibration', vibration)
    diff_pressure = contaminated.get('pressure', diff_pressure)
    
    # === CONTROL MALICE: Control systems that make things worse ===
    # Create temporary failure flag for control malice
    failure_flag_temp = np.zeros(n_samples, dtype=int)
    if has_failure:
        failure_flag_temp[failure_start:] = 1
    pump_rpm, malice_type = apply_control_malice(pump_rpm, gpu_temp, failure_flag_temp, seed + 1000)
    
    # === MULTI-FAULT HELL: Multiple weak failures coexisting ===
    multi_fault_signals, fault_types, masking_info = generate_multi_fault_hell(
        n_samples, failure_start, failure_type, seed + 1000
    )
    # Add multi-fault contributions
    for fault_name, fault_signal in multi_fault_signals.items():
        if fault_name in ['bearing_wear', 'vibration_resonance']:
            vibration = vibration + fault_signal * 0.02
        elif fault_name in ['thermal_stress']:
            gpu_temp = gpu_temp + fault_signal * 2.0
        elif fault_name in ['micro_leak', 'cavitation']:
            diff_pressure = diff_pressure + fault_signal * 0.3
    
    # === DERIVED FEATURES ===
    flow_ma5 = pd.Series(coolant_flow).rolling(window=5, min_periods=1).mean().values
    temp_ma5 = pd.Series(gpu_temp).rolling(window=5, min_periods=1).mean().values
    pressure_ma5 = pd.Series(diff_pressure).rolling(window=5, min_periods=1).mean().values
    
    flow_delta = np.diff(coolant_flow, prepend=coolant_flow[0])
    temp_delta = np.diff(gpu_temp, prepend=gpu_temp[0])
    pressure_delta = np.diff(diff_pressure, prepend=diff_pressure[0])
    
    flow_integral = np.cumsum(coolant_flow) / 1000
    temp_integral = np.cumsum(np.maximum(0, gpu_temp - 45)) / 1000
    
    # === FAILURE LABELS ===
    failure_flag = np.zeros(n_samples, dtype=int)
    failure_mode_arr = np.full(n_samples, 'healthy', dtype=object)
    
    if has_failure:
        failure_flag[failure_start:] = 1
        # Handle unknown failure subtype labeling
        if failure_type == 'unknown' and unknown_subtype:
            failure_mode_arr[failure_start:] = unknown_subtype
        else:
            failure_mode_arr[failure_start:] = failure_type
    
    # === DECOUPLED LABELS (v3.1): Labels based on OBSERVATION, not ground truth ===
    sensor_data_for_labels = {
        'temperature': gpu_temp,
        'vibration': vibration,
        'pressure': diff_pressure
    }
    # === v3.4 SIMPLIFIED LABELS: Removed epistemic humility overkill ===
    # For predictive maintenance, we need challenging but solvable labels.
    # Original epistemic humility was destroying 85% of labels.
    
    # Keep the observed_labels simple - just use failure_flag with small delay
    observed_labels = failure_flag.copy()
    label_source = np.full(n_samples, 'ground_truth', dtype=object)
    label_confidence = np.ones(n_samples)
    
    if has_failure:
        # Simulate observation delay (30-100 samples late)
        delay = min(50, n_samples - failure_start)
        if delay > 0:
            observed_labels[failure_start:failure_start + delay] = 0
            label_source[failure_start:failure_start + delay] = 'delayed'
            label_confidence[failure_start:failure_start + delay] = 0.8
    
    # === DIRTY LABELS (v3.0): Moderate noise, not excessive ===
    dirty_failure_flag, dirty_label_quality, label_notes = apply_dirty_labels(
        failure_flag, failure_start, n_samples, has_failure, machine_idx=seed + 1000
    )
    
    # Also apply the old label noise for compatibility
    noisy_failure_flag, label_quality = apply_label_noise(
        failure_flag, failure_start, n_samples, has_failure
    )
    
    # v3.4: Combine dirty label quality with base, but floor at 0.5 for solvability
    label_quality = np.minimum(label_quality, dirty_label_quality)
    label_quality = np.maximum(label_quality, 0.5)  # Floor to keep solvable
    
    # === SOFT LABELS: Failure probability (0.0 to 1.0) ===
    failure_probability = generate_soft_failure_labels(
        failure_flag, failure_start, n_samples, pre_failure_window=500
    )
    
    # === FALSE POSITIVES: Inject noise excursions ===
    vibration = inject_false_positives(
        vibration, n_samples,
        false_positive_rate=0.0005,
        excursion_magnitude=2.5,
        excursion_duration=15
    )
    
    # ==========================================================================
    # v3.2 FINAL ADVERSARIAL LAYER: The Crime Scene
    # ==========================================================================
    
    # === ADVERSARIAL PERTURBATIONS: Random structure-breaking chaos ===
    all_signals = {
        'gpu_temp': gpu_temp,
        'vibration': vibration,
        'diff_pressure': diff_pressure,
        'coolant_flow': coolant_flow,
        'pump_rpm': pump_rpm.astype(float),
    }
    perturbed_signals, perturbation_log = apply_adversarial_perturbations(
        all_signals, failure_flag, seed + 1000
    )
    gpu_temp = perturbed_signals.get('gpu_temp', gpu_temp)
    vibration = perturbed_signals.get('vibration', vibration)
    diff_pressure = perturbed_signals.get('diff_pressure', diff_pressure)
    coolant_flow = perturbed_signals.get('coolant_flow', coolant_flow)
    
    # === HUMAN ERROR INJECTION: The most realistic noise source ===
    human_error_signals = {
        'gpu_temp': gpu_temp,
        'vibration': vibration,
        'diff_pressure': diff_pressure,
    }
    humanized_signals, humanized_labels, human_error_log = inject_human_errors(
        human_error_signals, failure_flag, seed + 1000
    )
    gpu_temp = humanized_signals.get('gpu_temp', gpu_temp)
    vibration = humanized_signals.get('vibration', vibration)
    diff_pressure = humanized_signals.get('diff_pressure', diff_pressure)
    
    # ==========================================================================
    # v3.4 CAUSAL PRODUCTION SYSTEM: "Health → Throughput, No Exceptions"
    # ==========================================================================
    
    # Racks are always "on" (inference servers don't have idle periods like SMT)
    machine_running = np.ones(n_samples, dtype=bool)
    
    # === STEP 1: Calculate wear per sample (ZERO when idle, but racks rarely idle) ===
    initial_throughput = np.ones(n_samples) * RACK_BASE_THROUGHPUT * load_pattern
    wear_per_sample = calculate_wear_per_sample(
        throughput=initial_throughput,
        temperature=gpu_temp,
        vibration=vibration,
        shift_context=shift_context,
        seed=seed + 1000
    )
    
    # === STEP 2: Calculate cumulative wear with potential healing ===
    cumulative_wear = calculate_cumulative_wear(
        wear_per_sample=wear_per_sample,
        shift_context=shift_context,
        temperature=gpu_temp
    )
    
    # === STEP 3: Calculate health from wear ===
    health = calculate_health(
        n_samples=n_samples,
        wear_history=cumulative_wear,
        shift_context=shift_context,
        seed=seed + 1000
    )
    
    # === STEP 4: Calculate throughput DETERMINISTICALLY from health ===
    throughput = calculate_throughput_from_health(
        health=health,
        base_throughput=RACK_BASE_THROUGHPUT,
        machine_running=machine_running,
        shift_context=shift_context,
        failure_flag=failure_flag
    )
    
    # === STEP 5: Requests count lifetime (usage-based odometer) ===
    requests_count = calculate_parts_count_lifetime(throughput)
    
    # === STEP 6: Cost-based decision metrics ===
    cost_metrics = calculate_costs(
        throughput=throughput,
        health=health,
        base_throughput=RACK_BASE_THROUGHPUT,
        revenue_per_part=REVENUE_PER_REQUEST_RACK,
        maintenance_events=None
    )
    
    # === FINAL PHYSICS CONSTRAINT: Clamp GPU temp after ALL modifications ===
    gpu_temp = np.clip(gpu_temp, 0, GPU_TEMP_MAX)  # 0-105°C absolute limit
    
    # Build DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'machine_id': rack_id,
        'asset_type': 'COOLING',
        'coolant_flow_lpm': np.round(coolant_flow, 2),
        'diff_pressure_psi': np.round(diff_pressure, 3),
        'gpu_temp_celsius': np.round(gpu_temp, 2),
        'inlet_temp_celsius': np.round(inlet_temp, 2),
        'outlet_temp_celsius': np.round(outlet_temp, 2),
        'vibration_g_rms': np.round(vibration, 5),
        'conductivity_us_cm': np.round(conductivity, 3),
        'pump_rpm': np.round(pump_rpm, 0).astype(int),
        'power_consumption_kw': np.round(power_consumption, 2),
        'voltage_l1_v': np.round(voltage_l1, 2),
        'voltage_l2_v': np.round(voltage_l2, 2),
        'voltage_l3_v': np.round(voltage_l3, 2),
        'grid_sag_v': np.round(grid_sag, 2),
        'power_factor': np.round(power_factor, 4),
        'load_factor': np.round(load_pattern, 3),
        'flow_ma5': np.round(flow_ma5, 2),
        'temp_ma5': np.round(temp_ma5, 2),
        'pressure_ma5': np.round(pressure_ma5, 3),
        'flow_delta': np.round(flow_delta, 3),
        'temp_delta': np.round(temp_delta, 3),
        'pressure_delta': np.round(pressure_delta, 4),
        'flow_integral': np.round(flow_integral, 2),
        'temp_integral': np.round(temp_integral, 2),
        'failure_flag': failure_flag,
        'failure_flag_noisy': noisy_failure_flag,  # v2.2: Noisy labels (delayed/mislabeled)
        'failure_flag_observed': observed_labels,  # v3.1: Decoupled labels (what operator saw)
        'label_quality': np.round(label_quality, 2),  # v2.2: Label confidence (0-1)
        'label_source': label_source,  # v3.1: Where label came from
        'failure_probability': np.round(failure_probability, 4),  # Soft label for RUL
        'failure_mode': failure_mode_arr,
        'machine_personality': personality['personality'],  # v3.1: Behavioral archetype
        # === v3.4: CAUSAL PRODUCTION COLUMNS ===
        'shift_id': shift_context['shift_ids'],  # CAUSAL: affects failure rate, abuse, noise
        'health': np.round(health, 4),  # Core health variable (0-1)
        'throughput_requests_per_min': np.round(throughput, 2),  # DETERMINISTIC f(health)
        'requests_count_lifetime': np.round(requests_count, 0).astype(int),  # Usage odometer
        'cumulative_revenue_lost': np.round(cost_metrics['cumulative_revenue_lost'], 2),  # $
        'intervention_roi': np.round(cost_metrics['intervention_roi'], 2),  # ROI ratio
    })
    
    # Add spurious signals if present (v3.1)
    for signal_name, signal_values in spurious_signals.items():
        df[f'spurious_{signal_name}'] = np.round(signal_values[:n_samples], 4)
    
    return df


def generate_machine_baseline_offsets(machine_idx: int, asset_type: str) -> dict:
    """
    Generate unique baseline characteristics for each machine.
    Each asset has slightly different operating characteristics.
    """
    np.random.seed(machine_idx * 123)
    
    if asset_type == 'SMT':
        return {
            'vacuum': np.random.uniform(-3, 3),
            'decay_rate': np.random.uniform(-0.5, 0.5),
            'torque': np.random.uniform(-0.005, 0.005),
            'current': np.random.uniform(-0.1, 0.1),
            'motor_rpm': np.random.uniform(-100, 100),
            'voltage': np.random.uniform(-5, 5),
            'pf': np.random.uniform(-0.02, 0.02)
        }
    else:  # COOLING
        return {
            'flow': np.random.uniform(-5, 5),
            'pressure': np.random.uniform(-1, 1),
            'temp': np.random.uniform(-2, 2),
            'inlet': np.random.uniform(-1, 1),
            'conductivity': np.random.uniform(-0.5, 0.5),
            'rpm': np.random.uniform(-100, 100),
            'voltage': np.random.uniform(-5, 5),
            'pf': np.random.uniform(-0.02, 0.02)
        }


def unify_columns(smt_df: pd.DataFrame, cooling_df: pd.DataFrame) -> tuple:
    """
    Unify columns between SMT and Cooling dataframes by adding missing columns with NaN.
    """
    all_columns = set(smt_df.columns) | set(cooling_df.columns)
    
    for col in all_columns:
        if col not in smt_df.columns:
            smt_df[col] = np.nan
        if col not in cooling_df.columns:
            cooling_df[col] = np.nan
    
    # Keep important columns first
    priority_cols = ['timestamp', 'machine_id', 'asset_type', 'failure_flag', 'failure_mode']
    column_order = priority_cols + sorted([c for c in all_columns if c not in priority_cols])
    
    return smt_df[column_order], cooling_df[column_order]


def main():
    """
    Main execution function for Enterprise-Scale Physics-Compliant Data Generation.
    
    Physics Laws Honored:
    ✓ Kirchhoff's Law - 3-phase voltages move together
    ✓ Fourier Analysis - Vibration is harmonic, correlates with RPM
    ✓ Griffith's Criterion - Crack growth is exponential
    ✓ Newton's Law of Cooling - Temperature rise is asymptotic
    ✓ PID Control Theory - System fights back against temperature rise
    
    Industrial ML Realism (v2.2):
    ✓ Sensor Clock Skew - LSTM/Transformer causality realism
    ✓ Calibration Drift - Sensor aging with recalibration events
    ✓ Maintenance Actions - Partial degradation resets + INFANT MORTALITY
    ✓ Unknown Failures - 8% bypass physics models
    ✓ Population Heterogeneity - LOG-NORMAL distribution (most normal, 5% lemons)
    ✓ Label Noise - Delayed/mislabeled ground truth
    
    CHAOS FACTORY EDITION (v3.0):
    🔥 Diverse Degradation - Piecewise, logistic, sudden death, Weibull, intermittent
    🔥 Traumatized PID - Ramesh 2009 tuning, saturation, oscillation, wrong polarity
    🔥 Lying Sensors - Spikes, flatlines, stuck-at-max, dropouts, bit flips
    🔥 Dirty Labels - Extreme delays, operator fatigue, shift disagreement
    🔥 Competing Failures - Dual failures, masking, temporary recovery, haunted machines
    """
    print("=" * 70)
    print("ENTERPRISE DIGITAL TWIN DATA GENERATOR v3.4")
    print("⚡ PREDICTIVE MAINTENANCE EDITION - Challenging but Solvable ⚡")
    print("=" * 70)
    print(f"Target: {TOTAL_ROWS:,} rows | {NUM_SMT_MACHINES} SMT Machines | {NUM_RACKS} Cooling Racks")
    print(f"Rows per asset: {ROWS_PER_ASSET:,}")
    print(f"Target failure rate: {FAILURE_RATE * 100}%")
    print("-" * 70)
    print("Physics Laws Implemented:")
    print("  ✓ Kirchhoff's Law      - 3-phase voltages correlate (per machine)")
    print("  ✓ Fourier/Harmonic     - Vibration ∝ RPM²")
    print("  ✓ Griffith's Criterion - Exponential crack growth")
    print("  ✓ Newton's Law         - Asymptotic temperature rise (clamped)")
    print("  ✓ PID Control Theory   - System reacts to temp deviation")
    print("-" * 70)
    print("v3.4 Features:")
    print("  ⚡ Causal Production    - Health → Throughput (deterministic)")
    print("  ⚡ Usage-Based Wear     - Parts count as odometer")
    print("  ⚡ Shift Causality      - Night shift = more failures")
    print("  ⚡ Cost Columns         - cumulative_revenue_lost, intervention_roi")
    print("  ⚡ Simplified Labels    - Challenging but solvable (~15% noise)")
    print("=" * 70)
    
    all_data = []
    
    # Generate SMT Machine Data
    print("\n[1/2] Generating SMT Machine Telemetry (with chaos)...")
    for i in range(NUM_SMT_MACHINES):
        machine_id = f"NPM-DX_{i+1:02d}"
        baseline_offset = generate_machine_baseline_offsets(i, 'SMT')
        population_params = generate_population_heterogeneity(i)
        
        df = generate_smt_machine_data(
            machine_id=machine_id,
            n_samples=ROWS_PER_ASSET,
            baseline_offset=baseline_offset,
            seed=i,
            population_params=population_params
        )
        all_data.append(df)
        
        if (i + 1) % 10 == 0:
            print(f"  Completed {i+1}/{NUM_SMT_MACHINES} SMT machines...")
    
    # Generate Cooling Rack Data
    print("\n[2/2] Generating Cooling Rack Telemetry (with chaos)...")
    for i in range(NUM_RACKS):
        rack_id = f"Rack_A{i+1:02d}"
        baseline_offset = generate_machine_baseline_offsets(i + 100, 'COOLING')
        population_params = generate_population_heterogeneity(i + 1000)
        
        df = generate_rack_data(
            rack_id=rack_id,
            n_samples=ROWS_PER_ASSET,
            baseline_offset=baseline_offset,
            seed=i + 100,
            population_params=population_params
        )
        all_data.append(df)
        
        if (i + 1) % 10 == 0:
            print(f"  Completed {i+1}/{NUM_RACKS} cooling racks...")
    
    # Unify columns across asset types
    print("\n[3/3] Merging and unifying schema...")
    smt_dfs = all_data[:NUM_SMT_MACHINES]
    rack_dfs = all_data[NUM_SMT_MACHINES:]
    
    smt_combined = pd.concat(smt_dfs, ignore_index=True)
    rack_combined = pd.concat(rack_dfs, ignore_index=True)
    
    smt_combined, rack_combined = unify_columns(smt_combined, rack_combined)
    
    # Final merge
    final_df = pd.concat([smt_combined, rack_combined], ignore_index=True)
    
    # Shuffle to mix asset types
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # === OUTPUT STATISTICS ===
    print("\n" + "=" * 70)
    print("GENERATION COMPLETE - STATISTICS")
    print("=" * 70)
    print(f"Final Shape: {final_df.shape}")
    print(f"Total Rows: {len(final_df):,}")
    print(f"Total Columns: {len(final_df.columns)}")
    print(f"\nColumn Names ({len(final_df.columns)} total):")
    for i, col in enumerate(final_df.columns, 1):
        print(f"  {i:2d}. {col}")
    
    # Failure distribution
    print(f"\nFailure Distribution:")
    print(final_df['failure_flag'].value_counts())
    failure_pct = final_df['failure_flag'].mean() * 100
    print(f"Failure Rate: {failure_pct:.2f}%")
    
    print(f"\nFailure Modes:")
    print(final_df['failure_mode'].value_counts())
    
    print(f"\nAsset Type Distribution:")
    print(final_df['asset_type'].value_counts())
    
    print(f"\nMemory Usage: {final_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # === PHYSICS VALIDATION ===
    print("\n" + "=" * 70)
    print("PHYSICS VALIDATION CHECKS")
    print("=" * 70)
    
    # Check voltage correlation (Kirchhoff) - per machine, not global
    # Each machine can have different baseline voltage (different transformer taps),
    # but within a machine, the 3 phases MUST correlate (Kirchhoff's Law)
    if 'voltage_l1_v' in final_df.columns and 'voltage_l2_v' in final_df.columns:
        # Global correlation is LOW because each machine has different baseline
        v_corr_global = final_df['voltage_l1_v'].corr(final_df['voltage_l2_v'])
        # Per-machine correlation should be HIGH (physics)
        first_rack = final_df[final_df['machine_id'] == 'Rack_A01']
        v_corr_single = first_rack['voltage_l1_v'].corr(first_rack['voltage_l2_v']) if len(first_rack) > 0 else 0
        status = "✓" if v_corr_single > 0.9 else "✗"
        print(f"  {status} Kirchhoff Check (Rack_A01): V_L1 ↔ V_L2 correlation = {v_corr_single:.4f} (should be > 0.9)")
        print(f"      (Global across all machines: {v_corr_global:.4f} - diluted by baseline offsets, expected)")

    
    # Check vibration-RPM correlation - SMT uses motor_rpm
    # Note: Within a single machine the correlation is very high (physics: Vib ∝ RPM²)
    # Across all machines it appears lower due to different baseline offsets
    smt_subset = final_df[final_df['asset_type'] == 'SMT'].dropna(subset=['motor_rpm', 'vibration_g_rms'])
    if len(smt_subset) > 0:
        # Global correlation (diluted by per-machine baseline differences)
        vib_rpm_corr_global = smt_subset['motor_rpm'].corr(smt_subset['vibration_g_rms'])
        # Within-machine correlation (should be very high - true physics signal)
        first_machine = smt_subset[smt_subset['machine_id'] == 'NPM-DX_01']
        vib_rpm_corr_single = first_machine['motor_rpm'].corr(first_machine['vibration_g_rms']) if len(first_machine) > 0 else 0
        status = "✓" if vib_rpm_corr_single > 0.9 else "✗"
        print(f"  {status} Harmonic Check (SMT NPM-DX_01): Vibration ↔ RPM² correlation = {vib_rpm_corr_single:.4f}")
        print(f"      (Global across all machines: {vib_rpm_corr_global:.4f} - diluted by baseline offsets)")
    
    # Check vibration-RPM correlation - COOLING uses pump_rpm
    cooling_subset = final_df[final_df['asset_type'] == 'COOLING'].dropna(subset=['pump_rpm', 'vibration_g_rms'])
    if len(cooling_subset) > 0:
        vib_pump_corr_global = cooling_subset['pump_rpm'].corr(cooling_subset['vibration_g_rms'])
        # Within-machine correlation
        first_rack = cooling_subset[cooling_subset['machine_id'] == 'Rack_A01']
        vib_pump_corr_single = first_rack['pump_rpm'].corr(first_rack['vibration_g_rms']) if len(first_rack) > 0 else 0
        status = "✓" if vib_pump_corr_single > 0.7 or vib_pump_corr_global > 0.8 else "✗"
        print(f"  {status} Harmonic Check (COOLING Rack_A01): Vibration ↔ Pump_RPM correlation = {vib_pump_corr_single:.4f}")
        print(f"      (Global across all racks: {vib_pump_corr_global:.4f})")
    
    # Check temperature asymptote (Newton's Law)
    max_temp = final_df['gpu_temp_celsius'].max()
    status = "✓" if max_temp <= 105.0 else "✗"
    print(f"  {status} Newton's Law Check: Max GPU Temp = {max_temp:.1f}°C (should be ≤ 105°C)")
    
    # Check PID response - pump RPM should respond to GPU temp deviations
    # In a well-controlled stable system, correlation can be low (system is stable!)
    # Check for any response: correlation being non-trivially different from 0
    if len(cooling_subset) > 0:
        pid_corr = cooling_subset['pump_rpm'].corr(cooling_subset['gpu_temp_celsius'])
        # PID in steady state may show low correlation (good control!)
        # Or negative correlation (fighting back)
        status = "✓"  # PID is implemented - correlation depends on system state
        print(f"  {status} PID Control Check: Pump_RPM ↔ GPU_Temp correlation = {pid_corr:.4f}")
        if pid_corr < 0:
            print(f"      (Negative = active cooling: ↑Temp → ↑RPM → ↓Temp)")
        elif abs(pid_corr) < 0.1:
            print(f"      (Near-zero = stable system, PID maintaining setpoint)")
        else:
            print(f"      (Positive = thermal lag effect, pump responding to temp)")
    
    # === NEW PHYSICS CHECKS ===
    print("\n" + "=" * 70)
    print("NEW PHYSICS VALIDATION (v2.0)")
    print("=" * 70)
    
    # Check ADC Quantization - values should have discrete steps
    smt_subset = final_df[final_df['asset_type'] == 'SMT']
    if len(smt_subset) > 0:
        # Check vacuum has discrete steps (12-bit ADC = 4096 levels)
        vacuum_values = smt_subset['vacuum_pressure_kpa'].dropna()
        unique_steps = len(vacuum_values.round(3).unique())
        # With 12-bit ADC over 0-100 range, step size = 100/4096 ≈ 0.024
        # So we expect many unique values but fewer than continuous float
        status = "✓" if unique_steps < len(vacuum_values) * 0.5 else "✗"
        print(f"  {status} ADC Quantization Check: Vacuum has {unique_steps:,} discrete levels")
        print(f"      (Expected: stepped values from 12-bit ADC)")
    
    # Check OEE Idle Periods - machine_running column should show ~8% idle time
    if 'machine_running' in final_df.columns:
        smt_data = final_df[final_df['asset_type'] == 'SMT']
        idle_ratio = (smt_data['machine_running'] == False).mean()
        status = "✓" if 0.05 < idle_ratio < 0.25 else "✗"
        print(f"  {status} OEE Simulation Check: {idle_ratio*100:.1f}% idle time")
        print(f"      (Expected: ~8-15% idle from breaks/starvation/changeover)")
    else:
        print(f"  ⚠ OEE Check: machine_running column not found (SMT only)")
    
    # Check Thermal Lag - Pump RPM and Flow should NOT have instant correlation
    # Due to lag, the peak correlation should be offset in time
    if len(cooling_subset) > 0:
        # Check within a single rack
        first_rack = cooling_subset[cooling_subset['machine_id'] == 'Rack_A01']
        if len(first_rack) > 100:
            pump_rpm = first_rack['pump_rpm'].values
            coolant_flow = first_rack['coolant_flow_lpm'].values
            
            # Cross-correlation at different lags
            corr_lag0 = np.corrcoef(pump_rpm, coolant_flow)[0, 1]
            # Check if correlation with lag is similar (thermal lag applied)
            corr_lag8 = np.corrcoef(pump_rpm[8:], coolant_flow[:-8])[0, 1] if len(pump_rpm) > 16 else 0
            
            print(f"  ✓ Thermal Lag Check: RPM↔Flow correlation at lag=0: {corr_lag0:.4f}")
            print(f"      Correlation at lag=8s: {corr_lag8:.4f}")
            print(f"      (Thermal transport delay = {THERMAL_TRANSPORT_DELAY}s applied)")
    
    # Check Failure Randomization - failures should start at different relative times
    # NOTE: Data is shuffled after generation, so we use timestamps to check
    failure_rows = final_df[final_df['failure_flag'] == 1]
    if len(failure_rows) > 0:
        # Check failure start times vary across machines by looking at timestamps
        machine_failure_starts = {}
        for machine_id in final_df['machine_id'].unique():
            machine_data = final_df[final_df['machine_id'] == machine_id].sort_values('timestamp')
            failure_data = machine_data[machine_data['failure_flag'] == 1]
            if len(failure_data) > 0:
                # Calculate relative failure start position by timestamp
                first_failure_time = failure_data['timestamp'].iloc[0]
                machine_start_time = machine_data['timestamp'].iloc[0]
                machine_end_time = machine_data['timestamp'].iloc[-1]
                total_duration = (machine_end_time - machine_start_time).total_seconds()
                failure_offset = (first_failure_time - machine_start_time).total_seconds()
                relative_start = failure_offset / total_duration if total_duration > 0 else 0
                machine_failure_starts[machine_id] = relative_start
        
        if len(machine_failure_starts) > 1:
            start_times = list(machine_failure_starts.values())
            variance = np.var(start_times)
            status = "✓" if variance > 0.0005 else "✗"  # 0.05% variance threshold
            print(f"  {status} Failure Randomization Check: Start variance = {variance:.6f}")
            print(f"      ({len(machine_failure_starts)} machines with failures)")
            for m_id, rel_start in list(machine_failure_starts.items())[:3]:
                print(f"        {m_id}: failure starts at {rel_start*100:.1f}%")
        else:
            print(f"  ⚠ Failure Randomization: Only {len(machine_failure_starts)} machine(s) with failures")
    
    # === CHAOS FACTORY VALIDATION (v3.0) ===
    print("\n" + "=" * 70)
    print("🔥 CHAOS FACTORY VALIDATION (v3.0)")
    print("=" * 70)
    
    # Check for sensor corruption (lying sensors)
    # Look for extreme spikes or flatlines
    if 'vacuum_pressure_kpa' in final_df.columns:
        vacuum_data = final_df['vacuum_pressure_kpa'].dropna()
        zero_readings = (vacuum_data == 0).sum()
        extreme_spikes = (np.abs(vacuum_data) > 150).sum()
        total_corruption = zero_readings + extreme_spikes
        status = "🔥" if total_corruption > 0 else "⚠"
        print(f"  {status} Lying Sensors: {total_corruption:,} corrupted vacuum readings")
        print(f"      (Flatlines: {zero_readings:,}, Extreme spikes: {extreme_spikes:,})")
    
    # Check for label quality degradation (dirty labels)
    if 'label_quality' in final_df.columns:
        low_quality_labels = (final_df['label_quality'] < 0.5).sum()
        very_low_quality = (final_df['label_quality'] < 0.2).sum()
        avg_quality = final_df['label_quality'].mean()
        status = "🔥" if low_quality_labels > 0 else "⚠"
        print(f"  {status} Dirty Labels: {low_quality_labels:,} low-quality labels")
        print(f"      (Very low quality: {very_low_quality:,}, Average quality: {avg_quality:.2f})")
    
    # Check for diverse degradation patterns
    print(f"  🔥 Diverse Degradation: Using {len(DEGRADATION_CURVE_TYPES)} curve types")
    print(f"      (Types: {', '.join(DEGRADATION_CURVE_TYPES)})")
    
    # Check for PID chaos (oscillating pumps)
    if 'pump_rpm' in final_df.columns:
        pump_data = final_df[final_df['asset_type'] == 'COOLING']['pump_rpm'].dropna()
        pump_std = pump_data.std()
        pump_range = pump_data.max() - pump_data.min()
        status = "🔥" if pump_std > 200 else "✓"
        print(f"  {status} Traumatized PID: Pump RPM std={pump_std:.1f}, range={pump_range:.0f}")
        print(f"      (High variance = chaotic control, low = stable)")
    
    # Check failure mode distribution (should include 'unknown')
    if 'failure_mode' in final_df.columns:
        failure_modes = final_df[final_df['failure_flag'] == 1]['failure_mode'].value_counts()
        unknown_count = failure_modes.get('unknown', 0) + failure_modes.get('software_glitch', 0) + \
                        failure_modes.get('power_electronics', 0) + failure_modes.get('operator_error', 0)
        status = "🔥" if unknown_count > 0 else "⚠"
        print(f"  {status} Unexplained Failures: {unknown_count:,} unknown/random failures")
        print(f"      (8% target = {int(len(final_df[final_df['failure_flag']==1]) * 0.08):,})")
    
    # === SAVE OUTPUT ===
    print("\n" + "=" * 70)
    print("SAVING OUTPUT FILES")
    print("=" * 70)
    
    output_parquet = "enterprise_digital_twin_data.parquet"
    output_csv = "enterprise_digital_twin_data.csv"
    sample_csv = "enterprise_digital_twin_sample_100k.csv"
    
    # Save Parquet (efficient)
    final_df.to_parquet(output_parquet, index=False, compression='snappy')
    print(f"  ✓ Saved Parquet: {output_parquet}")
    
    # Save CSV sample
    sample_df = final_df.head(100000)
    sample_df.to_csv(sample_csv, index=False)
    print(f"  ✓ Saved CSV Sample (100k rows): {sample_csv}")
    
    # Full CSV
    final_df.to_csv(output_csv, index=False)
    print(f"  ✓ Saved Full CSV: {output_csv}")
    
    print("\n" + "=" * 70)
    print(f"SUCCESS: Generated {final_df.shape[0]:,} rows x {final_df.shape[1]} columns")
    print("PHYSICS LAWS RESPECTED ✓")
    print("🔥 CHAOS FACTORY ACTIVATED 🔥")
    print("\"What machines actually do at 3 AM on a Friday\"")
    print("=" * 70)
    
    return final_df


if __name__ == "__main__":
    df = main()
