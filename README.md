# SurvivorshipTwin

**Open Post-Treatment Cancer Digital Twin for Recurrence, Late Effects, and Long-Term Quality-of-Life Forecasting**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

---

## Overview

SurvivorshipTwin is a multimodal longitudinal post-treatment state model that fuses disease biology, treatment exposure, patient-reported outcomes, functional status, and care-experience data into a shared **survivor state**, then forecasts:

- **Recurrence trajectories** — local, regional, and distant recurrence risk over 1-, 3-, 5-year horizons
- **Late-effect burden** — cardiotoxicity, bone loss, lymphedema, neuropathy, endocrine/sexual-health effects, cognitive symptoms, fatigue, mood
- **Quality-of-life outcomes** — physical, mental, and social domain recovery trajectories
- **Functional and life-impact recovery** — return to work/school, financial toxicity, ADL capacity
- **Care-plan priority flags** — monitoring prompts aligned with NCI/ASCO survivorship guidance

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     SurvivorshipTwin Architecture                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌───────────┐ │
│  │  Disease-State│ │  Treatment   │ │   Survivor   │ │ Imaging   │ │
│  │  Encoder     │ │  Exposure    │ │  Experience   │ │ (CV)      │ │
│  │  (stage,     │ │  Encoder     │ │  Encoder      │ │ Branch    │ │
│  │  subtype,    │ │  (surgery,   │ │  (HRQOL, ADL, │ │ (MRI,     │ │
│  │  biomarkers, │ │  chemo, RT,  │ │  symptoms,    │ │ histopath)│ │
│  │  genomics)   │ │  endocrine)  │ │  social, care)│ │           │ │
│  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └─────┬─────┘ │
│         │                │                │               │        │
│         └────────────────┴───────┬────────┴───────────────┘        │
│                                  │                                  │
│                    ┌─────────────▼──────────────┐                   │
│                    │   Instrument Harmonizer     │                   │
│                    │   (cross-survey latent      │                   │
│                    │    HRQOL alignment)         │                   │
│                    └─────────────┬──────────────┘                   │
│                                  │                                  │
│                    ┌─────────────▼──────────────┐                   │
│                    │   Survivor-State World      │                   │
│                    │   Model (latent state z_t   │                   │
│                    │   evolving over time)       │                   │
│                    └─────────────┬──────────────┘                   │
│                                  │                                  │
│         ┌──────────┬─────────────┼───────────┬──────────┐          │
│         ▼          ▼             ▼           ▼          ▼          │
│    ┌─────────┐┌─────────┐┌───────────┐┌─────────┐┌──────────┐    │
│    │Recurr.  ││Late-Eff. ││QoL        ││Function ││Care-Plan │    │
│    │Head     ││Head      ││Head       ││Head     ││Composer  │    │
│    └─────────┘└─────────┘└───────────┘└─────────┘└──────────┘    │
│                                                                     │
│                    ┌─────────────────────────────┐                  │
│                    │     Recovery Arc UI          │                  │
│                    │  (interactive timeline with  │                  │
│                    │   3 bands + care plan)       │                  │
│                    └─────────────────────────────┘                  │
└─────────────────────────────────────────────────────────────────────┘
```

## Scope

**First release:** Breast-cancer-first, with multi-cancer survivorship architecture.

### Data Ecosystem

| Layer | Datasets | Access |
|-------|----------|--------|
| Recurrence Core | Duke Breast Cancer MRI (n=922) | Public |
| Disease Biology | TCGA-BRCA, CPTAC-BRCA, PDC, Human Protein Atlas | Public |
| PRO Instruments | PROMIS, PRO-CTCAE | Public |
| Survivorship Impact | MEPS Cancer SAQ | Public |
| Survivorship Cohort | WHI LILAC (n=7,751) | Request |
| Population HRQOL | SEER-MHOS (through 2023) | Request |
| Care Experience | SEER-CAHPS | Request |
| AYA Survivors | AYA HOPE | Request |
| Childhood | CCSS, NCCR Data Platform | Registered |

## Installation

```bash
git clone https://github.com/YOUR_ORG/survivorship-twin.git
cd survivorship-twin
pip install -e ".[dev]"
```

## Project Structure

```
survivorship_twin/
├── config/              # YAML configs for training, data, models
├── datasets/            # Data loaders for each cohort
├── harmonization/       # Cross-instrument HRQOL alignment
├── models/
│   ├── encoders/        # Disease, treatment, experience, imaging encoders
│   ├── world_model/     # Survivor-state latent model
│   ├── heads/           # Prediction heads (recurrence, late-effects, QoL, etc.)
│   └── vision/          # Computer vision branch (MRI, histopathology)
├── questionnaires/      # PROMIS, PRO-CTCAE schema-driven intake
├── care_plan/           # Living Survivorship Care Plan composer
├── training/            # Training loops and stage orchestration
├── evaluation/          # Benchmarks, ablations, survival metrics
├── app/                 # Dash-based Recovery Arc UI
└── cli.py               # Command-line interface
```

## License

Apache License 2.0
