"""Temporary script to update Domain A __init__.py files."""
import pathlib

def write_init(path, docstring, imports):
    lines = [f'"""{docstring}"""', '', 'from .core import (']
    for imp in imports:
        lines.append(f'    {imp},')
    lines.append(')')
    lines.append('')
    lines.append('__all__ = [')
    for imp in imports:
        lines.append(f'    "{imp}",')
    lines.append(']')
    lines.append('')
    pathlib.Path(path).write_text('\n'.join(lines), encoding='utf-8')
    print(f'OK {path}')

write_init('survivorship_twin/pharmacogenomics/__init__.py',
    'Pharmacogenomic decision-support for treatment personalisation.',
    ['DrugGeneResult','DoseRecommendation','InteractionResult','MetabolizerPhenotyper',
     'DrugGeneInteractor','DoseOptimiser','GenotypeRiskEstimator','PolypharmacyChecker','PGxFeatureVector'])

write_init('survivorship_twin/biomarkers/__init__.py',
    'Longitudinal biomarker tracking and composite index computation.',
    ['BiomarkerReading','AlertLevel','ChangePoint','CompositeIndex','LiquidBiopsySample',
     'BiomarkerTracker','ChangePointDetector','ReferenceRangeEngine',
     'CompositeIndexCalculator','LiquidBiopsyTracker','BiomarkerOutcomeModeller'])

write_init('survivorship_twin/comorbidity/__init__.py',
    'Multi-morbidity modelling and comorbidity-adjusted prognostication.',
    ['ComorbidityCategory','ComorbidityResult','FrailtyResult',
     'CharlsonCalculator','ElixhauserCalculator','ICDComorbidityMapper',
     'ComorbidityGraph','AdjustedPrognosisEngine','FrailtyIndexer','GeriatricAssessment'])

write_init('survivorship_twin/radiomics/__init__.py',
    'Quantitative imaging feature extraction for radiology integration.',
    ['RadiomicsResult','DeltaRadiomicsResult','DicomIngester','NiftiIngester',
     'ShapeExtractor','TextureExtractor','WaveletExtractor',
     'DeltaRadiomicsEngine','RadiomicsFeatureVector'])

write_init('survivorship_twin/digital_pathology/__init__.py',
    'Whole-slide image analysis and spatial biology integration.',
    ['Tile','CellDetection','TILResult','TMEProfile',
     'WSITiler','TILScorer','MitosisDetector','TMEProfiler',
     'StainNormaliser','PathologyReportParser'])

write_init('survivorship_twin/clinical_trials/__init__.py',
    'Clinical trial matching and enrolment decision-support.',
    ['EligibilityCriterion','TrialRecord','MatchResult','ConsentRecord','FollowUpSchedule',
     'EligibilityEvaluator','TrialMatcher','SlotTracker','ConsentManager',
     'PostTrialSurveillance','TrialFeatureVector'])

write_init('survivorship_twin/adverse_events/__init__.py',
    'Adverse event grading, toxicity prediction, and dose-modification support.',
    ['AdverseEvent','ToxicityBurden','DoseModification',
     'CTCAEGrader','ToxicityForecaster','DoseModificationAdvisor',
     'PROCTCAELinker','ToxicityBurdenScorer','SafetySignalDetector'])
