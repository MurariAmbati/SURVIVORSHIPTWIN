"""Temporary script to update Domain B + C + D __init__.py files."""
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

# Domain B
write_init('survivorship_twin/symptom_management/__init__.py',
    'Symptom assessment, clustering, and management recommendation engine.',
    ['SymptomEntry','SymptomCluster','ManagementRecommendation',
     'ESASTracker','PROCTCAEMapper','SymptomClusterAnalyser',
     'InterventionRecommender','SymptomBurdenCalculator','SymptomFeatureVector'])

write_init('survivorship_twin/mental_health/__init__.py',
    'Psycho-oncology screening, distress tracking, and resilience modelling.',
    ['DistressScreening','PHQ9Result','GAD7Result','ResilienceProfile',
     'FearOfRecurrenceResult','PTSDResult',
     'DistressThermometer','PHQ9Screener','GAD7Screener','FCRIAssessor',
     'PCPTSDScreener','ResilienceModeller','DistressTrajectory',
     'MentalHealthFeatureVector'])

write_init('survivorship_twin/nutrition/__init__.py',
    'Nutritional assessment, dietary tracking, and intervention planning.',
    ['NutrientIntake','MalnutritionScreening','DietaryPlan',
     'PGSGAScorer','CalorieProteinCalculator','DietQualityIndex',
     'MicronutrientScreener','NutritionFeatureVector'])

write_init('survivorship_twin/physical_activity/__init__.py',
    'Physical activity monitoring, exercise prescription, and cardiorespiratory modelling.',
    ['ActivityLog','FitnessAssessment','ExercisePrescription',
     'ActivityTracker','FitnessAssessor','ExercisePrescriber',
     'DeconditioningEstimator','PhysicalActivityFeatureVector'])

write_init('survivorship_twin/sexual_health/__init__.py',
    'Sexual health assessment, treatment impact modelling, and intervention planning.',
    ['SexualHealthScreening','FertilityRisk','SexualHealthIntervention',
     'PROMISSexualFunctionScorer','FertilityRiskAssessor',
     'TreatmentImpactModeller','SexualHealthInterventionRecommender',
     'SexualHealthFeatureVector'])

write_init('survivorship_twin/pediatric/__init__.py',
    'Pediatric/AYA survivorship: growth modelling, neurodevelopmental tracking, transition.',
    ['GrowthMeasurement','NeurodevelopmentalResult','TransitionReadiness',
     'GrowthTracker','LateEffectsScreener','NeurodevelopmentalTracker',
     'TransitionReadinessAssessor','PediatricFeatureVector'])

write_init('survivorship_twin/palliative/__init__.py',
    'Palliative needs assessment, symptom palliation, and advance care planning.',
    ['PalliativeNeedScreening','AdvanceDirective','PrognosticEstimate',
     'SPICTScreener','PalliativePerformanceScale','PalliativePrognosticIndex',
     'GoalsOfCareTracker','SymptomPalliationScorer','PalliativeFeatureVector'])
