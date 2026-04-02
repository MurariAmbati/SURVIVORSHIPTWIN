"""Transfer learning: domain adaptation, few-shot, progressive unfreezing."""

from .core import DomainAdapter, FewShotFinetuner, ProgressiveUnfreezer, SubspaceAligner, MultiSourceTransfer, NegativeTransferDetector, CurriculumTransferEngine

__all__ = ['DomainAdapter', 'FewShotFinetuner', 'ProgressiveUnfreezer', 'SubspaceAligner', 'MultiSourceTransfer', 'NegativeTransferDetector', 'CurriculumTransferEngine']
