"""
Reducing Citation Hallucinations in Large Language Models using RLVR (GRPO).

Implements:
1. Baseline paper (Goyal, Stanford): Deterministic Citation-Existence Verifier
   (CrossRef + OpenAlex) + GRPO + LoRA + Six-Part Reward-Hacking Audit.
2. Novelty (Relevance-Aware RLVR): Semantic relevance scoring between the
   medical query / claiming sentence and the verified paper's real title &
   abstract to prevent off-topic canonical citation drift.
"""

__version__ = "1.0.0"
