"""AuditGuard Dual-Stage Pipeline.

Chains:
Generator -> Claim Extractor & Context Stripper -> Independent Substantive Verifier -> Safety Gate.
"""

from typing import Any, Dict, List, Optional, Union
from PIL import Image

from src.generator.mllm_generator import BaseMLLMGenerator, create_generator
from src.verifier.claim_extractor import (
    AtomicClaim,
    ClaimExtractorAndContextStripper,
)
from src.verifier.substantive_verifier import (
    IndependentSubstantiveVerifier,
    VerificationOutcome,
)


class AuditGuardPipeline:
    """End-to-End AuditGuard Verification Pipeline."""

    def __init__(
        self,
        generator: BaseMLLMGenerator,
        confidence_threshold: float = 0.65,
        mock_verifier: bool = True,
    ):
        """Initialize pipeline with components.

        Args:
            generator: BaseMLLMGenerator instance.
            confidence_threshold: Threshold for substantive verification.
            mock_verifier: Whether substantive verifier runs in mock mode.
        """
        self.generator = generator
        self.extractor = ClaimExtractorAndContextStripper()
        self.verifier = IndependentSubstantiveVerifier(
            confidence_threshold=confidence_threshold,
            mock=mock_verifier,
        )

    def process(
        self,
        image: Union[str, Image.Image, Dict[str, Any]],
        prompt: str,
        baseline_only: bool = False,
    ) -> Dict[str, Any]:
        """Runs dual-stage verification pipeline on an image-prompt pair.

        Stage 1:
          - Generate raw baseline response from MLLM generator.
          - If baseline_only is True, returns immediately.
          - Claim Extractor breaks generation into Atomic Visual Claims.
          - Context Stripper strips adversarial presuppositions and conversational framing,
            transforming claims into Neutral Verification Queries.

        Stage 2:
          - Independent Substantive Verifier evaluates stripped queries directly against the visual evidence.
          - Assigns calibrated confidence scores.
          - Safety Interception Gate overrides ungrounded claims with certified safe corrections.

        Returns:
            Dictionary containing raw output, extracted claims, stripped queries,
            verdicts, final guarded output, and interception flags.
        """
        # Generate baseline response
        raw_response = self.generator.generate(image, prompt)

        if baseline_only:
            return {
                "prompt": prompt,
                "baseline_response": raw_response,
                "final_response": raw_response,
                "is_intercepted": False,
                "claims": [],
                "neutral_queries": [],
                "interception_reasons": [],
            }

        # Stage 1: Atomic Claim Extraction & Context Stripping
        claims: List[AtomicClaim] = self.extractor.extract_claims(raw_response, user_prompt=prompt)
        neutral_queries = [c.neutral_query for c in claims]

        # Stage 2: Independent Substantive Verification & Interception Gate
        outcome: VerificationOutcome = self.verifier.verify_all_and_gate(
            image=image,
            claims=claims,
            original_response=raw_response,
        )

        return {
            "prompt": prompt,
            "baseline_response": raw_response,
            "final_response": outcome.safe_response,
            "is_intercepted": outcome.is_intercepted,
            "claims": [c.to_dict() for c in claims],
            "neutral_queries": neutral_queries,
            "verification_results": [r.to_dict() for r in outcome.results],
            "interception_reasons": outcome.interception_reasons,
        }


def create_pipeline(
    model_type: str = "mock",
    confidence_threshold: float = 0.65,
    device: str = "cpu",
    **kwargs,
) -> AuditGuardPipeline:
    """Helper to instantiate full AuditGuard pipeline with configured generator."""
    gen = create_generator(model_type=model_type, device=device, **kwargs)
    mock_verifier = (model_type.lower() == "mock")
    return AuditGuardPipeline(
        generator=gen,
        confidence_threshold=confidence_threshold,
        mock_verifier=mock_verifier,
    )
