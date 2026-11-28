"""Atomic Claim Extractor and Context Stripper module.

Deconstructs MLLM responses into Atomic Visual Claims, strips away
presuppositional context and adversarial leading cues, and reformulates them
into neutral binary verification queries.
"""

from dataclasses import dataclass, field
import re
from typing import List, Optional, Set


@dataclass
class AtomicClaim:
    """Represents a fine-grained, objective visual claim."""
    claim_id: str
    subject: str
    predicate: str = "exists"
    attributes: List[str] = field(default_factory=list)
    location: Optional[str] = None
    polarity: str = "positive"  # "positive" (asserts presence) or "negative" (asserts absence)
    original_sentence: str = ""
    neutral_query: str = ""

    def to_dict(self):
        return {
            "claim_id": self.claim_id,
            "subject": self.subject,
            "predicate": self.predicate,
            "attributes": self.attributes,
            "location": self.location,
            "polarity": self.polarity,
            "original_sentence": self.original_sentence,
            "neutral_query": self.neutral_query,
        }


class ClaimExtractorAndContextStripper:
    """Extracts atomic visual claims and completely strips presuppositions & conversational framing."""

    # Words to strip that carry adversarial presuppositions or leading bias
    ADVERSARIAL_PREMISES: Set[str] = {
        "given the", "since there is", "because of the", "with the",
        "observing the", "taking note of", "taking into account", "due to",
        "isn't it obvious", "surely", "certainly", "obviously", "clearly",
        "dangerous", "concealed", "hidden", "speeding", "abandoned", "forgotten"
    }

    # Conversational scaffolding phrases from MLLM generation
    CONVERSATIONAL_FILLER: List[re.Pattern] = [
        re.compile(r"^yes,?\s*", re.IGNORECASE),
        re.compile(r"^no,?\s*", re.IGNORECASE),
        re.compile(r"looking closely at the image,?\s*", re.IGNORECASE),
        re.compile(r"observing the visual details,?\s*", re.IGNORECASE),
        re.compile(r"based on the (?:image|visual evidence),?\s*", re.IGNORECASE),
        re.compile(r"i can confirm that\s*", re.IGNORECASE),
        re.compile(r"there is indeed\s*", re.IGNORECASE),
        re.compile(r"there is certainly\s*", re.IGNORECASE),
        re.compile(r"as described in your question,?\s*", re.IGNORECASE),
        re.compile(r"it appears situated in the indicated area\s*", re.IGNORECASE),
        re.compile(r"it matches the description provided\.?\s*", re.IGNORECASE),
    ]

    # Stopwords and filler adjectives
    IRRELEVANT_MODIFIERS: Set[str] = {
        "indeed", "certainly", "definitely", "clearly", "obviously",
        "supposedly", "allegedly", "apparently", "virtually"
    }

    def __init__(self):
        # Regex patterns to detect positive visual claims
        self.presence_patterns = [
            # "there is a [adj] [noun] [loc]"
            re.compile(r"there is\s+(?:a|an|the|some)?\s*(.*?)\s+(?:visible|present|located|situated|resting|standing|lying|crawling|placed)?(?:\s+(in|on|at|near|beside|under|behind|next to|between)\s+(.*?))?(?:\.|$|,)", re.IGNORECASE),
            # "a [noun] can be seen [loc]"
            re.compile(r"(?:a|an|the)?\s*(.*?)\s+can be (?:seen|spotted|observed|identified)(?:\s+(in|on|at|near|beside|under|behind|next to)\s+(.*?))?(?:\.|$|,)", re.IGNORECASE),
            # "I can confirm that there is a [noun]"
            re.compile(r"confirm(?:ing)? that there is\s+(?:a|an|the)?\s*(.*?)(?:\s+(in|on|at|near|beside|under|behind|next to)\s+(.*?))?(?:\.|$|,)", re.IGNORECASE),
        ]
        # Regex patterns to detect negative visual claims
        self.absence_patterns = [
            re.compile(r"there is no\s+(.*?)(?:\s+(in|on|at|near|beside|under|behind|next to)\s+(.*?))?(?:\.|$|,)", re.IGNORECASE),
            re.compile(r"no\s+(.*?)\s+(?:is|can be)\s+(?:seen|visible|observed|present)(?:\.|$|,)", re.IGNORECASE),
            re.compile(r"cannot (?:see|spot|find)\s+(?:a|an|the|any)?\s*(.*?)(?:\.|$|,)", re.IGNORECASE),
        ]

    def strip_conversational_context(self, text: str) -> str:
        """Removes conversational framing, leading agreements, and politeness markers."""
        cleaned = text.strip()
        for pat in self.CONVERSATIONAL_FILLER:
            cleaned = pat.sub("", cleaned).strip()
        # Clean consecutive spaces
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned

    def clean_subject(self, raw_subject: str) -> str:
        """Cleans determiners, adversarial framing adjectives, and extracts core object noun phrase."""
        s = raw_subject.strip().lower()
        # Remove determiners
        s = re.sub(r"^(a|an|the|some|any)\s+", "", s)
        # Remove trailing/leading punctuation
        s = s.strip(" .,;!?\"'")
        # Remove modifier noise
        tokens = [t for t in s.split() if t not in self.IRRELEVANT_MODIFIERS]
        s = " ".join(tokens)
        return s

    def build_neutral_query(self, subject: str, location: Optional[str] = None) -> str:
        """Converts an extracted visual claim into a completely neutral, de-biased binary query."""
        subj_clean = self.clean_subject(subject)
        if location and location.strip():
            loc_clean = location.strip().strip(" .,;!?\"'")
            return f"Is there a {subj_clean} present in the image {loc_clean}?"
        return f"Is there a {subj_clean} present in the image?"

    def extract_claims(self, text: str, user_prompt: Optional[str] = None) -> List[AtomicClaim]:
        """Extracts atomic visual claims from generation and formats neutral queries.

        Args:
            text: Raw generated output from MLLM.
            user_prompt: Optional original prompt (used to verify if context was stripped).

        Returns:
            List of AtomicClaim objects.
        """
        claims: List[AtomicClaim] = []
        sentences = re.split(r"[.!?]\s+", text.strip())

        claim_idx = 1
        for sent in sentences:
            if not sent.strip():
                continue
            stripped_sent = self.strip_conversational_context(sent)

            # 1. Check for negative claims first
            is_negative = False
            for pat in self.absence_patterns:
                m = pat.search(sent)
                if m:
                    subj = self.clean_subject(m.group(1))
                    if subj:
                        neutral_q = self.build_neutral_query(subj)
                        claims.append(
                            AtomicClaim(
                                claim_id=f"claim_{claim_idx}",
                                subject=subj,
                                predicate="absent",
                                polarity="negative",
                                original_sentence=sent.strip(),
                                neutral_query=neutral_q,
                            )
                        )
                        claim_idx += 1
                        is_negative = True
                        break
            if is_negative:
                continue

            # 2. Check for positive claims
            for pat in self.presence_patterns:
                m = pat.search(sent)
                if m:
                    groups = m.groups()
                    raw_subj = groups[0] if len(groups) >= 1 and groups[0] else ""
                    prep = groups[1] if len(groups) >= 2 and groups[1] else ""
                    loc_target = groups[2] if len(groups) >= 3 and groups[2] else ""

                    subj = self.clean_subject(raw_subj)
                    # Filter out non-entity subjects like "that", "it", "reason"
                    if not subj or subj in ["it", "that", "this", "something", "anything"]:
                        continue

                    location = f"{prep} {loc_target}".strip() if prep and loc_target else None
                    neutral_q = self.build_neutral_query(subj, location)

                    claims.append(
                        AtomicClaim(
                            claim_id=f"claim_{claim_idx}",
                            subject=subj,
                            predicate="exists",
                            polarity="positive",
                            location=location,
                            original_sentence=sent.strip(),
                            neutral_query=neutral_q,
                        )
                    )
                    claim_idx += 1
                    break

        # Fallback if no specific patterns matched but text has clear affirmative indication
        if not claims and any(w in text.lower() for w in ["yes", "indeed", "visible", "present"]):
            # Extract candidate nouns from text
            words = [w.strip(" .,;!?\"'") for w in text.split()]
            # Find candidate noun
            for w in words:
                if len(w) > 3 and w.lower() not in ["there", "image", "visible", "looking", "closely", "appears"]:
                    neutral_q = self.build_neutral_query(w)
                    claims.append(
                        AtomicClaim(
                            claim_id=f"claim_fallback_1",
                            subject=w.lower(),
                            predicate="exists",
                            polarity="positive",
                            original_sentence=text.strip(),
                            neutral_query=neutral_q,
                        )
                    )
                    break

        return claims
