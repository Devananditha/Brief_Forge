"""Deterministic Citation Provenance Auditor (Invariant I-1, I-5)."""

from __future__ import annotations

from briefforge.api.schemas import ActionAngle, CitedPoint, ExecutiveBrief, SourceItem
from briefforge.tools.web_search import SourceRegistry


class CitationProvenanceAuditor:
    """Deterministically verifies SRC-XX citations against SourceRegistry with zero LLM calls."""

    @staticmethod
    def normalize_source_id(raw_id: str) -> str:
        """Normalize raw citation tags such as '[src-01]' to 'SRC-01'."""
        return raw_id.strip().strip("[]").upper()

    @classmethod
    def _filter_ids(
        cls,
        raw_ids: list[str],
        registry: SourceRegistry,
        warnings: list[str],
    ) -> list[str]:
        clean: list[str] = []
        seen: set[str] = set()
        for raw_id in raw_ids:
            norm = cls.normalize_source_id(raw_id)
            if norm in registry.sources_by_id:
                if norm not in seen:
                    seen.add(norm)
                    clean.append(norm)
            else:
                warnings.append(f"Removed unverified citation reference '{raw_id}'.")
        return clean

    def audit(
        self,
        brief: ExecutiveBrief,
        registry: SourceRegistry,
    ) -> tuple[ExecutiveBrief, list[str]]:
        """Validate all SRC-XX tags, prune unsupported claims, and bind canonical URLs."""
        warnings: list[str] = []
        used_ids: set[str] = set()
        evidence_gaps: list[str] = list(brief.evidence_gaps)

        def audit_points(points: list[CitedPoint], section_label: str) -> list[CitedPoint]:
            kept: list[CitedPoint] = []
            for pt in points:
                clean_ids = self._filter_ids(pt.source_ids, registry, warnings)
                if not clean_ids:
                    excerpt = pt.claim[:75] + ("..." if len(pt.claim) > 75 else "")
                    evidence_gaps.append(
                        f"Dropped unsupported claim in {section_label}: '{excerpt}'"
                    )
                else:
                    kept.append(CitedPoint(claim=pt.claim, source_ids=clean_ids))
                    used_ids.update(clean_ids)
            return kept

        audited_signals = audit_points(brief.recent_signals, "Recent Signals")
        audited_product = audit_points(
            brief.product_and_tech_footprint, "Product & Tech Footprint"
        )
        audited_pain = audit_points(
            brief.operational_pain_points, "Operational Pain Points"
        )

        audited_angles: list[ActionAngle] = []
        for angle in brief.tailored_action_angles:
            clean_support = self._filter_ids(angle.supporting_source_ids, registry, warnings)
            used_ids.update(clean_support)
            audited_angles.append(
                angle.model_copy(update={"supporting_source_ids": clean_support})
            )

        verified_sources: list[SourceItem] = []
        for sid in sorted(used_ids):
            src = registry.sources_by_id[sid]
            verified_sources.append(
                SourceItem(
                    source_id=src.source_id,
                    title=src.title,
                    url=src.canonical_url,
                    snippet=src.snippet,
                )
            )

        audited_brief = brief.model_copy(
            update={
                "recent_signals": audited_signals,
                "product_and_tech_footprint": audited_product,
                "operational_pain_points": audited_pain,
                "tailored_action_angles": audited_angles,
                "evidence_gaps": evidence_gaps,
                "verified_sources": verified_sources,
            }
        )
        return audited_brief, warnings
