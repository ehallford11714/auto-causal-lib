"""MCP/AgentHook tool registration for Anchor Deep Research -> Feature Design -> Partition Studies -> IV."""

from __future__ import annotations

from typing import Any, Mapping

from autocausal.anchor.models import ANCHOR_EPISTEMIC_CAVEATS
from autocausal.research.models import ResearchPolicy


def _sid(args: Mapping[str, Any]) -> str:
    return str(args.get("session_id") or "default")


def _policy(args: Mapping[str, Any]) -> ResearchPolicy:
    raw = args.get("policy")
    if isinstance(raw, ResearchPolicy):
        return raw
    if isinstance(raw, Mapping):
        return ResearchPolicy.from_dict(raw)
    allowed = tuple(str(item) for item in args.get("providers") or ("local",))
    return ResearchPolicy(
        allowed_providers=allowed,
        allow_network=bool(args.get("allow_network", False)),
        external_network_consent=bool(args.get("external_network_consent", False)),
        approval_granted=bool(args.get("approval_granted", False)),
        production_mode=bool(args.get("production_mode", False)),
    )


def _get_ac(args: Mapping[str, Any], store: Any) -> Any:
    sid = _sid(args)
    if not (hasattr(store, "has") and store.has(sid)):
        raise ValueError(
            f"Session `{sid}` has no loaded AutoCausal dataset. Load data first."
        )
    return store.get(sid)


def _anchor_research(args: dict[str, Any], store: Any) -> dict[str, Any]:
    ac = _get_ac(args, store)
    artifact = ac.anchor_research(
        treatment=args.get("treatment"),
        outcome=args.get("outcome"),
        instruments=args.get("instruments"),
        anchors=args.get("anchors"),
        confounders=args.get("confounders"),
        domain=str(args.get("domain") or "general"),
        question=str(args.get("question") or ""),
        context=args.get("context"),
        intensity=str(args.get("intensity") or "standard"),
        policy=_policy(args),
        local_records=args.get("sources") or [],
        use_slm=bool(args.get("use_slm", False)),
        approval_granted=args.get("approval_granted"),
    )
    return {
        "ok": True,
        "tool": "autocausal_anchor_research",
        "artifact": artifact.to_dict(),
    }


def _design_features(args: dict[str, Any], store: Any) -> dict[str, Any]:
    ac = _get_ac(args, store)
    report = ac.design_anchor_features(
        treatment=args.get("treatment"),
        outcome=args.get("outcome"),
        instruments=args.get("instruments"),
        anchors=args.get("anchors"),
        confounders=args.get("confounders"),
        max_engineered_features=int(args.get("max_engineered_features") or 8),
        apply=bool(args.get("apply", True)),
    )
    return {
        "ok": True,
        "tool": "autocausal_anchor_design_features",
        "feature_design": report.to_dict(),
    }


def _partition_study(args: dict[str, Any], store: Any) -> dict[str, Any]:
    ac = _get_ac(args, store)
    report = ac.partition_study(
        treatment=args.get("treatment"),
        outcome=args.get("outcome"),
        instruments=args.get("instruments"),
        anchors=args.get("anchors"),
        confounders=args.get("confounders"),
        partition_columns=args.get("partition_columns"),
        min_partition_size=int(args.get("min_partition_size") or 25),
        max_partitions=int(args.get("max_partitions") or 6),
        min_first_stage_f=float(args.get("min_first_stage_f") or 10.0),
        include_tree_partitions=bool(args.get("include_tree_partitions", True)),
    )
    return {
        "ok": True,
        "tool": "autocausal_partition_study",
        "partition_study": report.to_dict(),
    }


def _anchor_pre_iv(args: dict[str, Any], store: Any) -> dict[str, Any]:
    ac = _get_ac(args, store)
    report = ac.anchor_pre_iv(
        treatment=args.get("treatment"),
        outcome=args.get("outcome"),
        instruments=args.get("instruments"),
        anchors=args.get("anchors"),
        confounders=args.get("confounders"),
        domain=str(args.get("domain") or "general"),
        question=str(args.get("question") or ""),
        context=args.get("context"),
        intensity=str(args.get("intensity") or "standard"),
        policy=_policy(args),
        local_records=args.get("sources") or [],
        use_slm=bool(args.get("use_slm", False)),
        approval_granted=args.get("approval_granted"),
        max_engineered_features=int(args.get("max_engineered_features") or 8),
        partition_columns=args.get("partition_columns"),
        min_partition_size=int(args.get("min_partition_size") or 25),
        max_partitions=int(args.get("max_partitions") or 6),
        min_first_stage_f=float(args.get("min_first_stage_f") or 10.0),
        include_tree_partitions=bool(args.get("include_tree_partitions", True)),
        apply_features=bool(args.get("apply_features", True)),
        run_iv=bool(args.get("run_iv", True)),
    )
    return {
        "ok": True,
        "tool": "autocausal_anchor_pre_iv",
        "pre_iv_readiness": report.partition_study.pre_iv_readiness,
        "report": report.to_dict(),
    }


def register_anchor_tools(
    registry: Any,
    *,
    tool_spec_cls: Any,
    props_fn: Any,
) -> list[str]:
    """Register anchor pre-IV tools on an existing ToolRegistry."""
    epistemic = " ".join(ANCHOR_EPISTEMIC_CAVEATS)
    common_props = {
        "session_id": {"type": "string", "default": "default"},
        "treatment": {"type": "string"},
        "outcome": {"type": "string"},
        "instruments": {"type": "array", "items": {"type": "string"}},
        "anchors": {"type": "array", "items": {"type": "string"}},
        "confounders": {"type": "array", "items": {"type": "string"}},
    }
    specs = [
        tool_spec_cls(
            name="autocausal_anchor_research",
            description=(
                "Stage 1: Run upstream Anchor Deep Research before feature design "
                "and IV work using privacy-safe schema/anchor metadata."
            ),
            parameters=props_fn(
                {
                    **common_props,
                    "domain": {"type": "string", "default": "general"},
                    "question": {"type": "string"},
                    "context": {"type": "object"},
                    "intensity": {
                        "type": "string",
                        "enum": ["quick", "standard", "deep", "exhaustive"],
                        "default": "standard",
                    },
                    "sources": {"type": "array", "items": {"type": "object"}},
                    "use_slm": {"type": "boolean", "default": False},
                    "allow_network": {"type": "boolean", "default": False},
                    "external_network_consent": {"type": "boolean", "default": False},
                    "approval_granted": {"type": "boolean"},
                }
            ),
            handler=_anchor_research,
            optional_module="autocausal.anchor",
            epistemic=epistemic,
        ),
        tool_spec_cls(
            name="autocausal_anchor_design_features",
            description=(
                "Stage 2: Design and optionally materialize leakage-safe pre-IV "
                "features grounded in anchor deep research."
            ),
            parameters=props_fn(
                {
                    **common_props,
                    "max_engineered_features": {"type": "integer", "default": 8},
                    "apply": {"type": "boolean", "default": True},
                }
            ),
            handler=_design_features,
            optional_module="autocausal.anchor",
            epistemic=epistemic,
        ),
        tool_spec_cls(
            name="autocausal_partition_study",
            description=(
                "Stage 3: Run pre-IV partition studies checking sample adequacy, "
                "first-stage F, monotonicity sign consistency, balance, and invariance."
            ),
            parameters=props_fn(
                {
                    **common_props,
                    "partition_columns": {"type": "array", "items": {"type": "string"}},
                    "min_partition_size": {"type": "integer", "default": 25},
                    "max_partitions": {"type": "integer", "default": 6},
                    "min_first_stage_f": {"type": "number", "default": 10.0},
                    "include_tree_partitions": {"type": "boolean", "default": True},
                }
            ),
            handler=_partition_study,
            optional_module="autocausal.anchor",
            epistemic=epistemic,
        ),
        tool_spec_cls(
            name="autocausal_anchor_pre_iv",
            description=(
                "Run full pre-IV workflow: Anchor Deep Research -> Relevant Feature "
                "Design -> Partition Studies -> optional AutoCausal IV work."
            ),
            parameters=props_fn(
                {
                    **common_props,
                    "domain": {"type": "string", "default": "general"},
                    "question": {"type": "string"},
                    "context": {"type": "object"},
                    "intensity": {
                        "type": "string",
                        "enum": ["quick", "standard", "deep", "exhaustive"],
                        "default": "standard",
                    },
                    "sources": {"type": "array", "items": {"type": "object"}},
                    "use_slm": {"type": "boolean", "default": False},
                    "allow_network": {"type": "boolean", "default": False},
                    "external_network_consent": {"type": "boolean", "default": False},
                    "approval_granted": {"type": "boolean"},
                    "max_engineered_features": {"type": "integer", "default": 8},
                    "partition_columns": {"type": "array", "items": {"type": "string"}},
                    "min_partition_size": {"type": "integer", "default": 25},
                    "max_partitions": {"type": "integer", "default": 6},
                    "min_first_stage_f": {"type": "number", "default": 10.0},
                    "include_tree_partitions": {"type": "boolean", "default": True},
                    "apply_features": {"type": "boolean", "default": True},
                    "run_iv": {"type": "boolean", "default": True},
                }
            ),
            handler=_anchor_pre_iv,
            optional_module="autocausal.anchor",
            epistemic=epistemic,
        ),
    ]
    names: list[str] = []
    for spec in specs:
        if spec.name not in set(registry.list_names()):
            registry.register(spec)
            names.append(spec.name)
    return names


__all__ = ["register_anchor_tools"]
