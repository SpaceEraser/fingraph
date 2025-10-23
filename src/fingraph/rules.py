# pyright: reportMissingTypeStubs=false, reportMissingImports=false
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
import yaml  # pyright: ignore[reportMissingTypeStubs]

from .merchants import canonicalize_merchant
from .taxonomy import Taxonomy


@dataclass(frozen=True)
class CompiledRule:
    name: str
    category: str
    subcategory: Optional[str]
    kind: str  # merchant|keyword|type|recurrence
    merchant_re: Optional[re.Pattern[str]] = None
    include_kw: Optional[List[str]] = None
    exclude_kw: Optional[List[str]] = None


def _compile_rules(data: Dict[str, Any]) -> List[CompiledRule]:
    compiled: List[CompiledRule] = []
    for r in data.get("merchant_rules", []) or []:
        pat = r.get("match", {}).get("merchant_regex")
        compiled.append(
            CompiledRule(
                name=str(r.get("name")),
                category=str(r.get("category")),
                subcategory=r.get("subcategory"),
                kind="merchant",
                merchant_re=re.compile(pat, re.I) if pat else None,
            )
        )
    for r in data.get("keyword_rules", []) or []:
        inc = [str(x).lower() for x in (r.get("include") or [])]
        exc = [str(x).lower() for x in (r.get("exclude") or [])]
        compiled.append(
            CompiledRule(
                name=str(r.get("name")),
                category=str(r.get("category")),
                subcategory=r.get("subcategory"),
                kind="keyword",
                include_kw=inc,
                exclude_kw=exc,
            )
        )
    for r in data.get("type_rules", []) or []:
        inc = [str(x).lower() for x in (r.get("include") or [])]
        compiled.append(
            CompiledRule(
                name=str(r.get("name")),
                category=str(r.get("category")),
                subcategory=r.get("subcategory"),
                kind="type",
                include_kw=inc,
            )
        )
    # recurrence_rules are used post-detection in recurrence module
    return compiled


def load_rules(path: Path) -> Tuple[List[str], List[CompiledRule]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    precedence = [str(x) for x in (data.get("precedence") or [])]
    return precedence, _compile_rules(data)


def apply_overrides(df: pd.DataFrame, overrides_path: Optional[Path]) -> pd.DataFrame:
    if not overrides_path or not Path(overrides_path).exists():
        return df.assign(
            category=df.get("category"),
            subcategory=df.get("subcategory"),
            category_source=df.get("category_source"),
        )
    data = yaml.safe_load(Path(overrides_path).read_text(encoding="utf-8")) or {}
    mapping: Dict[str, Dict[str, str]] = data.get("merchants", {}) or {}
    out = df.copy()
    cats = []
    subs = []
    srcs = []
    for _, row in out.iterrows():
        canon = row.get("canonical_merchant") or canonicalize_merchant(
            row.get("description")
        )
        hit = mapping.get(str(canon).upper()) or mapping.get(str(canon))
        if hit:
            cats.append(hit.get("category"))
            subs.append(hit.get("subcategory"))
            srcs.append("manual")
        else:
            cats.append(row.get("category"))
            subs.append(row.get("subcategory"))
            srcs.append(row.get("category_source"))
    out["category"] = cats
    out["subcategory"] = subs
    out["category_source"] = srcs
    return out


def _text_for_keywords(row: pd.Series) -> str:
    parts = [
        str(row.get("canonical_merchant") or ""),
        str(row.get("description") or ""),
        str(row.get("memo") or ""),
        str(row.get("raw_type") or ""),
    ]
    return " ".join(p.lower() for p in parts if p)


def apply_rules(
    df: pd.DataFrame, taxonomy: Taxonomy, rules: List[CompiledRule]
) -> pd.DataFrame:
    out = df.copy()
    cat = out.get("category")
    sub = out.get("subcategory")
    src = out.get("category_source")
    cats: List[Optional[str]] = list(cat) if cat is not None else [None] * len(out)
    subs: List[Optional[str]] = list(sub) if sub is not None else [None] * len(out)
    srcs: List[Optional[str]] = list(src) if src is not None else [None] * len(out)
    rule_matches: List[Optional[str]] = [None] * len(out)

    texts = out.apply(_text_for_keywords, axis=1)
    for i, row in out.iterrows():
        if cats[i] and srcs[i] == "manual":
            continue
        text = texts.iloc[i]
        for r in rules:
            if r.kind == "merchant" and r.merchant_re is not None:
                canon = str(row.get("canonical_merchant") or "")
                if r.merchant_re.search(canon):
                    if taxonomy.is_valid(r.category, r.subcategory):
                        cats[i] = r.category
                        subs[i] = r.subcategory
                        srcs[i] = "rule"
                        rule_matches[i] = r.name
                        break
            elif r.kind == "keyword":
                if r.exclude_kw and any(ex in text for ex in r.exclude_kw):
                    continue
                if r.include_kw and any(inc in text for inc in r.include_kw):
                    if taxonomy.is_valid(r.category, r.subcategory):
                        cats[i] = r.category
                        subs[i] = r.subcategory
                        srcs[i] = "rule"
                        rule_matches[i] = r.name
                        break
            elif r.kind == "type":
                combined = str(row.get("raw_type") or "").lower()
                if r.include_kw and any(inc in combined for inc in r.include_kw):
                    if taxonomy.is_valid(r.category, r.subcategory):
                        cats[i] = r.category
                        subs[i] = r.subcategory
                        srcs[i] = "rule"
                        rule_matches[i] = r.name
                        break

    out["category"] = cats
    out["subcategory"] = subs
    out["category_source"] = srcs
    out["rule_match"] = rule_matches
    return out
