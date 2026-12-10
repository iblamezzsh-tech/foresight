"""Independent provider agreement with explicit missingness and no auto-fill."""
from __future__ import annotations

import math
import pandas as pd

from .data_intelligence import digest,canonical


def compare(store,left,right,cutoff,*,kind="price",metric="close",mode="observed",
            archive_cutoff=None,start=None,end=None,instruments=None,rtol=.005,atol=0.0,expected_keys=None):
    if left==right:
        raise ValueError("Independent provider identifiers required")
    if not all(math.isfinite(x) and x>=0 for x in (rtol,atol)):
        raise ValueError("Invalid reconciliation tolerances")
    kwargs=dict(kind=kind,mode=mode,archive_cutoff=archive_cutoff,start=start,end=end,instruments=instruments)
    a=store.asof(left,cutoff,**kwargs)
    b=store.asof(right,cutoff,**kwargs)
    cols=["instrument_id","effective_on","value","unit","row_sha","source_id"]
    a=a.loc[a.metric==metric,cols]
    b=b.loc[b.metric==metric,cols]
    join=a.merge(b,on=["instrument_id","effective_on"],how="outer",suffixes=("_left","_right"),indicator=True)
    if expected_keys is not None:
        from datetime import date
        from .data_records import identifier
        keys=pd.DataFrame(expected_keys,columns=["instrument_id","effective_on"]).drop_duplicates()
        keys["instrument_id"]=keys.instrument_id.map(identifier)
        keys["effective_on"]=keys.effective_on.map(lambda d:date.fromisoformat(d).isoformat())
        if keys.empty or keys.isna().any().any():
            raise ValueError("Invalid expected coverage keys")
        join=keys.merge(join,on=["instrument_id","effective_on"],how="left",validate="one_to_one")
    both=join["_merge"]=="both"
    valid=both & join.value_left.notna() & join.value_right.notna()
    units=valid & (join.unit_left==join.unit_right)
    # Symmetric relative difference; no preferential reference provider.
    scale=join[["value_left","value_right"]].abs().max(axis=1)
    delta=(join.value_left-join.value_right).abs()
    agree=units & (delta<=atol+rtol*scale)
    shared=units & (join.source_id_left==join.source_id_right)
    join["status"]="missing_provider"
    join.loc[join["_merge"].isna(),"status"]="missing_both_providers"
    join.loc[both,"status"]="missing_value"
    join.loc[valid,"status"]="unit_mismatch"
    join.loc[units,"status"]="disagreement"
    join.loc[agree,"status"]="agree"
    join.loc[shared,"status"]="shared_source_not_independent"
    total=len(join)
    matched=int((agree & ~shared).sum())
    report={"left":left,"right":right,"cutoff":cutoff,"kind":kind,"metric":metric,"mode":mode,
            "archive_cutoff":archive_cutoff,"expected_scope_provided":expected_keys is not None,"rtol":rtol,"atol":atol,"rows":total,
            "independent_agreements":matched,"coverage":matched/max(1,total),
            "counts":{str(k):int(v) for k,v in join.status.value_counts().items()},
            "lineage_sha256":digest(canonical(sorted(set(a.row_sha)|set(b.row_sha))).encode()),
            "passed":bool(total and matched==total),
            "source_certification":"not_independently_verified",
            "limitation":"Provider IDs and source IDs are declarations; independent ownership and licensing require external evidence."}
    return join.drop(columns=["_merge"]),report
