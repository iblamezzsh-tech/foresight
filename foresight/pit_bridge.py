"""Connect observed Data V3 features to primary training/inference.

This is an opt-in research input contract, not data-source certification.
Legacy adjusted-close targets remain unchanged. Never reconstruct historical
receipt times or silently fall back to a different provider or feature schema.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .data_intelligence import Warehouse,canonical,digest
from .data_records import RecordStore,identifier
from .data_features import feature_panel,origins
from .clock import observation_cutoff

BASE=("ret1","ret3","ret5","ret20","ret60","vol20","financial_margin")

def config_contract(config,symbols):
    allowed={"warehouse","provider","mapping","providers","price_policy","delay_minutes",
             "macro_instruments","macro_features","max_macro_age_days","max_financial_age_days"}
    if not isinstance(config,dict) or set(config)-allowed:
        raise ValueError("Unknown PIT config fields")
    mapping=config["mapping"]
    if not isinstance(mapping,dict) or set(mapping)!=set(symbols) or len(set(mapping.values()))!=len(mapping):
        raise ValueError("PIT mapping must cover the exact target universe")
    mapping={s:identifier(v) for s,v in sorted(mapping.items())}
    macro=sorted(set(config.get("macro_instruments",[])))
    features=sorted(set(config.get("macro_features",[])))
    if any(not isinstance(c,str) or not c.startswith("macro:") or len(c.split(":"))!=3 or c.split(":")[1] not in macro for c in features):
        raise ValueError("Explicit macro feature schema required")
    payload={"schema":1,"provider":identifier(config["provider"]),"mapping":mapping,
             "providers":config.get("providers",{}),"price_policy":config.get("price_policy","conservative"),
             "delay_minutes":config.get("delay_minutes",0),"macro_instruments":macro,"macro_features":features,
             "max_macro_age_days":config.get("max_macro_age_days",120),
             "max_financial_age_days":config.get("max_financial_age_days",150),
             "mode":"observed","label_basis":"legacy_adjusted_close"}
    return {**payload,"sha256":digest(canonical(payload).encode())}

def merge(frame,cols,observed,contract):
    """Explicit mapping and one-to-one join; unknown is missing, never zero."""
    names=list(BASE)+contract["macro_features"]
    reverse={v:k for k,v in contract["mapping"].items()}
    observed=observed.copy()
    if not observed.empty:
        observed["symbol"]=observed.instrument_id.map(reverse)
        observed["date"]=pd.to_datetime(observed.date)
        if observed.symbol.isna().any() or observed.duplicated(["symbol","date"]).any():
            raise ValueError("Invalid PIT feature keys")
        observed=observed.loc[observed.price_status=="ok"].copy()
    else:observed=pd.DataFrame(columns=["symbol","date"]).astype({"date":"datetime64[ns]"})
    for name in names:
        if name not in observed:observed[name]=np.nan
        observed[name]=pd.to_numeric(observed[name],errors="raise").replace([np.inf,-np.inf],np.nan)
    fields=["pit_"+n for n in names]
    if set(fields)&set(frame):raise ValueError("Duplicate PIT columns")
    out=frame.merge(observed[["symbol","date"]+names].rename(columns=dict(zip(names,fields))),
                    on=["symbol","date"],how="left",validate="one_to_one",sort=False)
    return out,list(cols)+fields

def augment(frame,cols,config,observed_before=None,expected=None):
    contract=config_contract(config,frame.symbol.unique())
    if expected is not None and expected!=contract:
        raise ValueError("PIT feature contract differs from frozen model")
    path=Path(config["warehouse"])
    if not path.is_file():raise ValueError("Existing PIT warehouse required")
    last=frame.date.max().date().isoformat()
    cut=observation_cutoff(last,observed_before)
    # The panel uses a fixed cutoff after each session. Do not even query a
    # session whose configured information cutoff has not yet been reached.
    dates=[d for d,t in origins(frame.date.min(),last,contract["delay_minutes"])
           if pd.Timestamp(t)<=cut]
    if not dates:raise ValueError("No eligible PIT origins at requested cutoff")
    observed,manifest=feature_panel(RecordStore(Warehouse(path)),contract["provider"],
        list(contract["mapping"].values()),dates[0],dates[-1],mode="observed",
        delay_minutes=contract["delay_minutes"],providers=contract["providers"],
        price_policy=contract["price_policy"],macro_instruments=contract["macro_instruments"],
        max_macro_age_days=contract["max_macro_age_days"],max_financial_age_days=contract["max_financial_age_days"])
    out,names=merge(frame,cols,observed,contract)
    return out,names,contract,manifest

def coverage(frame):
    return float(frame[["pit_"+n for n in BASE[:6]]].notna().all(axis=1).mean())
