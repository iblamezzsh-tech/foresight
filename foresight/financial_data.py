"""Conservative SEC as-filed facts and matched fiscal-period events.

This adapter does not change frozen V0.9 feature computation.
Unresolvable XBRL contexts are missing, never arbitrary winners.
"""
from collections import defaultdict
from datetime import date, timedelta
import math

import pandas as pd
from .core import EVENT_COLS

METRICS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax","Revenues","SalesRevenueNet"),
    "net_income": ("NetIncomeLoss","ProfitLoss"),
    "assets": ("Assets",),
    "liabilities": ("Liabilities",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "equity": ("StockholdersEquity",),
    "operating_income": ("OperatingIncomeLoss",),
    "operating_cashflow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capital_expenditure": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "eps_diluted": ("EarningsPerShareDiluted",),
    "long_term_debt": ("LongTermDebtNoncurrent","LongTermDebt"),
    "interest_expense": ("InterestExpense","InterestAndDebtExpense"),
}
INSTANT = {"assets","liabilities","cash","equity","long_term_debt"}
FACT_COLS = ["symbol","metric","tag","unit","period_start","period_end",
             "filed","available_on","accession","form","value"]


def financial_facts(symbol,payload):
    """Retain supported tags, units, fiscal periods and original filing IDs.
    Raw companyfacts remains the authority; this is not full XBRL context data.
    """
    rows=[]
    facts=payload.get("facts",{}).get("us-gaap",{})
    for metric,tags in METRICS.items():
        for tag in tags:
            for unit,items in facts.get(tag,{}).get("units",{}).items():
                if unit != ("USD/shares" if metric=="eps_diluted" else "USD"):
                    continue
                for x in items:
                    if x.get("form") not in ("10-Q","10-K","10-Q/A","10-K/A"):
                        continue
                    try:
                        end=date.fromisoformat(x["end"])
                        filed=date.fromisoformat(x["filed"])
                        start=date.fromisoformat(x["start"]) if x.get("start") else None
                        value=float(x["val"])
                        acc=str(x["accn"])
                    except (KeyError,TypeError,ValueError,OverflowError):
                        continue
                    if not acc or end>filed or (start and start>end) or not math.isfinite(value):
                        continue
                    if (metric in INSTANT)!=(start is None):
                        continue
                    rows.append([symbol.upper(),metric,tag,unit,start.isoformat() if start else "",
                                 end.isoformat(),filed.isoformat(),(filed+timedelta(days=1)).isoformat(),
                                 acc,x["form"],value])
    return pd.DataFrame(rows,columns=FACT_COLS).drop_duplicates().sort_values(
        ["filed","accession","metric","period_end","period_start","tag","value"]).reset_index(drop=True)


def matched_events(symbol,payload):
    facts=financial_facts(symbol,payload)
    filings=[]
    for (filed,acc),g in facts.groupby(["filed","accession"],sort=True):
        # Pick preferred tag only if the exact context is unambiguous.
        vals={}
        for key,items in g.groupby(["metric","period_start","period_end"],sort=False):
            metric=key[0]
            tag=next(t for t in METRICS[metric] if t in set(items.tag))
            values=items.loc[items.tag==tag,"value"].unique()
            if len(values)==1:
                vals[key]=float(values[0])
        if not vals:
            continue
        end=max(g.period_end)
        def duration(start,end):
            return (date.fromisoformat(end)-date.fromisoformat(start)).days
        def pairs(period_end):
            starts={start for metric,start,e in vals if metric=="revenue" and e==period_end and start
                    and 75<=duration(start,e)<=105 and ("net_income",start,e) in vals}
            # One matching quarterly interval only.
            if len(starts)==1:
                start=next(iter(starts))
                return vals["revenue",start,period_end],vals["net_income",start,period_end]
            if starts:
                return None
            # Q4 only when annual and nine-month values share this accession,
            # fiscal start, and exact periods. Do not combine revised filings.
            annuals=[s for m,s,e in vals if m=="revenue" and e==period_end and s
                     and 350<=duration(s,e)<=380 and ("net_income",s,e) in vals]
            candidates=[]
            for s in annuals:
                for m,ss,ee in vals:
                    if m=="revenue" and ss==s and 250<=duration(s,ee)<=290 and 75<=duration(ee,period_end)<=106 and ("net_income",s,ee) in vals:
                        candidates.append((s,ee))
            if len(candidates)!=1:
                return None
            s,ee=candidates[0]
            return (vals["revenue",s,period_end]-vals["revenue",s,ee],
                    vals["net_income",s,period_end]-vals["net_income",s,ee])
        pair=pairs(end)
        previous=[e for m,s,e in vals if m=="revenue" and s and
                  350<=(date.fromisoformat(end)-date.fromisoformat(e)).days<=380]
        priors=[p for e in sorted(set(previous)) if (p:=pairs(e)) is not None]
        def ratio(a,b):
            return a/b if a is not None and b is not None and b>0 else None
        results={}
        if pair is not None:
            rev,profit=pair
            results.update(revenue=rev,net_income=profit)
            results["fund_profit_margin"]=ratio(profit,rev)
            if len(priors)==1:
                oldrev,oldprofit=priors[0]
                yoy=ratio(rev,oldrev)
                oldmargin=ratio(oldprofit,oldrev)
                results["fund_revenue_yoy"]=yoy-1 if yoy is not None else None
                if oldmargin is not None and results["fund_profit_margin"] is not None:
                    results["fund_margin_yoy_delta"]=results["fund_profit_margin"]-oldmargin
        assets=vals.get(("assets","",end))
        for metric in ("liabilities","cash","equity"):
            results["fund_"+metric+"_assets"]=ratio(vals.get((metric,"",end)),assets)
        filings.append((filed,acc,end,results))
    # Without acceptance time, competing filings on the same day cannot
    # establish an order. Suppress ambiguous days; never mix their ratios.
    by_day=defaultdict(list)
    for f in filings:
        by_day[f[0]].append(f)
    last=""
    rows=[]
    for day,fs in sorted(by_day.items()):
        if len(fs)!=1:
            continue
        filed,acc,end,results=fs[0]
        if end<last:
            continue
        last=end
        for kind,value in results.items():
            if value is not None and math.isfinite(value):
                rows.append([symbol.upper(),(date.fromisoformat(filed)+timedelta(days=1)).isoformat(),
                             kind,value,"SEC:"+acc,acc+":"+end])
    return pd.DataFrame(rows,columns=EVENT_COLS)
