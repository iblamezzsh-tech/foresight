"""H5: exact local transport/merge contracts; no model retraining."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from foresight.core import read_prices, read_events
from foresight.data_intelligence import Warehouse, utc
from foresight.intelligence import panel
from foresight.pit_bridge import BASE, config_contract, merge

# Complete NASDAQ sessions June 3-July 5, 2024. June 19 Juneteenth and
# July 4 Independence Day closed; July 3 early close is still a session.
DAYS = ("2024-06-03","2024-06-04","2024-06-05","2024-06-06","2024-06-07",
        "2024-06-10","2024-06-11","2024-06-12","2024-06-13","2024-06-14",
        "2024-06-17","2024-06-18","2024-06-20","2024-06-21",
        "2024-06-24","2024-06-25","2024-06-26","2024-06-27","2024-06-28",
        "2024-07-01","2024-07-02","2024-07-03","2024-07-05")
# Snapshot receipt Friday July 5 21:00 UTC, after regular 20:00 UTC close.
# Events carry legacy availability dates, not fabricated historical receipts.
CUT = "2024-07-05T21:00:00Z"
EVENTS = (b"symbol,available_on,kind,value,source,event_id\n"
          b"X,2024-06-07,revenue,100,fixture,e1\n"
          b"X,2024-06-10,net_income,25,fixture,e2\n"
          b"Y,2024-07-04,news_sentiment,-0.5,fixture,e3\n")

def price_bytes():
    # Synthetic quarter-unit prices (exact binary decimals), varied volume.
    lines=["date,symbol,close,volume"]
    for offset,symbol in enumerate(("X","Y","CTX:QQQ")):
        for i,day in enumerate(DAYS):
            lines.append(f"{day},{symbol},{100+offset*10+i/4+(i%3)/2:.2f},{1000+offset*100+i*11}")
    return ("\n".join([lines[0]]+list(reversed(lines[1:])))+"\n").encode()

class TransportParity(unittest.TestCase):
    def setUp(self):
        guard=patch("socket.socket.connect",side_effect=AssertionError("Unexpected network"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_v1_snapshot_legacy_transport_parity(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            w=Warehouse(root/"warehouse.db")
            raw=price_bytes()
            direct_p=read_prices(io.BytesIO(raw))
            direct_e=read_events([io.BytesIO(EVENTS)])
            spec=dict(start=DAYS[0],end=DAYS[-1],symbols=["X","Y","CTX:QQQ"])
            with patch("foresight.data_intelligence.utc",side_effect=lambda v=None:utc(CUT if v is None else v)):
                w.ingest("prices","prices","fixture",raw,spec=spec)
                w.ingest("events","events","fixture",EVENTS)
                w.export("prices",CUT,root/"prices.csv")
                w.export("events",CUT,root/"events.csv")
                snap_p=w.snapshot("prices",CUT)[1]
                snap_e=w.snapshot("events",CUT)[1]
            for p,e in ((read_prices(io.BytesIO(snap_p)),read_events([io.BytesIO(snap_e)])),
                        (read_prices(root/"prices.csv"),read_events([root/"events.csv"]))):
                pd.testing.assert_frame_equal(direct_p,p,check_exact=True)
                pd.testing.assert_frame_equal(direct_e.reset_index(drop=True),e.reset_index(drop=True),check_exact=True)
                for version in (1,3):
                    a,ac=panel(direct_p,direct_e,3,world_version=version)
                    b,bc=panel(p,e,3,world_version=version)
                    self.assertEqual(ac,bc)
                    self.assertTrue(a["ctx_qqq_ret1"].notna().any())
                    self.assertTrue(a["ret20"].notna().any())
                    self.assertTrue(a["target"].notna().any())
                    self.assertTrue(a["target"].isna().any())
                    pd.testing.assert_frame_equal(a,b,check_exact=True)

    def test_pit_merge_is_additive_not_replacement(self):
        frame=pd.DataFrame(dict(symbol=["X","X"],date=pd.to_datetime(["2024-07-02","2024-07-03"]),
            ret1=[0.125,-0.25],target=[1.,0.],label_end=pd.to_datetime(["2024-07-08","2024-07-09"]),
            future_return=[0.25,-0.125]))
        prior=frame.copy(deep=True)
        observed=pd.DataFrame(dict(instrument_id=["ID"],date=["2024-07-02"],price_status=["ok"],
                                  ret1=[0.5],ret3=[0.25]))
        contract=config_contract({"provider":"fixture","mapping":{"X":"ID"}},["X"])
        out,cols=merge(frame,["ret1"],observed,contract)
        self.assertEqual(cols,["ret1"]+["pit_"+n for n in BASE])
        pd.testing.assert_frame_equal(frame,prior,check_exact=True)
        pd.testing.assert_frame_equal(out[prior.columns],prior,check_exact=True)
        self.assertEqual(out.pit_ret1.iloc[0],0.5)
        self.assertEqual(out.pit_ret3.iloc[0],0.25)
        self.assertTrue(out.loc[1,["pit_"+n for n in BASE]].isna().all())
        self.assertTrue(out[["pit_"+n for n in BASE if n not in ("ret1","ret3")]].isna().all().all())
