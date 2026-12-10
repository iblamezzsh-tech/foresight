import unittest
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from foresight.information_v2 import parse
from foresight.information_event_study import study

class StudyTests(unittest.TestCase):
    def test_matured_event_and_prefix(self):
        schedule=mcal.get_calendar("NASDAQ").schedule("2024-01-01","2024-07-31")
        days=schedule.index
        rng=np.random.default_rng(7)
        market=rng.normal(0,.01,len(days))
        stock=1.1*market.copy();stock[81]+=.05
        prices=pd.concat([pd.DataFrame({"symbol":s,"date":days,"close":100*np.cumprod(1+r)})
                          for s,r in (("X",stock),("M",market))],ignore_index=True)
        def event(i,ident):
            t=schedule.iloc[i].market_close+pd.Timedelta(minutes=5)
            return parse(dict(schema=1,id=ident,event_id=ident,symbol="X",source="wire",source_group="wire",
                         url="https://example.org/"+ident,published_at=t.isoformat(),observed_at=t.isoformat(),
                         kind="news",text="Revenue beats estimates",facts=[]))
        cutoff=(schedule.iloc[90].market_close+pd.Timedelta(minutes=1)).isoformat()
        a=study([event(80,"e")],prices,"M",cutoff)
        b=study([event(80,"e"),event(95,"future")],prices,"M",cutoff)
        self.assertEqual(a,b)
        self.assertEqual(a["matched"]["rows"],1)
        self.assertGreater(a["matched"]["mean_difference"],.04)
        self.assertFalse(a["causal_claim"])
        self.assertIsNone(a["matched"]["ci95"])
        with self.assertRaises(ValueError):study([event(80,"e")],prices,"missing",cutoff)
if __name__=="__main__":unittest.main()
