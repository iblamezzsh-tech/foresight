import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from foresight import information_capture as cap, information_v2 as info

class CaptureTests(unittest.TestCase):
    def row(self):
        return dict(schema=1,id="a",symbol="X",event_id="e",source="yahoo",
            source_group="unknown",url="https://example.com/a",kind="news",
            published_at="2024-07-02T15:00:00Z",text="Example beats estimates",facts=[])

    def test_revision_history_and_atomic_export(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"info.db";out=Path(root)/"info.jsonl"
            row=self.row()
            self.assertEqual(cap.append(path,"X","yahoo","2024-07-02T15:01:00Z",[row],"ok"),1)
            self.assertEqual(cap.append(path,"X","yahoo","2024-07-02T15:02:00Z",[row],"ok"),0)
            self.assertEqual(cap.append(path,"X","yahoo","2024-07-02T15:03:00Z",
                [dict(row,text="Example misses estimates")],"ok"),1)
            self.assertEqual(cap.export(path,out,"2024-07-02T00:00:00Z","2024-07-02T15:02:00Z"),1)
            self.assertEqual(info.load_bytes(out.read_bytes())[0]["text"],row["text"])
            self.assertEqual(cap.export(path,out,"2024-07-02T00:00:00Z","2024-07-02T16:00:00Z"),2)
            with self.assertRaises(ValueError):
                cap.append(path,"X","yahoo","2024-07-02T16:00:00Z",[row,dict(row,url="bad")],"ok")
            with cap.connect(path) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM documents").fetchone()[0],2)
                self.assertEqual(db.execute("SELECT count(*) FROM coverage").fetchone()[0],3)

    def test_reversion_and_clock_integrity(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"info.db";out=Path(root)/"info.jsonl"
            row=self.row()
            for i,text in enumerate(("Revenue beats estimates","Revenue misses estimates","Revenue beats estimates")):
                self.assertEqual(cap.append(path,"X","yahoo",f"2024-07-02T15:0{i+1}:00Z",
                                             [dict(row,text=text)],"ok"),1)
            with self.assertRaises(ValueError):
                cap.append(path,"X","yahoo","2024-07-02T15:00:00Z",[],"empty")
            cap.export(path,out,"2024-07-02T00:00:00Z","2024-07-02T16:00:00Z")
            rows=info.load_bytes(out.read_bytes())
            self.assertEqual(len(rows),3)
            f=info.evidence_summary(rows,"2024-07-02T15:02:30Z")
            self.assertEqual(f["negative_share"],1)
            f=info.evidence_summary(rows,"2024-07-02T16:00:00Z")
            self.assertEqual(f["positive_share"],1)
            self.assertEqual(f["revision_count"],2)

    def test_archive_integrity_and_tampering(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"info.db";out=Path(root)/"info.jsonl"
            cap.append(path,"X","yahoo","2024-07-02T15:01:00Z",[self.row()],"ok")
            self.assertEqual(cap.verify(path)["verified_revisions"],1)
            with cap.connect(path) as db:
                row=json.loads(db.execute("SELECT payload FROM documents").fetchone()[0])
                row["text"]="Changed without revision"
                db.execute("UPDATE documents SET payload=?",(json.dumps(row),))
            with self.assertRaises(ValueError):
                cap.verify(path)
            with self.assertRaises(ValueError):
                cap.export(path,out,"2024-07-02T00:00:00Z","2024-07-02T16:00:00Z")
            self.assertFalse(out.exists())

    def test_entity_alias_and_ambiguity(self):
        aliases={"A":["Apple"],"M":["Microsoft"]}
        self.assertEqual(cap.resolve("Pineapple",aliases),set())
        self.assertEqual(cap.resolve("Apple and Microsoft",aliases),{"A","M"})
        art={"id":"a","content":{"title":"Apple beats estimates",
            "pubDate":"2024-07-02T15:00:00Z","canonicalUrl":{"url":"https://example.com/a"},
            "provider":{"displayName":"Example"}}}
        now=pd.Timestamp("2024-07-02T16:00:00Z")
        self.assertEqual(len(cap.yahoo_records("A",[art],aliases,now)),1)
        self.assertEqual(cap.yahoo_records("M",[art],aliases,now),[])
        art["content"]["title"]="Apple and Microsoft announce deal"
        self.assertEqual(cap.yahoo_records("A",[art],aliases,now),[])

    def test_sec_exact_accession_and_period(self):
        acc="0000000001-24-000001"
        sub=dict(cik=1,tickers=["X"],name="Example",filings={"recent":{
            "form":["10-Q"],"accessionNumber":[acc],"acceptanceDateTime":["2024-07-02T15:00:00Z"]}})
        items=[dict(accn=acc,start="2024-04-01",end="2024-06-30",val=120),
               dict(accn="other",start="2024-04-01",end="2024-06-30",val=999)]
        payload={"facts":{"us-gaap":{"Revenues":{"units":{"USD":items}}}}}
        rows=cap.sec_records("X",1,sub,payload,pd.Timestamp("2024-07-02T16:00:00Z"))
        self.assertEqual(rows[0]["facts"][0]["actual"],120)
        self.assertEqual(rows[0]["facts"][0]["period"],"2024-04-01/2024-06-30")
        self.assertEqual(rows[0]["observed_at"],"2024-07-02T16:00:00+00:00")
        with self.assertRaises(ValueError):
            cap.sec_records("Y",1,sub,payload,pd.Timestamp("2024-07-02T16:00:00Z"))

if __name__=="__main__":
    unittest.main()
