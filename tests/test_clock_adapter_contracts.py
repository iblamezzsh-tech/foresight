"""H4: fixed exchange facts, no provider/network calls."""
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from foresight import information_v2 as info
from foresight.clock import observation_cutoff
from foresight.data_features import origins
from foresight.event_research import align_news
from foresight.research_hub import observed_archives
from foresight.sessions import latest_completed, origin_window_open, sessions, target_session
from foresight.sources import news
from foresight.core import features, read_events
import io

# Independent exchange facts: NASDAQ regular hours 09:30-16:00 ET.
# US DST starts March 10, 2024 (EST UTC-5 -> EDT UTC-4).
# July 3 closes 13:00 EDT; July 4 Independence Day closed.
# November 29 closes 13:00 EST (day after Thanksgiving).
# May 27 Memorial Day closed; Saturday/Sunday always non-sessions here.
# Expected strings are literals, never obtained from the calendar under test.
CLOSES = (
    ("2024-03-08", "2024-03-08T21:00:00Z", "2024-03-08T22:00:00Z"),
    ("2024-03-11", "2024-03-11T20:00:00Z", "2024-03-11T21:00:00Z"),
    ("2024-07-03", "2024-07-03T17:00:00Z", "2024-07-03T18:00:00Z"),
    ("2024-07-05", "2024-07-05T20:00:00Z", "2024-07-05T21:00:00Z"),
    ("2024-11-29", "2024-11-29T18:00:00Z", "2024-11-29T19:00:00Z"),
)

# Publication Fri 2024-07-05T21:30:00Z after 20:00Z close;
# receipt Mon 2024-07-08T22:00:00Z after close. Legacy date Sat;
# archive Mon; receipt archive Tue (strictly later UTC date).
# Publication Fri 2024-05-24T21:30:00Z after close;
# receipt Tue 2024-05-28T22:00:00Z after close. Legacy Sat;
# archive Tue (Memorial Day Monday closed); receipt archive Wed.
# Publication Wed 2024-07-03T18:00:00Z after 17:00Z early close;
# receipt Wed 2024-07-03T18:05:00Z. Legacy Thu (holiday);
# both archive policies Fri (first session strictly after Wed).
# Publication Fri 2024-07-05T15:00:00Z and receipt
# Fri 2024-07-05T15:05:00Z during regular session. Legacy Sat;
# both archives Mon, but receipt-aware information panel can use Fri close.
CASES = (
    ("2024-07-05T21:30:00Z", "2024-07-08T22:00:00Z", "2024-07-06", "2024-07-08", "2024-07-09"),
    ("2024-05-24T21:30:00Z", "2024-05-28T22:00:00Z", "2024-05-25", "2024-05-28", "2024-05-29"),
    ("2024-07-03T18:00:00Z", "2024-07-03T18:05:00Z", "2024-07-04", "2024-07-05", "2024-07-05"),
    ("2024-07-05T15:00:00Z", "2024-07-05T15:05:00Z", "2024-07-06", "2024-07-08", "2024-07-08"),
)

def archive_row(pub, receipt):
    return pd.DataFrame([dict(ticker="X", article_date=pub, observed_at=receipt,
                              article_headline="Revenue beats estimates.")])

def information_row(pub, receipt):
    return info.parse(dict(schema=1, id="a", event_id="e", symbol="X",
        source="fixture", source_group="fixture", url="https://example.invalid/a",
        published_at=pub, observed_at=receipt, kind="news",
        text="Revenue beats estimates.", facts=[]))

def keys(*days):
    return pd.DataFrame({"symbol": ["X"]*len(days), "date": pd.to_datetime(list(days))})

class ClockAdapterContracts(unittest.TestCase):
    def setUp(self):
        guard = patch("socket.socket.connect", side_effect=AssertionError("Unexpected network"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_fixed_exchange_closes_and_feature_delay(self):
        for day, close, delayed in CLOSES:
            with self.subTest(day=day):
                self.assertEqual(observation_cutoff(day), pd.Timestamp(close))
                self.assertEqual(origins(day, day, 0)[0][0], day)
                self.assertEqual(pd.Timestamp(origins(day, day, 0)[0][1]), pd.Timestamp(close))
                self.assertEqual(pd.Timestamp(origins(day, day)[0][1]), pd.Timestamp(delayed))
                self.assertTrue(origin_window_open(day, close))
                self.assertFalse(origin_window_open(day, pd.Timestamp(close)-pd.Timedelta(microseconds=1)))
                self.assertEqual(latest_completed(close), pd.Timestamp(day))

    def test_holiday_and_weekend_next_session(self):
        for start, end, expected in (
            ("2024-05-24", "2024-05-28", ["2024-05-24", "2024-05-28"]),
            ("2024-07-03", "2024-07-05", ["2024-07-03", "2024-07-05"]),
            ("2024-07-05", "2024-07-08", ["2024-07-05", "2024-07-08"]),
            ("2024-03-08", "2024-03-11", ["2024-03-08", "2024-03-11"]),
            ("2024-11-29", "2024-12-02", ["2024-11-29", "2024-12-02"]),
        ):
            with self.subTest(start=start):
                self.assertEqual(list(sessions(start,end)), list(pd.to_datetime(expected)))
                self.assertEqual(target_session(start,1), pd.Timestamp(expected[1]))
        for holiday in ("2024-05-27", "2024-07-04"):
            with self.assertRaises(ValueError):
                observation_cutoff(holiday)

    def test_next_open_exclusive(self):
        # Tue May 28 and Fri July 5 open 09:30 EDT = 13:30 UTC.
        # Mon March 11 opens in EDT; Mon December 2 opens 09:30 EST = 14:30 UTC.
        for origin, opening in (
            ("2024-05-24","2024-05-28T13:30:00Z"),
            ("2024-07-03","2024-07-05T13:30:00Z"),
            ("2024-07-05","2024-07-08T13:30:00Z"),
            ("2024-03-08","2024-03-11T13:30:00Z"),
            ("2024-11-29","2024-12-02T14:30:00Z"),
        ):
            with self.subTest(origin=origin):
                self.assertTrue(origin_window_open(origin, pd.Timestamp(opening)-pd.Timedelta(microseconds=1)))
                self.assertFalse(origin_window_open(origin, opening))

    def test_legacy_next_calendar_day_and_first_eligible_price_date(self):
        for pub, receipt, legacy, archive, observed in CASES:
            with self.subTest(pub=pub):
                response=Mock(status_code=200)
                response.json.return_value={"feed":[dict(
                    time_published=pd.Timestamp(pub).strftime("%Y%m%dT%H%M%S"),
                    url="https://example.invalid/a",
                    ticker_sentiment=[dict(ticker="X", relevance_score="1", ticker_sentiment_score="0.5")])]}
                with patch.dict("os.environ", {"ALPHA_VANTAGE_API_KEY":"fixture"}), patch("foresight.sources.requests.get",return_value=response):
                    event=news("X",pub[:10],(pd.Timestamp(pub)+pd.Timedelta(days=2)).date().isoformat())
                self.assertEqual(event.available_on.tolist(), [legacy])
                # The first eligible price row is the next trading date, not the
                # calendar availability date if it is a holiday/weekend.
                price=keys(pub[:10],archive).assign(close=[100.,101.],volume=[1000.,1000.])
                out=features(price,read_events([io.BytesIO(event.to_csv(index=False).encode())]))
                self.assertTrue(pd.isna(out.news_mean7.iloc[0]))
                self.assertEqual(out.news_mean7.iloc[1],0.5)
                self.assertEqual(out.date.iloc[1],pd.Timestamp(archive))

    def test_archive_strict_next_session(self):
        for pub, receipt, legacy, archive, observed in CASES:
            with self.subTest(pub=pub):
                frame=align_news(archive_row(pub,receipt),["X"],pub[:10],observed)
                self.assertEqual(frame.date.tolist(),[pd.Timestamp(archive)])

    def test_receipt_archive_strict_next_session(self):
        for pub, receipt, legacy, archive, observed in CASES:
            with self.subTest(pub=pub):
                raw={"event":archive_row(pub,receipt)}
                before=pd.Timestamp(receipt)-pd.Timedelta(microseconds=1)
                self.assertNotIn("event",observed_archives(raw,before))
                eligible=observed_archives(raw,pd.Timestamp(receipt))
                frame=align_news(eligible["event"],["X"],pub[:10],observed)
                self.assertEqual(frame.date.tolist(),[pd.Timestamp(observed)])
                self.assertEqual(raw["event"].article_date.tolist(),[pub])

    def test_intraday_publication_archive_date(self):
        # Fri 2024-07-05T15:00:00Z publication, 15:05:00Z receipt:
        # archive excludes same UTC date, so Monday July 8.
        pub, receipt, _, _, _=CASES[3]
        out=align_news(archive_row(pub,receipt),["X"],"2024-07-05","2024-07-08")
        self.assertEqual(out.date.tolist(),[pd.Timestamp("2024-07-08")])

    def test_intraday_publication_information_panel_date(self):
        # Fri 2024-07-05T15:00:00Z publication, 15:05:00Z receipt:
        # both precede 20:00 UTC regular close; same Friday is eligible.
        pub, receipt, _, _, _=CASES[3]
        out=info.panel([information_row(pub,receipt)],keys("2024-07-05"))
        self.assertEqual(out.date.tolist(),[pd.Timestamp("2024-07-05")])
        self.assertEqual(out.evidence_count.tolist(),[1])

    def test_information_cutoff_and_delay_boundaries(self):
        # Each publication and receipt is explicitly the UTC close or the
        # 60-minute delayed close listed in CLOSES, or one microsecond later.
        # Publication equals receipt in this synthetic fixture. At cutoff is
        # visible; one microsecond later is not; observed_before caps the window.
        for day, close, delayed in CLOSES:
            for delay, cutoff in ((0,close),(60,delayed)):
                with self.subTest(day=day, delay=delay):
                    t=pd.Timestamp(cutoff)
                    later=(t+pd.Timedelta(microseconds=1)).isoformat()
                    self.assertTrue(info.panel([information_row(later,later)],keys(day),delay).empty)
                    out=info.panel([information_row(cutoff,cutoff)],keys(day),delay,observed_before=cutoff)
                    self.assertEqual(out.date.tolist(),[pd.Timestamp(day)])
                    self.assertEqual(out.evidence_count.tolist(),[1])
                    self.assertTrue(info.panel([information_row(cutoff,cutoff)],keys(day),delay,
                        observed_before=t-pd.Timedelta(microseconds=1)).empty)
