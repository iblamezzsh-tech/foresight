import json
import sys
from foresight.headlines import collect,append_snapshots
SYMBOLS=["AAPL","MSFT","NVDA","AMZN","GOOGL","META"]
if __name__=="__main__":
    result=collect(SYMBOLS)
    status=append_snapshots(sys.argv[1],result)
    print("HEADLINE_SNAPSHOT_RESULT "+json.dumps(status,allow_nan=False))
