"""Run from repository root: python -m scripts.world_state_benchmark ..."""
import argparse
import json
from foresight.core import read_prices,read_events
from foresight.engine import normalize
from foresight.intelligence import panel
from foresight.world_state_validation import ablate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices",required=True)
    p.add_argument("--events",action="append",default=[])
    p.add_argument("--holdout-start",required=True)
    p.add_argument("--horizon",type=int,default=3)
    a=p.parse_args()
    prices,events=normalize(read_prices(a.prices),read_events(a.events),None)
    frame,cols=panel(prices,events,a.horizon)
    print(json.dumps(ablate(frame,cols,a.horizon,a.holdout_start),indent=2,allow_nan=False))

if __name__=="__main__":main()
