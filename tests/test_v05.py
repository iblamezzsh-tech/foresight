import unittest
import numpy as np
import pandas as pd
from foresight.stacking import (learn_stack, mix_experts, date_weights,
                                calibration_parts, apply_calibration)
from foresight.distribution import scale, reference_predictions
from foresight.__main__ import demo
from foresight.intelligence import panel
from foresight.engine import split

class V05Tests(unittest.TestCase):
    def test_stack_can_reject_complex_models(self):
        y=np.tile([0,1],100)
        frame=pd.DataFrame({"date":pd.bdate_range("2020-01-01",periods=len(y)),"target":y})
        pred={"ensemble":np.where(y,.1,.9),"historical":np.full(len(y),.5),
              "ticker_prior":np.full(len(y),.5),"momentum":np.where(y,.9,.1),
              "trailing_frequency":np.full(len(y),.5)}
        weights,_=learn_stack(frame,pred)
        self.assertEqual(weights,{"momentum":1.})
        np.testing.assert_allclose(mix_experts(pred,weights),pred["momentum"])
    
    def test_calibration_temporal_purge(self):
        p=demo()
        p.date=pd.to_datetime(p.date)
        data,_=panel(p,None,7)
        eligible=data.dropna(subset=["ret60","vol20","target","label_end","future_return"])
        _,cal,test,_,_=split(eligible,7)
        early,late=calibration_parts(cal)
        self.assertLess(early.label_end.max(),late.date.min())
        self.assertLess(late.label_end.max(),test.date.min())

    def test_scale_and_reference_ordering(self):
        frame=pd.DataFrame({"vol20":[.01,.04]})
        state={"reference_quantiles":[-2.,0.,2.],"reference_mean":.1}
        q,mean=reference_predictions(state,frame,7)
        self.assertGreater(q[1,2]-q[1,0],q[0,2]-q[0,0])
        self.assertTrue(np.all(np.diff(q,axis=1)>=0))
        self.assertTrue(np.all(scale(frame,7)>0))
        self.assertTrue(np.allclose(apply_calibration([.2,.8],None,"identity"),[.2,.8]))

    def test_date_weights(self):
        frame=pd.DataFrame({"date":pd.to_datetime(["2024-01-02","2024-01-02","2024-01-03"])})
        np.testing.assert_allclose(date_weights(frame),[.25,.25,.5])

if __name__=="__main__":
    unittest.main()
