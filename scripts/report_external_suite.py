"""In-memory scores shared by private evaluation and safe public summaries."""
import numpy as np
import pandas as pd
from weatherlatent.joint_scores import marginal_scores
from weatherlatent.local_data import calendar_timezone
from weatherlatent.disclosure import public_table as table


def score(path,name,dataset):
    with np.load(path) as a:draws=a['samples'];truth=a['actual'];times=a['seconds']
    error=draws.mean(1)-truth;sc=marginal_scores(draws,truth)
    dates=pd.to_datetime(times,unit='s',utc=True)
    if dataset=='caiso':dates=dates.tz_localize(None)
    else:dates=dates.tz_convert(calendar_timezone(dataset))
    per=pd.DataFrame(dict(method=name,origin=dates,month=dates.month,
        MAE=np.abs(error).mean(1),MSE=np.square(error).mean(1),
        MAPE=100*(np.abs(error)/np.abs(truth)).mean(1),CRPS=sc['marginal_crps']))
    return per,times,truth
