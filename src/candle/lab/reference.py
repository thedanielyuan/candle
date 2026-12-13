"""Re-fit the Candle reference models on exactly the new contest folds."""
import numpy as np
from candle.direction import _logit


def logit_x(x):
    return np.column_stack([x.z1, x.z4, x.z24, (x.flow_imbalance_1h+1)/2,
                            (x.flow_imbalance_4h+1)/2, x.volume, x.position])


def risk_x(x):
    return np.column_stack([np.log(x[["s1","s6","s24","s168"]].clip(lower=1e-6)),
                            x[["r1","r4","r24","sess_hour_sin","sess_hour_cos","sess_weekend"]]])


def baselines(train, y, test, h):
    size = len(test)
    a = np.tile([.5, 0, *y.move.quantile([.1,.9]), y.pump.mean(), y.dump.mean()], (size,1))
    sign = np.sign(test[f"r{h}"].to_numpy())
    b = a.copy()
    b[:,0] += .05 * sign
    b[:,1] = np.expm1(test[f"r{h}"])
    logit = a.copy()
    logit[:,0] = _logit(logit_x(train), y.up.to_numpy(), logit_x(test))
    u, v = risk_x(train), risk_x(test)
    for i, name in enumerate(("pump","dump"),4):
        logit[:,i] = _logit(u, y[name].to_numpy(), v, ridge=.005)
    v2 = logit.copy()
    reversal = (train[f"r{h}"] < 0) == (y.up > 0)
    rate = (reversal.sum()+.5) / (len(y)+1)
    odds = np.where(sign < 0, rate, 1-rate)
    v2[:,0] = {1:logit[:,0],4:(logit[:,0]+odds)/2,24:odds}[h]
    return {"coin":a, "persistence":b, "v1":logit, "v2":v2}
