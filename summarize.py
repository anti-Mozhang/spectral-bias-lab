"""Generate browser data and tables from paired training records (NumPy only)."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
FREQ = np.arange(5, 51, 5)
STEP = np.arange(801)*100


def first_window(mask, n):
    windows = np.lib.stride_tricks.sliding_window_view(mask, n, axis=1).all(-1)
    return np.where(windows.any(1), windows.argmax(1)*100, -1)


def process(data, out, count):
    files = [np.load(data / f'pair-{seed}.npz') for seed in range(101, 101+count)]
    assert all(np.array_equal(f['steps'], STEP) for f in files)
    phases = np.stack([f['phases'] for f in files])
    bases = np.sin(2*np.pi*np.arange(200)[None,:,None]*FREQ/200 + phases[:,None,:])
    store = []
    with (out/'timings.csv').open('w', newline='') as raw:
        writer = csv.writer(raw)
        writer.writerow(['condition','seed','frequency','first_80','first_5_within_20',
                         'final_ratio','final_complex_error','final_mse'])
        for c, name in enumerate(['Equal', 'Rising']):
            amps = np.ones(10) if c == 0 else FREQ/50
            y = bases @ amps
            pred = np.stack([f['pred'][c] for f in files]).astype(float)
            norms = np.stack([f['norms'][c] for f in files]).astype(float)
            loss = np.mean((pred-y[:,None,:])**2, axis=2)
            target = np.fft.rfft(y)[:,FREQ]/100
            assert np.allclose(np.abs(target), amps)
            coeff = np.fft.rfft(pred)[:,:,FREQ]/100
            ratio = np.abs(coeff)/amps
            error = np.abs(coeff-target[:,None,:])/amps
            crossed = first_window(ratio >= .8, 1)
            stable = first_window(error <= .2, 5)
            # Avoid averaging first-passage times with censored runs.
            for i in range(count):
                for j,k in enumerate(FREQ):
                    writer.writerow([name,101+i,k,crossed[i,j],stable[i,j],
                                     ratio[i,-1,j],error[i,-1,j],loss[i,-1]])
            print(name, 'final loss', loss[:,-1].mean(), loss[:,-1].std(ddof=1),
                  'final relative',loss[:,-1].mean()/np.mean(y*y))
            print('step 10k and final ratio',ratio.mean(0)[[100,-1]].round(3))
            print('first 80%',crossed)
            print('stable', stable)
            print('norms', norms.mean(0)[[0,-1]])
            print('max signal',np.abs(pred[0]).max(),np.abs(y[0]).max())
            mean = ratio.mean(0)
            store.append(dict(name=name, truth=y[0].round(5).tolist(),
                              wave=pred[0].round(4).tolist(),
                              ratio=mean.round(4).tolist(),
                              fraction=(error<=.2).mean(0).tolist(),
                              loss=loss.mean(0).round(8).tolist(),
                              sd=loss.std(0,ddof=1).round(8).tolist(),
                              norms=norms.mean(0).round(4).tolist(),
                              passed=(crossed>=0).sum(0).tolist(),
                              stable=(stable>=0).sum(0).tolist(),
                              reached=(((stable>=0)&(stable<=10000))).sum(0).tolist(),
                              first=[int(np.argmax(a>=.8))*100 if (a>=.8).any() else -1
                                     for a in mean.T]))
    (out/'study.js').write_text('const study='+json.dumps(store,allow_nan=False,separators=(',',':'))+';\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=ROOT/'records')
    ap.add_argument('--out',type=Path,default=ROOT)
    ap.add_argument('--count',type=int,default=10)
    opts = ap.parse_args()
    process(opts.data, opts.out, opts.count)
