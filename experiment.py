"""Independent implementation of Rahaman et al., ICML 2019, Experiment 1.
Run from the project directory. Requires PyTorch/CUDA and NumPy.
"""
from pathlib import Path
import numpy as np
import torch
import time
import argparse

K = np.arange(5, 51, 5)
N = 200
WIDTH = 256
LR = .0003
DEVICE = 'cuda'


def fit(seeds, steps, dest):
    start = time.perf_counter()
    size = 2 * len(seeds)
    grid = np.arange(N) / N
    phases = np.stack([np.random.default_rng(s).uniform(0, 2*np.pi, 10) for s in seeds])
    waves = np.sin(2*np.pi*grid[None, :, None]*K + phases[:, None, :])
    targets = np.concatenate([waves.sum(-1), waves @ (K / 50)])
    x = torch.tensor(grid, dtype=torch.float32, device=DEVICE)[None, :, None].expand(size, N, 1)
    y = torch.tensor(targets, dtype=torch.float32, device=DEVICE)
    # Replicate each initial network for both conditions, with no shared gradients.
    init = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = [torch.nn.Linear(i, j) for i, j in
               zip([1] + [WIDTH]*5, [WIDTH]*5 + [1])]
        init.append([p.detach() for layer in net for p in (layer.weight.T, layer.bias[None])])
    params = [torch.nn.Parameter(torch.stack(v+v).contiguous().to(DEVICE)) for v in zip(*init)]
    opt = torch.optim.Adam(params, lr=LR, fused=True, capturable=True)
    torch.cuda.manual_seed(2026)
    def predict():
        z = x
        for j in range(0, 12, 2):
            z = torch.baddbmm(params[j+1], z, params[j])
            if j < 10:
                z = z.relu()
        return z.squeeze(-1)

    def update():
        opt.zero_grad(set_to_none=True)
        # Sum of separate per-run MSEs keeps each gradient independent.
        loss = (predict() - y).square().mean(1).sum()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def measure():
        w = torch.stack(params[2:10:2]).flatten(0, 1)
        v = torch.randn((size*4, WIDTH, 1), device=DEVICE)
        for _ in range(10):
            v = torch.nn.functional.normalize(w.transpose(1, 2).bmm(w.bmm(v)), dim=1)
        core = w.bmm(v).norm(dim=(1, 2)).view(4, size)
        norms = torch.cat([params[0].norm(dim=(1, 2))[None], core,
                           params[10].norm(dim=(1, 2))[None]]).T
        return torch.cat([predict(), norms], 1).cpu().numpy()

    records = [measure()]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            update()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(5):
                update()
        # Capturing records kernels without executing the updates.
        for t in range(100, steps+1, 100):
            for _ in range(19 if t == 100 else 20):
                graph.replay()
            records.append(measure())
            if t == 100 or t % 5000 == 0 or t == steps:
                assert int(opt.state[params[0]]['step'].item()) == t
                mse = np.mean((records[-1][:, :N]-targets)**2, axis=1)
                assert np.isfinite(mse).all()
                print(seeds, t, 'MSE', mse.reshape(2,-1).mean(1),
                      'elapsed', round(time.perf_counter()-start, 2), flush=True)
    torch.cuda.synchronize()
    data = np.stack(records, 1)
    for j, seed in enumerate(seeds):
        pair = data[[j, j+len(seeds)]]
        np.savez_compressed(dest/f'pair-{seed}.npz', pred=pair[:, :, :N],
                            norms=pair[:, :, N:], phases=phases[j], seed=seed,
                            steps=np.arange(0, steps+1, 100), k=K)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='records')
    parser.add_argument('--steps', type=int, default=80000)
    parser.add_argument('--pairs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=5)
    args = parser.parse_args()
    assert args.steps >= 100 and args.steps % 100 == 0
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, np.__version__, torch.cuda.get_device_name(), flush=True)
    dest = Path(args.out)
    dest.mkdir(exist_ok=True)
    for i in range(0, args.pairs, args.batch):
        fit(list(range(101+i, 101+min(i+args.batch, args.pairs))), args.steps, dest)
