"""
Raw-zero intervention test (no training, loads the saved checkpoints).

We intervene with the REAL value 0 in the concept's own units. For cem_linear_raw the
gate then receives exactly 0 (a true multiplicative zero); the other models receive the
corresponding normalised value  c = 2 (0 - lo) / (hi - lo) - 1.

  mnist     every test image (a op b, op in {+, x}):
              true : both digits true (normal intervention, reference)
              A0   : digit_a := 0 -> target 0 op b       B0 : digit_b := 0 -> a op 0
              AB0  : both := 0    -> target 0
            digit 0 never occurs in training (digits 1-9): extrapolation for every model.
  pendulum  every test image, targets recomputed with the generator's formula
            (generate_data_pendulum.py; reproduces the labels to 6e-5):
              true : both concepts true
              T0   : theta := 0     (inside the range [-200, 200]; normalised value 0)
              T2   : theta := +2.02 (nearest training value, control: gate 2.02 instead of 0)
            phi := 0 is undefined (the shadow formula divides by tan(phi)).
  lidc      no ground truth exists for a nodule with a 0 rating / 0 mm; we report how the
            prediction changes relative to the normal (all-true) intervention:
              <concept>0 : that concept := 0 raw, the others true;   all0 : every concept := 0
            metrics: bacc w.r.t. the original label, flip rate, mean |delta P(malignant)|.

Output: outputs/results/benchmark/<dataset>/raw_zero_eval.csv (one row per model x seed)
Usage : python scripts/eval_raw_zero.py --dataset pendulum [--models cem_linear_raw cem]
"""
import argparse, csv, math, os, sys
from types import SimpleNamespace
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from torch.utils.data import DataLoader
import scripts.run_benchmark as rb

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="mnist", choices=["mnist", "mnist0", "pendulum", "lidc"])
ap.add_argument("--models", nargs="+", default=None)
ap.add_argument("--seeds", type=int, default=30)
ap.add_argument("--device", default=None)
a = ap.parse_args()
if a.models is None:
    a.models = (["cem_linear_raw", "cem", "cem_linear", "cem_linear_noln", "cbm"] if a.dataset.startswith("mnist")
                else ["cem_linear_raw", "cem"])
os.chdir(rb.ROOT)
dev = rb.get_device(a.device)
rb.BIN_EPS = 1e-4 if a.dataset == "mnist0" else 0.0
args = SimpleNamespace(dataset=a.dataset, operators=["+", "x"], max_train=None, num_workers=0)


def norm(raw, lo, hi):
    return 2 * (raw - lo) / (hi - lo) - 1


def load_model(m, D, seed):
    ck = rb.MODEL_ROOT() / a.dataset / f"{m}_seed{seed}.pt"
    if not ck.exists():
        return None
    model = rb.ConceptModel(m, D["encoder"](), len(D["concepts"]), D["n_out"], 16, 64, 2, 0.1,
                            lo=D["lo"], hi=D["hi"]).to(dev)
    sd = {k: v for k, v in torch.load(ck, map_location=dev, weights_only=False)["state_dict"].items()
          if k not in ("lo", "hi")}
    model.load_state_dict(sd, strict=False)
    return model.eval()


@torch.no_grad()
def predict(model, X, Cn, bs=256):
    out = []
    for i in range(0, len(X), bs):
        o, _ = model(X[i:i + bs].to(dev).float(), Cn[i:i + bs].to(dev))
        out.append(o.cpu())
    return torch.cat(out)


def collect(ds, half=False):
    xs, cs, ys = [], [], []
    for x, c, y in DataLoader(ds, batch_size=256, shuffle=False):
        xs.append(x.half() if half else x); cs.append(c.float()); ys.append(y)
    return torch.cat(xs), torch.cat(cs), torch.cat(ys)


# ---------------------------------------------------------------- cases per dataset
def pend_target(theta, phi):
    """generate_data_pendulum.py: (shade_length, shade_mid) from the angles (centesimal degrees)."""
    def proj(p, x0, y0, base=-0.5):
        b = y0 - x0 * math.tan(p); return (base - b) / math.tan(p)
    t, p = theta * math.pi / 200, phi * math.pi / 200
    bx, by = 10 + 9.5 * math.sin(t), 10.5 - 9.5 * math.cos(t)
    u, v = proj(p, 10.0, 10.5), proj(p, bx, by)
    return max(3, abs(u - v)), (u + v) / 2


def regression_cases(D, C):
    lo, hi = D["lo"].float(), D["hi"].float()
    raw = lo + (C + 1) / 2 * (hi - lo)
    if a.dataset.startswith("mnist"):
        A, B = raw[:, 0].round(), raw[:, 1].round()
        mul = torch.tensor([o == "x" for o in D["test"].base.operator_list])
        f = lambda x_, y_: torch.where(mul, x_ * y_, x_ + y_).view(-1, 1)
        Z = torch.zeros_like(A)
        cases = {"true": (A, B), "A0": (Z, B), "B0": (A, Z), "AB0": (Z, Z)}
        groups = {"add": ~mul, "mul": mul}
        return {k: (torch.stack(v, 1), f(*v)) for k, v in cases.items()}, groups
    th, ph = raw[:, 0], raw[:, 1]
    tgt = lambda T: torch.tensor([pend_target(t, p) for t, p in zip(T.tolist(), ph.tolist())])
    cases = {"true": th, "T0": torch.zeros_like(th), "T2": torch.full_like(th, 2.0202)}
    return {k: (torch.stack([T, ph], 1), tgt(T)) for k, T in cases.items()}, {}


rows = []
if a.dataset in ("mnist", "mnist0", "pendulum"):
    D = rb.load_dataset(args, 41)                       # same data for every seed
    X, C, Y = collect(D["test"], half=a.dataset == "pendulum")
    cases, groups = regression_cases(D, C)
    assert (cases["true"][1] - Y.view(len(Y), -1)).abs().max() < 1e-3, "target formula mismatch"
    lo, hi = D["lo"].float(), D["hi"].float()
    ym, ysd = D["y_mean"].cpu(), D["y_std"].cpu()
    for m in a.models:
        for seed in range(41, 41 + a.seeds):
            model = load_model(m, D, seed)
            if model is None:
                continue
            row = {"model": m, "seed": seed}
            for name, (raw_c, yt) in cases.items():
                pred = predict(model, X, norm(raw_c, lo, hi)) * ysd + ym
                err = (pred - yt).abs()
                row[f"{name}_mae"] = err.mean().item()
                for j in range(err.shape[1] if err.shape[1] > 1 else 0):
                    row[f"{name}_mae{j}"] = err[:, j].mean().item()
                for g, msk in groups.items():
                    row[f"{name}_{g}_mae"] = err[msk].mean().item()
            rows.append(row)
            print(m, seed, {k: round(v, 3) for k, v in row.items() if k.count("_") == 1 and k.endswith("_mae")}, flush=True)
            del model; rb.free_device_memory()
else:                                                   # lidc: split changes with the seed
    for seed in range(41, 41 + a.seeds):
        D = rb.load_dataset(args, seed)
        X, C, Y = collect(D["test"])
        lo, hi = D["lo"].float(), D["hi"].float()
        names = D["concepts"]
        z0 = norm(torch.zeros_like(lo), lo, hi)        # normalised value of a raw 0, per concept
        cases = {"true": C}
        for j, n in enumerate(names):
            c = C.clone(); c[:, j] = z0[j]; cases[f"{n}0"] = c
        cases["all0"] = z0.expand_as(C).clone()
        for m in a.models:
            model = load_model(m, D, seed)
            if model is None:
                continue
            row = {"model": m, "seed": seed, "n_test": len(Y)}
            base = None
            for name, cn in cases.items():
                p = predict(model, X, cn, bs=32).softmax(1)[:, 1]
                yhat = (p > 0.5).long()
                row[f"{name}_bacc"] = float(np.mean([(yhat[Y == k] == k).float().mean().item() for k in (0, 1)]))
                row[f"{name}_pmal"] = p.mean().item()
                if base is None:
                    base = (p, yhat)
                else:
                    row[f"{name}_flip"] = (yhat != base[1]).float().mean().item()
                    row[f"{name}_dp"] = (p - base[0]).abs().mean().item()
            rows.append(row)
            print(m, seed, round(row["true_bacc"], 3), "all0 bacc", round(row["all0_bacc"], 3),
                  "flip", round(row["all0_flip"], 3), flush=True)
            del model; rb.free_device_memory()
        del D, X; rb._CACHE.clear(); rb.free_device_memory()

out_csv = rb.ROOT / f"outputs/results/benchmark/{a.dataset}/raw_zero_eval.csv"
with open(out_csv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", out_csv)
