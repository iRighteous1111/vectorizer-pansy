"""Train StructureHintNet on procedural shape structure labels and export ONNX + VCW + parity fixture."""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import onnx
import onnxruntime as ort

from model import count_parameters
from struct_data_gen import (
    ML_STRUCT_GENERATOR_ID,
    ML_STRUCT_SEED,
    build_struct_validation_set,
    generate_struct_sample,
)
from struct_model import StructureHintNet, export_struct_vcw

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def make_batch(rng: np.random.Generator, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, cs, ss, ems = [], [], [], []
    for _ in range(batch_size):
        rgb, cm, sm, em = generate_struct_sample(rng, 128)
        xs.append(np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0)
        cs.append(cm[None, ...])
        ss.append(sm[None, ...])
        ems.append(em[None, ...])
    return (
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(cs)),
        torch.from_numpy(np.stack(ss)),
        torch.from_numpy(np.stack(ems)),
    )


def evaluate(
    model: StructureHintNet,
    vx: torch.Tensor,
    vc: torch.Tensor,
    vs: torch.Tensor,
    vem: torch.Tensor,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    tp = 0
    fp = 0
    fn = 0
    straight_ok = 0
    straight_tot = 0
    with torch.no_grad():
        for i in range(0, vx.shape[0], 16):
            p = model(vx[i : i + 16].to(device)).cpu()
            pc = p[:, 0]
            ps = p[:, 1]
            tc = vc[i : i + 16, 0]
            ts = vs[i : i + 16, 0]
            em = vem[i : i + 16, 0]

            # Local peak precision/recall with 2px dilation tolerance
            tc_dil = F.max_pool2d(tc.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1) > 0.55
            pc_dil = F.max_pool2d(pc.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1) > 0.42
            pred_pos = pc > 0.42
            targ_pos = tc > 0.65

            tp += int((pred_pos & tc_dil).sum().item())
            fp += int((pred_pos & (~tc_dil)).sum().item())
            fn += int((targ_pos & (~pc_dil)).sum().item())

            valid = (em > 0.5) & ((ts > 0.75) | (ts < 0.25))
            if valid.any():
                pred_cls = ps[valid] >= 0.5
                targ_cls = ts[valid] >= 0.5
                straight_ok += int((pred_cls == targ_cls).sum().item())
                straight_tot += int(valid.sum().item())

    model.train()
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    corner_f1 = (2 * prec * rec / max(1e-6, prec + rec)) if (prec + rec) > 0 else 0.0
    straight_acc = straight_ok / max(1, straight_tot)
    return corner_f1, straight_acc


def main() -> None:
    torch.manual_seed(ML_STRUCT_SEED & 0xFFFF_FFFF)
    np.random.seed(ML_STRUCT_SEED & 0xFFFF_FFFF)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    steps = 2000 if is_cuda else 500
    batch_size = 24 if is_cuda else 16

    model = StructureHintNet().to(device)
    print(f"[ml-struct] generator={ML_STRUCT_GENERATOR_ID} device={device} params={count_parameters(model)} steps={steps}")

    vx_np, vc_np, vs_np, vem_np = build_struct_validation_set(96, ML_STRUCT_SEED + 777)
    vx, vc, vs, vem = map(torch.from_numpy, (vx_np, vc_np, vs_np, vem_np))

    rng = np.random.default_rng(ML_STRUCT_SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        bx, bc, bs, bem = make_batch(rng, batch_size)
        bx, bc, bs, bem = bx.to(device), bc.to(device), bs.to(device), bem.to(device)

        pred = model(bx)
        pc = pred[:, 0:1].clamp(1e-5, 1.0 - 1e-5)
        ps = pred[:, 1:2].clamp(1e-5, 1.0 - 1e-5)

        w_corner = 1.0 + 12.0 * bc
        bce_c = -(bc * torch.log(pc) + (1.0 - bc) * torch.log(1.0 - pc))
        loss_corner = ((pc - bc) ** 2 * w_corner + 0.35 * bce_c * w_corner).mean()

        bce_s = -(bs * torch.log(ps) + (1.0 - bs) * torch.log(1.0 - ps))
        loss_straight = (bce_s * bem).sum() / bem.sum().clamp(min=1.0)

        loss = loss_corner + 0.5 * loss_straight

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step == 1 or step % 250 == 0 or step == steps:
            cf1, sacc = evaluate(model, vx, vc, vs, vem, device)
            elapsed = time.perf_counter() - t0
            print(f"step {step:4d}/{steps} | loss={loss.item():.4f} | val_corner_f1={cf1:.3f} | val_straight_acc={sacc:.3f} | {elapsed:.1f}s")
            score = cf1 + 0.5 * sacc
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model = model.cpu().eval()
    cf1, sacc = evaluate(model, vx, vc, vs, vem, torch.device("cpu"))
    print(f"[ml-struct] final best model: val_corner_f1={cf1:.3f} val_straight_acc={sacc:.3f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = MODELS_DIR / "structure_hint_v1.onnx"
    vcw_path = MODELS_DIR / "structure_hint_v1.vcw"
    fixture_path = MODELS_DIR / "struct_parity_fixture.json"

    dummy = torch.zeros(1, 3, 128, 128, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    export_struct_vcw(model, vcw_path)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    fix_rng = np.random.default_rng(ML_STRUCT_SEED + 9001)
    rgb128, _, _, _ = generate_struct_sample(fix_rng, 128)
    crop16 = rgb128[48:64, 48:64, :]
    inp = np.transpose(crop16, (2, 0, 1)).astype(np.float32)[None, ...] / 255.0
    with torch.no_grad():
        torch_out = model(torch.from_numpy(inp)).numpy()
    ort_out = sess.run(["output"], {"input": inp})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"[ml-struct] onnx vs torch max_abs_diff={max_diff:.6e} vcw_bytes={vcw_path.stat().st_size}")
    assert max_diff < 1e-4

    fixture = {
        "width": 16,
        "height": 16,
        "input_chw": inp[0].reshape(-1).tolist(),
        "output_chw": ort_out[0].reshape(-1).tolist(),
    }
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    print(f"[ml-struct] wrote {onnx_path}, {vcw_path}, {fixture_path}")


if __name__ == "__main__":
    main()
