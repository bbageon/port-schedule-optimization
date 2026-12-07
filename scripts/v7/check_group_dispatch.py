"""Small end-to-end wiring check on the frozen debug schedule; never uses evaluation inputs."""
import argparse
import torch

import group_dispatch_training as gt


def main(stage):
    torch.set_num_threads(1)
    root = gt.ROOT / "smoke"
    info = gt.campaign.FROZEN / "outputs/reports/yr332_month_cranes/smoke-input.json"
    manifests = gt.campaign.FROZEN / "build/yr332_month_cranes"
    if stage == "collect":
        for i in (0, 1):
            folder = root / str(i)
            row = gt.replay(folder, gt.ct.START, info, manifests, 92070+i, gt.ct.est.pls.HORIZON)
            gt.save(folder / "checked.json", row)
        return
    cfg = gt.campaign.verified()
    rows = [gt.read(root / str(i) / "checked.json") for i in (0, 1)]
    advantages = gt.advantages([r["weighted"] for r in rows])
    assert all(advantages) and all(r["complete"] and r["choices"] > 0 for r in rows)
    episodes = [(root / str(i) / "actions.gz", row["choices"], advantages[i]) for i, row in enumerate(rows)]
    device = gt.device_for("train", "cuda")
    checks = {}
    for arm in gt.campaign.ARMS:
        target = root / f"{arm}.pt"
        epochs = gt.update(gt.ct.START, target, episodes, arm, cfg, device)
        net, _, _ = gt.ct.est.restore(target, device="cpu")
        initial, _, _ = gt.ct.est.restore(gt.ct.START, device="cpu")
        step = (gt.ct.est.get_vector(net) - gt.ct.est.get_vector(initial)).norm().item()
        assert step > 0 and epochs[0]["grad_norm"] > 0
        checks[arm] = dict(epochs=epochs, parameter_step=step)
    gt.save(gt.OUT / "smoke.json", dict(scope="two trajectories on debug input only",
            registration=gt.sha(gt.campaign.REG), input=gt.read(info)["sha256"],
            device=torch.cuda.get_device_name(), choices=[r["choices"] for r in rows],
            truck_counts=[r["trucks"] for r in rows], ship_counts=[r["ships"] for r in rows],
            weighted=[r["weighted"] for r in rows], checks=checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "fit"])
    main(parser.parse_args().stage)
