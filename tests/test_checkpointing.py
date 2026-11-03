import torch

from src.experiments.registry import Registry, load_checkpoint, save_checkpoint


def test_registry_append_only(tmp_path):
    r = Registry(tmp_path / "reg.jsonl")
    r.log("HR-1_f0", "running")
    assert not r.is_complete("HR-1_f0")
    r.log("HR-1_f0", "complete", mae=2.1)
    assert r.is_complete("HR-1_f0")
    assert len((tmp_path / "reg.jsonl").read_text().splitlines()) == 2


def test_checkpoint_resume_restores_state(tmp_path):
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 1)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    loss = m(torch.randn(8, 3)).pow(2).mean()
    loss.backward()
    opt.step()
    save_checkpoint(tmp_path, model=m, optimizer=opt, epoch=4, seed=0, model_cfg={}, train_cfg={},
                    split_ids={"train": ["P1"]}, best_val=1.5, history=[1, 2], exp_id="x", is_best=True)
    m2 = torch.nn.Linear(3, 1)
    opt2 = torch.optim.Adam(m2.parameters(), 1e-3)
    start, best, hist = load_checkpoint(tmp_path, m2, opt2)
    assert start == 5 and best == 1.5 and hist == [1, 2]
    assert torch.equal(m.weight, m2.weight)
    assert opt2.state_dict()["state"][0]["step"] == opt.state_dict()["state"][0]["step"]
    assert (tmp_path / "best.pt").exists()


def test_no_checkpoint_means_fresh_start(tmp_path):
    m = torch.nn.Linear(2, 1)
    assert load_checkpoint(tmp_path, m) == (0, float("inf"), [])
