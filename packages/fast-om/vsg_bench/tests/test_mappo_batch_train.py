import pytest
import torch
from vsg_bench.envpool_backend import ROOT
from vsg_bench.train_mappo_batch import train
from vsg_bench.tests.test_mappo_batch import source


def same(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:same(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b,strict=True):same(x,y)
    else:assert a==b


def test_multi_grid_training_resume_and_budget(tmp_path):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):pytest.skip('Native extension required')
    config=dict(seed=7,num_envs=3,num_threads=2,rollout_steps=4,batch=3,hidden_dim=8,deviation_window_s=.02)
    full=train(source(),'mappo_stab',60,tmp_path/'full',**config)
    train(source(),'mappo_stab',21,tmp_path/'first',preserve_rollout=True,**config)
    resumed=train(source(),'mappo_stab',39,tmp_path/'second',resume=tmp_path/'first/checkpoint.pt')
    assert full['joint_steps']==resumed['joint_steps']==60
    assert full['vector_steps']==20 and full['nominal_agent_slots']==120
    a=torch.load(tmp_path/'full/checkpoint.pt',weights_only=True)
    b=torch.load(tmp_path/'second/checkpoint.pt',weights_only=True)
    for key in ['policy','optimizer','runner_state']:same(a[key],b[key])
    assert full['episodes']==resumed['episodes']
    with pytest.raises(ValueError,match='divisible'):train(source(),'mappo_stab',2,tmp_path/'invalid',num_envs=3)
