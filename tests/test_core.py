import sys, unittest
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.losses import FocalLoss, BSCEGRALoss
from src.metrics import ece_score, risk_coverage
from src.data import NPZImageDataset

class CoreTests(unittest.TestCase):
    #检查数据加载后，图像和标签的形状、数值范围等是否符合预期。如果数据维度错误，模型可能无法训练。
    def test_dataset_shape_and_range(self):
        ds=NPZImageDataset(np.zeros((4,28,28),dtype=np.uint8),np.array([[0],[1],[0],[1]]))
        x,y=ds[0]; self.assertEqual(tuple(x.shape),(1,28,28)); self.assertGreaterEqual(float(x.min()),0); self.assertLessEqual(float(x.max()),1); self.assertIn(int(y),[0,1])
    #检查损失函数是否能正常计算，反向传播产生的梯度是否为有限数值。
    #若损失出现 NaN 或 inf，训练可能不稳定或无法更新模型参数。
    def test_losses_have_finite_gradients(self):
        for loss_fn in [FocalLoss(2),BSCEGRALoss(1,2)]:
            logits=torch.randn(8,2,requires_grad=True); y=torch.randint(0,2,(8,)); loss=loss_fn(logits,y); loss.backward()
            self.assertTrue(torch.isfinite(loss)); self.assertIsNotNone(logits.grad); self.assertTrue(torch.isfinite(logits.grad).all())
    #检查评价指标的计算是否符合预期，例如输入预测和标签后，准确率等指标是否计算正确。
    def test_bsce_stop_gradient(self):
        logits = torch.tensor([[1.0, -0.2], [-0.4, 0.7]], requires_grad=True)
        labels = torch.tensor([1, 1])
        probs = logits.softmax(dim=1)
        residual = probs - torch.nn.functional.one_hot(labels, 2)
        weights = residual.norm(dim=1)
        expected = weights.detach()[:, None] * residual.detach() / len(labels)
        gradient, = torch.autograd.grad(BSCEGRALoss()(logits, labels), logits)
        torch.testing.assert_close(gradient, expected)
        ce = torch.nn.functional.cross_entropy(logits, labels, reduction='none')
        attached, = torch.autograd.grad((weights * ce).mean(), logits)
        self.assertFalse(torch.allclose(gradient, attached))

    def test_metrics(self):
        probs=np.array([[.9,.1],[.2,.8],[.6,.4],[.3,.7]])
        y=np.array([0,1,1,1]); ece,bins=ece_score(probs,y,5); self.assertGreaterEqual(ece,0); self.assertEqual(sum(b['count'] for b in bins),4)
        cov,risk,stats=risk_coverage(probs,y); self.assertEqual(len(cov),4); self.assertEqual(len(risk),4); self.assertIn('aurc',stats)

if __name__=='__main__': unittest.main()
