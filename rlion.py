"""Refined Lion, implemented from Rong et al. (2025), Equation 2."""
import math
import torch


class RefinedLion(torch.optim.Optimizer):
    def __init__(self, params, lr=2e-4, betas=(0.9, 0.99), alpha=10000.,
                 bias_correction=True, weight_decay=0.):
        if lr <= 0 or alpha <= 0 or weight_decay < 0 or not all(0 <= x < 1 for x in betas):
            raise ValueError('Invalid Refined Lion hyperparameters')
        super().__init__(params, dict(lr=lr, betas=betas, alpha=alpha,
                                     bias_correction=bias_correction, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for parameter in group['params']:
                gradient = parameter.grad
                if gradient is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state.update(step=0, momentum=torch.zeros_like(parameter))
                state['step'] += 1
                momentum = state['momentum']
                direction = torch.lerp(momentum, gradient, 1 - beta1)
                factor = group['alpha']
                if group['bias_correction']:
                    factor /= 1 - beta1 ** state['step']
                direction.mul_(factor).atan_()
                parameter.mul_(1 - group['lr'] * group['weight_decay'])
                parameter.add_(direction, alpha=-group['lr'] * 2 / math.pi)
                momentum.lerp_(gradient, 1 - beta2)
        return loss
