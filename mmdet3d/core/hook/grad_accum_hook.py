from mmcv.runner.hooks import HOOKS, Hook
from torch.nn.utils import clip_grad


@HOOKS.register_module()
class GradientCumulativeOptimizerHook(Hook):

    def __init__(self, cumulative_iters=1, grad_clip=None):
        assert cumulative_iters >= 1
        self.cumulative_iters = cumulative_iters
        self.grad_clip = grad_clip

    def clip_grads(self, params):
        params = list(
            filter(lambda p: p.requires_grad and p.grad is not None, params))
        if len(params) > 0:
            return clip_grad.clip_grad_norm_(params, **self.grad_clip)

    def before_train_epoch(self, runner):
        runner.model.zero_grad()
        runner.optimizer.zero_grad()

    def after_train_iter(self, runner):
        cur_iter = runner.inner_iter + 1
        epoch_iters = len(runner.data_loader)
        remainder_iters = epoch_iters % self.cumulative_iters
        is_last_iter = cur_iter == epoch_iters

        if cur_iter % self.cumulative_iters == 1:
            runner.model.zero_grad()
            runner.optimizer.zero_grad()

        loss_factor = self.cumulative_iters
        if is_last_iter and remainder_iters > 0:
            loss_factor = remainder_iters

        (runner.outputs['loss'] / loss_factor).backward()

        if cur_iter % self.cumulative_iters == 0 or is_last_iter:
            if self.grad_clip is not None:
                grad_norm = self.clip_grads(runner.model.parameters())
                if grad_norm is not None:
                    runner.log_buffer.update({'grad_norm': float(grad_norm)},
                                             runner.outputs['num_samples'])
            runner.optimizer.step()
            runner.model.zero_grad()
            runner.optimizer.zero_grad()
