_base_ = [
    './sst_waymoD5_1x_3class_centerhead_rsv.py',
]

data = dict(
    samples_per_gpu=2,
    train=dict(
        dataset=dict(
            load_interval=2,
        ),
    ),
)

optimizer_config = dict(
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=2,
    grad_clip=dict(max_norm=10, norm_type=2),
)
