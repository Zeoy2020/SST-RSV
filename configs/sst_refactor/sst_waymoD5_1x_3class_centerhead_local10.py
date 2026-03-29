_base_ = [
    './sst_waymoD5_1x_3class_centerhead.py',
]

model = dict(
    backbone=dict(
        checkpoint_blocks=[],
    ),
)

data = dict(
    samples_per_gpu=4,
    train=dict(
        dataset=dict(
            load_interval=2,
        ),
    ),
)
