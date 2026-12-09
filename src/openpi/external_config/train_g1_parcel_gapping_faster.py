from openpi.training.config import (
    AssetsConfig,
    DataConfig,
    LeRobotGalbotG1DataConfig,
    TrainConfig,
    pi0_config,
)
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders

_MODEL_CONFIG = pi0_config.Pi0FasterConfig(
    pi05=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m",
    remat_policy="nothing_saveable",
    num_action_samples=4,
    action_horizon=50,
    max_delay=10,
    zero_delay_prob=0.5,
    mix_prob=0.5,
    alpha=0.6,
    u0=0.9,
)

my_config = TrainConfig(
    name="train_g1_parcel_gapping_faster",
    project_name="sla-faster-g1-parcel-gapping",
    model=_MODEL_CONFIG,
    data=LeRobotGalbotG1DataConfig(
        repo_id="/mnt/data3/jiangxirui/datasets/processed/parcel_gapping_lerobot_v3_rel50",
        assets=AssetsConfig(
            assets_dir="/mnt/data3/jiangxirui/train_outputs/sla_faster/assets",
            asset_id="train_g1_parcel_gapping_faster",
        ),
        use_delta_actions=True,
        use_quantile_norm=True,
        base_config=DataConfig(prompt_from_task=True),
    ),
    state_dropout_prob=0.5,
    freeze_filter=_MODEL_CONFIG.get_freeze_filter(),
    weight_loader=weight_loaders.CheckpointWeightLoader(
        "/mnt/data3/jiangxirui/models/pretrained/sla/params"
    ),
    assets_base_dir="/mnt/data3/jiangxirui/train_outputs/sla_faster/assets",
    checkpoint_base_dir="/mnt/data3/jiangxirui/train_outputs/sla_faster",
    num_train_steps=15_000,
    save_interval=3_000,
    keep_period=3_000,
    log_interval=50,
    batch_size=64,
    num_workers=8,
    fsdp_devices=2,
    ema_decay=0.999,
    lr_schedule=_optimizer.CosineDecaySchedule(
        warmup_steps=500,
        peak_lr=4e-5,
        decay_steps=15_000,
        decay_lr=4e-6,
    ),
    wandb_enabled=True,
    log_backend="swanlab",
    log_mode="online",
    swanlab_api_key="AYD2zteWSNmfQwa12UgFM",
    # Spatial Forcing / SLA alignment configs
    align_enabled=True,
    align_target_model="auto",
    vggt_weight_path="/mnt/data3/jiangxirui/models/pretrained/sla/omnivggt",
    vla_layers_align=12,
    vla_adapt_layers_align=False,
    vggt_layers_align=-1,
    vggt_adapt_layers_align=False,
    pooling_func="bilinear",
    use_vggt_pe=True,
    use_vlm_norm=True,
    align_loss_coeff=0.5,
    ignore_img_padding_area=True,
    use_camera_params=False,
    load_SF_offline="/mnt/data3/jiangxirui/train_outputs/sla_faster/align_cache/parcel_gapping_lerobot_v3_rel50_omnivggt_layer-1_pe1",
    align_device_mode="shared",
    align_vggt_devices=2,
    align_feature_batch_size=64,
)
