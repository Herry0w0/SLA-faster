import functools
import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision."""
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0Faster(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0FasterConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
                remat_policy=config.remat_policy,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                remat_policy="nothing_saveable",
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        self.deterministic = True
        self.max_delay = config.max_delay
        if not (0 <= self.max_delay < self.action_horizon):
            raise ValueError(
                f"max_delay ({self.max_delay}) must satisfy 0 <= max_delay < action_horizon ({self.action_horizon})"
            )
        self.zero_delay_prob = config.zero_delay_prob
        if not (0.0 <= self.zero_delay_prob <= 1.0):
            raise ValueError(f"zero_delay_prob ({self.zero_delay_prob}) must be in [0.0, 1.0]")
        self.mix_prob = config.mix_prob
        if not (0.0 <= self.mix_prob <= 1.0):
            raise ValueError(f"mix_prob ({self.mix_prob}) must be in [0.0, 1.0]")
        self.alpha = config.alpha
        if not (self.alpha > 0.0):
            raise ValueError(f"alpha ({self.alpha}) must be > 0.0")
        self.u0 = config.u0
        if not (0.0 < self.u0 < 1.0):
            raise ValueError(f"u0 ({self.u0}) must be in (0.0, 1.0)")
        self.num_action_samples = int(config.num_action_samples)
        if self.num_action_samples < 1:
            raise ValueError(f"num_action_samples ({self.num_action_samples}) must be >= 1")

    def sample_delay(self, rng: at.KeyArrayLike, batch_size: int) -> jax.Array:
        """Sample delay with explicit P(delay=0)=zero_delay_prob and uniform [1, max_delay] otherwise."""
        if self.max_delay <= 0:
            return jnp.zeros((batch_size,), dtype=jnp.int32)
        zero_rng, nonzero_rng = jax.random.split(rng)
        is_zero = jax.random.bernoulli(zero_rng, self.zero_delay_prob, (batch_size,))
        nonzero_delay = jax.random.randint(nonzero_rng, (batch_size,), 1, self.max_delay + 1)
        return jnp.where(is_zero, jnp.zeros((batch_size,), dtype=jnp.int32), nonzero_delay)

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            ar_mask += [False] * image_tokens.shape[1]

        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b ah"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b ah emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        time_emb = jax.vmap(
            functools.partial(
                posemb_sincos, embedding_dim=self.action_in_proj.out_features, min_period=4e-3, max_period=4.0
            )
        )(timestep)
        if self.pi05:
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            action_time_tokens = jnp.concatenate([action_tokens, time_emb], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @at.typecheck
    def embed_multi_suffix(
        self,
        obs: _model.Observation,
        noisy_actions: at.Float[at.Array, "b k ah ad"],
        timestep: at.Float[at.Array, "b k ah"],
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s s"],
        at.Int[at.Array, "1 s"],
        at.Float[at.Array, "b s emb"] | None,
        int,
    ]:
        """Pack K independent (delay, time, noise) action suffixes with a block-diagonal self-attention mask."""
        b, k, ah, _ = noisy_actions.shape
        action_tokens = self.action_in_proj(noisy_actions)
        time_emb = jax.vmap(
            functools.partial(
                posemb_sincos, embedding_dim=self.action_in_proj.out_features, min_period=4e-3, max_period=4.0
            )
        )(timestep.reshape(b * k, ah)).reshape(b, k, ah, -1)

        if self.pi05:
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            per_draw_tokens = action_tokens
            s1 = ah
            adarms_cond = time_emb.reshape(b, k * ah, -1)
            single_ar = jnp.array([True] + [False] * (ah - 1))
        else:
            state_token = jnp.broadcast_to(
                self.state_proj(obs.state)[:, None, None, :],
                (b, k, 1, action_tokens.shape[-1]),
            )
            action_time_tokens = jnp.concatenate([action_tokens, time_emb], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            per_draw_tokens = jnp.concatenate([state_token, action_time_tokens], axis=2)
            s1 = 1 + ah
            adarms_cond = None
            single_ar = jnp.array([True, True] + [False] * (ah - 1))

        packed_tokens = per_draw_tokens.reshape(b, k * s1, -1)
        single_mask = make_attn_mask(jnp.ones((b, s1), dtype=jnp.bool_), single_ar)
        block_eye = jnp.eye(k, dtype=jnp.bool_)[None, :, None, :, None]
        suffix_self_mask = jnp.logical_and(block_eye, single_mask[:, None, :, None, :]).reshape(b, k * s1, k * s1)
        pos_offset = jnp.tile(jnp.arange(s1, dtype=jnp.int32), (k,))[None, :]
        return packed_tokens, suffix_self_mask, pos_offset, adarms_cond, s1

    def _compute_multi_suffix_action_loss(
        self,
        rng_tuple: tuple[at.KeyArrayLike, at.KeyArrayLike, at.KeyArrayLike, at.KeyArrayLike],
        observation: _model.Observation,
        actions: _model.Actions,
        prefix_mask: at.Bool[at.Array, "b p"],
        kv_cache: _gemma.KVCache,
    ) -> at.Float[at.Array, ""]:
        noise_rng, time_rng, delay_rng, type_rng = rng_tuple
        b, ah, ad = actions.shape
        k = self.num_action_samples

        noise = jax.random.normal(noise_rng, (b, k, ah, ad))
        delay = jax.vmap(lambda r: self.sample_delay(r, b))(jax.random.split(delay_rng, k)).T
        prefix_action_mask = jnp.arange(ah)[None, None, :] < delay[:, :, None]

        time_const = jax.random.beta(time_rng, 1.5, 1, (b, k, 1)) * 0.999 + 0.001
        time_const = jnp.broadcast_to(time_const, (b, k, ah))
        time_has = jax.vmap(
            lambda tc, d: self.compute_HAS(tc, d, alpha=self.alpha, u0=self.u0),
            in_axes=(1, 1),
            out_axes=1,
        )(time_const, delay)

        use_has = jax.random.bernoulli(type_rng, self.mix_prob, (b, k, 1))
        time = jnp.where(use_has, time_has, time_const)
        time = jnp.where(prefix_action_mask, 0.0, time)

        x_t = time[..., None] * noise + (1.0 - time[..., None]) * actions[:, None, :, :]
        u_t = noise - actions[:, None, :, :]

        packed_suffix, suffix_self_mask, pos_offset, adarms_cond, s1 = self.embed_multi_suffix(observation, x_t, time)
        prefix_cross_mask = jnp.broadcast_to(prefix_mask[:, None, :], (b, k * s1, prefix_mask.shape[1]))
        full_suffix_mask = jnp.concatenate([prefix_cross_mask, suffix_self_mask], axis=-1)
        suffix_positions = jnp.sum(prefix_mask, axis=-1)[:, None] + pos_offset

        (_, suffix_out), _ = self.PaliGemma.llm(
            [None, packed_suffix],
            mask=full_suffix_mask,
            positions=suffix_positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        suffix_out = suffix_out.reshape(b, k, s1, -1)[:, :, -ah:, :]
        v_t = self.action_out_proj(suffix_out)

        per_step_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        postfix_action_mask = jnp.logical_not(prefix_action_mask)
        draw_losses = jnp.sum(per_step_loss * postfix_action_mask, axis=(0, 2)) / (
            jnp.sum(postfix_action_mask, axis=(0, 2)) + 1e-8
        )
        return jnp.mean(draw_losses)

    def compute_HAS(
        self, time: jax.Array, delay: jax.Array | None = None, alpha: float = 1.0, u0: float = 0.9
    ) -> jax.Array:
        """Horizon-Aware Schedule mapping global flow time to per-action-index flow time."""
        i = jnp.arange(self.action_horizon)[None, :]
        i_valid = jnp.maximum(i - delay[:, None], 0)
        denom = jnp.maximum(self.action_horizon - 1 - delay, 1)[:, None]

        j = i_valid / denom
        u = (1 - j**alpha) * u0

        if time.ndim == 3:
            u = u[None, :, :]

        time_schedule = (time - u) / (1 - u)
        return jnp.clip(time_schedule, 0.0, 1.0)

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, ""]:
        preprocess_rng, noise_rng, time_rng, delay_rng, type_rng = jax.random.split(rng, 5)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        if self.num_action_samples > 1:
            prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
            prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
            prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
            _, kv_cache = self.PaliGemma.llm(
                [prefix_tokens, None], mask=prefix_attn_mask, positions=prefix_positions, adarms_cond=[None, None]
            )
            return self._compute_multi_suffix_action_loss(
                (noise_rng, time_rng, delay_rng, type_rng), observation, actions, prefix_mask, kv_cache
            )

        b, ah, _ = actions.shape
        noise = jax.random.normal(noise_rng, actions.shape)

        delay = self.sample_delay(delay_rng, b)
        prefix_action_mask = jnp.arange(ah)[None, :] < delay[:, None]

        time_const = jax.random.beta(time_rng, 1.5, 1, (b, 1)) * 0.999 + 0.001
        time_const = jnp.broadcast_to(time_const, (b, ah))
        time_has = self.compute_HAS(time_const, delay, alpha=self.alpha, u0=self.u0)

        use_has = jax.random.bernoulli(type_rng, self.mix_prob, (b, 1))
        time = jnp.where(use_has, time_has, time_const)
        time = jnp.where(prefix_action_mask, 0.0, time)

        x_t = time[..., None] * noise + (1 - time[..., None]) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        postfix_action_mask = jnp.logical_not(prefix_action_mask)
        return jnp.sum(loss * postfix_action_mask) / (jnp.sum(postfix_action_mask) + 1e-8)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        delay: at.Int[at.Array, "b"] | None = None,
        action_prefix: at.Float[at.Array, "b ah ad"] | None = None,
        infer_time_schedule: str | None = None,
        alpha: float | None = None,
        u0: float | None = None,
    ) -> _model.Actions:
        if infer_time_schedule is None:
            infer_time_schedule = "HAS" if self.mix_prob > 0 else "const"
        if alpha is None:
            alpha = self.alpha
        if u0 is None:
            u0 = self.u0

        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]

        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        if delay is None:
            delay = jnp.zeros((batch_size,), dtype=jnp.int32)
            action_prefix = jnp.zeros((batch_size, self.action_horizon, self.action_dim))

        assert action_prefix.shape == (batch_size, self.action_horizon, self.action_dim)

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        prefix_action_mask = jnp.arange(self.action_horizon)[None, :] < delay[:, None]

        def step(carry, _):
            x_t, time = carry
            x_t = jnp.where(prefix_action_mask[..., None], action_prefix, x_t)
            time_ = jnp.broadcast_to(time, batch_size)
            time_ = jnp.where(prefix_action_mask, 0.0, time_[:, None])

            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time_)
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask_step = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask_step, suffix_attn_mask], axis=-1)
            positions_step = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions_step,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            x_next = x_t + dt * v_t
            return (x_next, time + dt), None

        def step_adaptive(carry, step_params):
            x_t, _ = carry
            x_t = jnp.where(prefix_action_mask[..., None], action_prefix, x_t)
            t_curr, dt_curr = step_params

            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, t_curr)
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask_step = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask_step, suffix_attn_mask], axis=-1)
            positions_step = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions_step,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            x_next = x_t + dt_curr[..., None] * v_t
            return (x_next, None), None

        if infer_time_schedule == "const":
            (x_0, _), _ = jax.lax.scan(step, (noise, 1.0), None, length=num_steps)
        elif infer_time_schedule == "HAS":
            base_times = jnp.linspace(1.0, 0.0, num_steps + 1)[:, None, None]
            t_schedule = self.compute_HAS(base_times, delay, alpha=alpha, u0=u0)
            t_schedule = jnp.where(prefix_action_mask[None, :, :], 0.0, t_schedule)
            dt_schedule = t_schedule[1:] - t_schedule[:-1]
            t_starts = t_schedule[:-1]
            (x_0, _), _ = jax.lax.scan(step_adaptive, (noise, None), (t_starts, dt_schedule), length=num_steps)
        else:
            raise ValueError(f"Invalid infer_time_schedule: {infer_time_schedule}")

        return jnp.where(prefix_action_mask[..., None], action_prefix, x_0)

    def sample_actions_streaming_init(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        delay: at.Int[at.Array, "b"] | None = None,
        action_prefix: at.Float[at.Array, "b ah ad"] | None = None,
        alpha: float | None = None,
        u0: float | None = None,
    ):
        """Precomputes kv_cache and time schedules before streaming."""
        alpha = self.alpha if alpha is None else alpha
        u0 = self.u0 if u0 is None else u0

        observation = _model.preprocess_observation(None, observation, train=False)
        batch_size = observation.state.shape[0]

        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        if delay is None:
            delay = jnp.zeros((batch_size,), dtype=jnp.int32)
            action_prefix = jnp.zeros((batch_size, self.action_horizon, self.action_dim))

        assert action_prefix.shape == (batch_size, self.action_horizon, self.action_dim)

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask_init = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask_init, positions=positions)

        prefix_action_mask = jnp.arange(self.action_horizon)[None, :] < delay[:, None]

        time = jnp.linspace(1.0, 0.0, num_steps + 1)[:, None, None]
        t_schedule = self.compute_HAS(time, delay, alpha=alpha, u0=u0)
        t_schedule = jnp.where(prefix_action_mask[None, :, :], 0.0, t_schedule)

        dt_schedule = t_schedule[1:] - t_schedule[:-1]
        t_starts = t_schedule[:-1]
        is_ready_after_step = t_schedule[1:] < 0.01

        already_output_init = prefix_action_mask

        return (
            noise,
            already_output_init,
            t_starts,
            dt_schedule,
            is_ready_after_step,
            kv_cache,
            prefix_mask,
            prefix_action_mask,
            action_prefix,
            observation,
        )

    def sample_actions_streaming_step(
        self,
        x_t: jax.Array,
        already_output: jax.Array,
        t_curr: jax.Array,
        dt_curr: jax.Array,
        step_ready: jax.Array,
        kv_cache,
        prefix_mask: jax.Array,
        prefix_action_mask: jax.Array,
        action_prefix: jax.Array,
        observation: _model.Observation,
    ):
        """Single streaming step, designed to be called asynchronously in a host loop."""
        x_t = jnp.where(prefix_action_mask[..., None], action_prefix, x_t)

        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, t_curr)
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        assert prefix_out is None
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        x_next = x_t + dt_curr[..., None] * v_t
        x_next = jnp.where(prefix_action_mask[..., None], action_prefix, x_next)

        newly_ready = step_ready & ~already_output
        already_output_next = already_output | step_ready

        return x_next, already_output_next, newly_ready
