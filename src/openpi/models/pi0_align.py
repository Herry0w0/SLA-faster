from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.models import pi0
from openpi.models import pi0_faster
from openpi.models import projectors
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
from openpi.training import align_utils


class Pi0Align(pi0.Pi0):
    def __init__(self, config: Any, rngs: nnx.Rngs):
        super().__init__(config.model, rngs)
        paligemma_config = _gemma.get_config(config.model.paligemma_variant)
        self.vla_layers_align = (
            config.vla_layers_align
            if config.vla_layers_align >= 0
            else paligemma_config.depth + config.vla_layers_align
        )
        self.vla_adapt_layers_align = bool(config.vla_adapt_layers_align)
        self.align_projector = projectors.AlignProjector(paligemma_config.width, config, rngs)
        self.align_loss_coeff = config.align_loss_coeff
        self.align_valid_token_indices = align_utils.load_offline_valid_token_indices(
            getattr(config, "load_SF_offline", None)
        )

    def compute_align_losses(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        align_targets: at.Float[at.Array, "b *layers s d"],
        align_mask: at.Bool[at.Array, "b s"],
        *,
        train: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train, sf_align=True)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        image_token_count = sum((image.shape[1] // 14) * (image.shape[2] // 14) for image in observation.images.values())
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = pi0.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        hidden_capture = _gemma.HiddenCaptureSpec(
            expert_index=0,  # paligemma, not action_expert
            layer_index=None if self.vla_adapt_layers_align else self.vla_layers_align,
            token_count=image_token_count,
        )
        (prefix_out, suffix_out), _, vision_hidden = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
            hidden_capture=hidden_capture,
        )

        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        action_loss = jnp.mean(jnp.square(v_t - u_t))
        if self.align_valid_token_indices is not None and vision_hidden.shape[-2] != align_targets.shape[-2]:
            vision_hidden = jnp.take(
                vision_hidden, jnp.asarray(self.align_valid_token_indices, dtype=jnp.int32), axis=-2
            )
        align_loss = self.align_projector(vision_hidden, align_targets, align_mask)
        loss = action_loss + self.align_loss_coeff * align_loss

        return loss, action_loss, align_loss


class Pi0FasterAlign(pi0_faster.Pi0Faster):
    """SLA spatial-alignment training combined with FASTER (HAS + prefix action conditioning)."""

    def __init__(self, config: Any, rngs: nnx.Rngs):
        super().__init__(config.model, rngs)
        paligemma_config = _gemma.get_config(config.model.paligemma_variant)
        self.vla_layers_align = (
            config.vla_layers_align
            if config.vla_layers_align >= 0
            else paligemma_config.depth + config.vla_layers_align
        )
        self.vla_adapt_layers_align = bool(config.vla_adapt_layers_align)
        self.align_projector = projectors.AlignProjector(paligemma_config.width, config, rngs)
        self.align_loss_coeff = config.align_loss_coeff
        self.align_valid_token_indices = align_utils.load_offline_valid_token_indices(
            getattr(config, "load_SF_offline", None)
        )

    def compute_align_losses(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        align_targets: at.Float[at.Array, "b *layers s d"],
        align_mask: at.Bool[at.Array, "b s"],
        *,
        train: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        preprocess_rng, noise_rng, time_rng, delay_rng, type_rng = jax.random.split(rng, 5)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train, sf_align=True)
        image_token_count = sum((image.shape[1] // 14) * (image.shape[2] // 14) for image in observation.images.values())
        hidden_capture = _gemma.HiddenCaptureSpec(
            expert_index=0,  # paligemma, not action_expert
            layer_index=None if self.vla_adapt_layers_align else self.vla_layers_align,
            token_count=image_token_count,
        )

        if self.num_action_samples > 1:
            prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
            prefix_attn_mask = pi0_faster.make_attn_mask(prefix_mask, prefix_ar_mask)
            prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
            (_, _), kv_cache, vision_hidden = self.PaliGemma.llm(
                [prefix_tokens, None],
                mask=prefix_attn_mask,
                positions=prefix_positions,
                adarms_cond=[None, None],
                hidden_capture=hidden_capture,
            )
            if self.align_valid_token_indices is not None and vision_hidden.shape[-2] != align_targets.shape[-2]:
                vision_hidden = jnp.take(
                    vision_hidden, jnp.asarray(self.align_valid_token_indices, dtype=jnp.int32), axis=-2
                )
            align_loss = self.align_projector(vision_hidden, align_targets, align_mask)
            action_loss = self._compute_multi_suffix_action_loss(
                (noise_rng, time_rng, delay_rng, type_rng), observation, actions, prefix_mask, kv_cache
            )
            loss = action_loss + self.align_loss_coeff * align_loss
            return loss, action_loss, align_loss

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
        attn_mask = pi0_faster.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _, vision_hidden = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
            hidden_capture=hidden_capture,
        )

        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        per_step_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        postfix_action_mask = jnp.logical_not(prefix_action_mask)
        action_loss = jnp.sum(per_step_loss * postfix_action_mask) / (jnp.sum(postfix_action_mask) + 1e-8)
        if self.align_valid_token_indices is not None and vision_hidden.shape[-2] != align_targets.shape[-2]:
            vision_hidden = jnp.take(
                vision_hidden, jnp.asarray(self.align_valid_token_indices, dtype=jnp.int32), axis=-2
            )
        align_loss = self.align_projector(vision_hidden, align_targets, align_mask)
        loss = action_loss + self.align_loss_coeff * align_loss

        return loss, action_loss, align_loss
