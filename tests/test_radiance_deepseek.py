"""DeepSeek V4.1 Flash 1214 IQ2_XXS: pinned artifact and qualified DSpark launch.

Fixtures create tiny files only. No engine, container or download is executed.
"""
import asyncio
from dataclasses import replace
from unittest.mock import patch

import pytest
from textual.app import App
from textual.widgets import Input

from ai_toolbox_cockpit.catalog import load_toolbox_catalog
from ai_toolbox_cockpit.backends.radiance.model_manager import RadianceModel, download_command, get_model
from ai_toolbox_cockpit.backends.radiance.server import RadianceServerPanel
from ai_toolbox_cockpit.backends.radiance.server_runner import build_server_cmd
from ai_toolbox_cockpit.settings import save_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect

MODEL = 'radiance-deepseek-v41-flash-1214-iq2xxs-dspark-1db7300c'
QWEN4_R9700 = 'radiance-qwen4-iq8r-r9700-7e3f4bfd'


def launch(tmp_path, speculation='dspark', **overrides):
    model = replace(get_model(MODEL), size_bytes=4)
    target = tmp_path / model.filename
    target.write_bytes(b'RAD!')
    return build_server_cmd(engine='podman', image='docker.io/owner/radiance:tested',
        engine_args=[], platform_id='r9700', model=model, model_path=target,
        speculation=speculation, **overrides)


def value(command, flag):
    return command[command.index(flag) + 1]


def test_catalog_pins_the_qualified_container():
    model = get_model(MODEL)
    assert model.repo == 'AustinM731/deepseek-v4.1-flash-1214-iq2xxs-vision-dspark'
    assert model.revision == '1db7300cffe4c42bd16411a8d2e978523df049bf'
    assert model.directory == 'deepseek-v41-flash-1214-iq2xxs-dspark-1db7300c'
    assert model.filename == 'deepseek-v4.1-flash-1214-iq2xxs-vision-dspark.rad'
    assert model.size_bytes == 278594080768
    assert model.family == 'deepseek_v41_flash'
    assert (model.speculation, model.draft_tokens) == ('dspark', 5)
    assert (model.dspark_walk, model.draft_suffix, model.draft_suffix_max) == (True, True, 5)
    assert (model.sample_temp, model.sample_top_p, model.sample_min_p) == (1.0, 1.0, 0.02)
    assert model.default_max_tokens == 65536
    assert model.environment == {'RADIANCE_DS41_CHAIN': '1'}
    assert model.context_size == 524288
    assert (model.tensor_parallel, model.vision) == (4, True)
    assert model.kv_cache_dtype == 'fp8'
    assert model.config_format == 'yaml'
    assert model.ngram_placement == 'disk'
    assert model.max_sessions == 5
    assert model.thinking_effort == 'auto'
    assert model.toolbox_ids == ('r9700-radiance-rocm-10-1',)
    assert model.platforms == ('r9700',)
    assert model.default_profile == 'tp4-expert-tiered'


def test_qualified_profile_reproduces_the_owner_serve_allocation():
    profile = get_model(MODEL).serving_profile()
    assert profile.id == 'tp4-expert-tiered'
    assert profile.tensor_parallel == 4
    assert (profile.max_sessions, profile.default_sessions) == (5, 1)
    assert profile.context_size == 524288
    assert profile.placement == 'expert_tiered'
    assert profile.host_pool_mib == 61440
    assert profile.gpu_headroom_mib == 128
    assert profile.gpu_memory_mib is None
    assert profile.max_batched_tokens == 4096
    assert profile.ngram_placement == 'disk'
    assert profile.vision_tower_placement == 'ram'
    assert profile.prefix_cache_mib == 6144
    assert profile.prefix_resume == 'nearest'
    assert profile.description


def test_tp2_profile_is_a_derived_two_gpu_allocation():
    model = get_model(MODEL)
    profile = model.serving_profile('tp2-expert-tiered')
    assert profile.tensor_parallel == 2
    assert profile.placement == 'expert_tiered'
    assert profile.host_pool_mib == 131072
    assert profile.gpu_headroom_mib == 128
    assert profile.gpu_memory_mib is None
    assert profile.max_batched_tokens == 4096
    assert profile.ngram_placement == 'disk'
    assert profile.vision_tower_placement == 'ram'
    assert profile.prefix_cache_mib == 6144
    assert profile.prefix_resume == 'nearest'
    assert (profile.max_sessions, profile.default_sessions) == (5, 1)
    assert profile.context_size == 524288
    assert profile.description
    # The owner-qualified four-GPU profile stays the default.
    assert model.default_profile == 'tp4-expert-tiered'
    assert {item.id for item in model.available_profiles()} == {'tp4-expert-tiered', 'tp2-expert-tiered'}


def test_tp2_launch_keeps_the_qualified_recipe_at_two_ranks(tmp_path):
    command = launch(tmp_path, serving_profile='tp2-expert-tiered')
    assert value(command, '--tp') == '2'
    assert value(command, '--host-pool-mib') == '131072'
    assert value(command, '--gpu-headroom-mib') == '128'
    assert value(command, '--placement') == 'expert_tiered'
    assert value(command, '--ngram-placement') == 'disk'
    assert value(command, '--vision-tower-placement') == 'ram'
    assert value(command, '--prefix-cache-mib') == '6144'
    assert value(command, '--prefix-resume') == 'nearest'
    assert value(command, '--max-num-batched-tokens') == '4096'
    assert value(command, '--max-model-len') == '524288'
    assert value(command, '--num-speculative-tokens') == '5'
    assert value(command, '--dspark-walk') == 'on'
    assert value(command, '--draft-suffix') == 'on'
    assert value(command, '--draft-suffix-max') == '5'
    assert value(command, '--min-p') == '0.02'
    assert value(command, '-e') == 'RADIANCE_DS41_CHAIN=1'


def test_tp2_profile_rejects_a_four_gpu_layout(tmp_path):
    with pytest.raises(ValueError, match='2 GPU'):
        launch(tmp_path, serving_profile='tp2-expert-tiered', tensor_parallel=4)


def test_qualified_launch_reproduces_the_owner_serve_config(tmp_path):
    command = launch(tmp_path)
    expected = {
        '--tp': '4',
        '--tp-wire': 'exact',
        '--max-model-len': '524288',
        '--max-num-seqs': '1',
        '--max-num-batched-tokens': '4096',
        '--kv-cache-dtype': 'fp8',
        '--placement': 'expert_tiered',
        '--host-pool-mib': '61440',
        '--gpu-headroom-mib': '128',
        '--ngram-placement': 'disk',
        '--vision-tower-placement': 'ram',
        '--prefix-cache-mib': '6144',
        '--prefix-resume': 'nearest',
        '--num-speculative-tokens': '5',
        '--dspark-walk': 'on',
        '--draft-suffix': 'on',
        '--draft-suffix-max': '5',
        '--temp': '1.0',
        '--top-p': '1.0',
        '--min-p': '0.02',
        '--default-max-tokens': '65536',
    }
    for flag, expected_value in expected.items():
        assert value(command, flag) == expected_value, flag
    assert '-e' in command
    assert value(command, '-e') == 'RADIANCE_DS41_CHAIN=1'
    assert value(command, '--served-model-name') == MODEL
    assert '--gpu-memory-mib' not in command
    assert '--reasoning-effort' not in command
    assert '--mm-max-patches' not in command
    assert '--rope-scaling' not in command
    assert '--speculative-config' not in command  # vLLM flags must never enter this engine.
    assert any('rad-yaml' in part for part in command)  # YAML launch path, as qualified by the owner.


def test_disabled_speculation_drops_the_drafter_recipe_but_keeps_sampling(tmp_path):
    command = launch(tmp_path, speculation='baseline')
    assert value(command, '--num-speculative-tokens') == '0'
    for flag in ('--dspark-walk', '--draft-suffix', '--draft-suffix-max'):
        assert flag not in command
    assert value(command, '--min-p') == '0.02'
    assert value(command, '--temp') == '1.0'


def test_draft_tokens_override_and_qualified_concurrency_cap(tmp_path):
    command = launch(tmp_path, draft_tokens=8, sessions=5)
    assert value(command, '--num-speculative-tokens') == '8'
    assert value(command, '--max-num-seqs') == '5'
    with pytest.raises(ValueError, match='concurrent requests'):
        launch(tmp_path, sessions=6)


def test_context_above_the_qualified_window_reaches_the_engine_unchanged(tmp_path):
    for context in (1048576, 2000001):
        command = launch(tmp_path, context_size=context)
        assert value(command, '--max-model-len') == str(context)


def test_download_is_revision_pinned_single_file(tmp_path):
    model = get_model(MODEL)
    command = download_command(model, tmp_path)
    assert command[2:4] == [model.repo, model.filename]
    assert command[command.index('--revision') + 1] == '1db7300cffe4c42bd16411a8d2e978523df049bf'
    assert command[command.index('--local-dir') + 1] == str(tmp_path / model.directory)
    assert '--include' not in command


def test_existing_models_keep_their_commands_unchanged(tmp_path):
    model = replace(get_model(QWEN4_R9700), size_bytes=4)
    target = tmp_path / model.filename
    target.write_bytes(b'RAD!')
    command = build_server_cmd(engine='podman', image='docker.io/owner/radiance:tested',
                               engine_args=[], platform_id='r9700', model=model,
                               model_path=target, speculation='dflash2')
    for flag in ('--dspark-walk', '--draft-suffix', '--draft-suffix-max', '--temp', '--top-p',
                 '--min-p', '--default-max-tokens', '--vision-tower-placement', '--prefix-resume',
                 '--gpu-headroom-mib'):
        assert flag not in command
    assert '-e' not in command


@pytest.mark.parametrize('field,value', [
    ('draft_suffix_max', 0), ('draft_suffix_max', 33), ('draft_suffix_max', True),
    ('dspark_walk', 'on'), ('draft_suffix', 1),
    ('sample_temp', -0.5), ('sample_top_p', 1.5), ('sample_min_p', True),
    ('default_max_tokens', 0), ('default_max_tokens', 1.5),
])
def test_invalid_model_fields_are_rejected(field, value):
    entry = dict(vars(get_model(MODEL)), **{field: value})
    with pytest.raises(ValueError):
        RadianceModel.from_entry(entry)


@pytest.mark.parametrize('environment', [
    {'1lower': '1'}, {'A B': '1'}, {'-K': '1'}, {'K': 1}, {'K': 'a\x00b'}, 'not-a-dict', None,
])
def test_invalid_container_environment_is_rejected(environment):
    entry = dict(vars(get_model(MODEL)), environment=environment)
    with pytest.raises(ValueError, match='environment'):
        RadianceModel.from_entry(entry)


@pytest.mark.parametrize('field,value', [
    ('placement', 'layer_offload'), ('placement', 'pruned'),
    ('vision_tower_placement', 'host'), ('prefix_resume', 'chunked'),
    ('gpu_headroom_mib', -1), ('gpu_headroom_mib', True), ('gpu_headroom_mib', 1.5),
    ('host_pool_mib', 163841), ('host_pool_mib', -1),
])
def test_invalid_profile_fields_are_rejected(field, value):
    model = get_model(MODEL)
    profiles = [dict(vars(profile), **{field: value}) for profile in model.serving_profiles]
    with pytest.raises(ValueError):
        RadianceModel.from_entry(dict(vars(model), serving_profiles=profiles))


def test_gpu_headroom_and_gpu_memory_budget_are_mutually_exclusive():
    model = get_model(MODEL)
    profiles = [dict(vars(profile), gpu_memory_mib=81920) for profile in model.serving_profiles]
    with pytest.raises(ValueError, match='not both'):
        RadianceModel.from_entry(dict(vars(model), serving_profiles=profiles))


def test_server_mode_exposes_dspark_and_the_qualified_defaults():
    save_backend_settings('radiance', {'model': MODEL, 'vision_model_id': QWEN4_R9700, 'vision': 'disabled'})

    class TestApp(App):
        active_platform_id = 'r9700'
        toolbox_catalog = load_toolbox_catalog()

        def compose(self):
            yield RadianceServerPanel(id='panel')

    async def check():
        with patch('ai_toolbox_cockpit.backends.radiance.server.detect_container_engines', return_value=[]):
            app = TestApp()
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                assert app.query_one('#radiance-model', SearchableSelect).value == MODEL
                decoding = app.query_one('#radiance-speculation', SearchableSelect)
                assert dict((option_value, label) for label, option_value in decoding._options) == {
                    'baseline': 'Disabled', 'bundled': 'DSpark'}
                assert decoding.value == 'bundled'
                assert app.query_one('#radiance-draft-tokens', Input).value == '5'
                # Vision was disabled for another model; this qualified recipe keeps it on.
                vision = app.query_one('#radiance-vision', SearchableSelect)
                assert vision.value == 'enabled' and not vision.disabled
                assert app.query_one('#radiance-profile', SearchableSelect).value == 'tp4-expert-tiered'
                assert app.query_one('#radiance-tp', Input).value == '4'
                assert app.query_one('#radiance-context', Input).value == '524288'
                sessions = app.query_one('#radiance-sessions', Input)
                assert sessions.value == '1' and not sessions.disabled
                assert app.query_one('#radiance-profile-summary').display
    asyncio.run(check())