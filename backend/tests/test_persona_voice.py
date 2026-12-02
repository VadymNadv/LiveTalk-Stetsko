from persona_voice import voice_config


def test_persona_without_voice_uses_defaults(tmp_path):
    vc = voice_config({"id": "shevchenko"}, tmp_path, "mykyta", 0.88)
    assert vc.tts_voice == "mykyta"
    assert vc.tts_pitch == 0.88
    assert not vc.uses_rvc
    assert vc.video


def test_rvc_paths_resolved_relative_to_models_dir(tmp_path):
    (tmp_path / "stetsko").mkdir()
    (tmp_path / "stetsko" / "m.pth").write_bytes(b"x")
    (tmp_path / "stetsko" / "m.index").write_bytes(b"x")
    persona = {"id": "stetsko", "video": False,
               "voice": {"tts": "dmytro", "rvc_model": "stetsko/m.pth", "rvc_index": "stetsko/m.index", "rvc_pitch": 2}}
    vc = voice_config(persona, tmp_path, "mykyta", 0.88)
    assert vc.uses_rvc
    assert vc.rvc_model == tmp_path / "stetsko" / "m.pth"
    assert vc.rvc_pitch == 2
    assert vc.tts_voice == "dmytro"
    assert vc.tts_pitch == 1.0  # з RVC ffmpeg-пониження тону вимкнене
    assert not vc.video


def test_missing_rvc_model_falls_back_to_plain_tts(tmp_path):
    persona = {"id": "stetsko", "voice": {"rvc_model": "nope.pth", "rvc_index": "nope.index"}}
    vc = voice_config(persona, tmp_path, "mykyta", 0.88)
    assert not vc.uses_rvc
    assert vc.rvc_index is None
    assert vc.tts_pitch == 0.88


def test_missing_index_keeps_model(tmp_path):
    (tmp_path / "m.pth").write_bytes(b"x")
    vc = voice_config({"voice": {"rvc_model": "m.pth", "rvc_index": "missing.index"}}, tmp_path, "mykyta", 0.88)
    assert vc.uses_rvc
    assert vc.rvc_index is None
