from trgec.pilot import halve_batch, is_out_of_memory


def test_is_out_of_memory_reads_torch_message():
    log = "adım 1\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.16 GiB.\n"
    assert is_out_of_memory(log)
    assert not is_out_of_memory("ValueError: bilinmeyen model\n")
    assert not is_out_of_memory("")


def test_halve_batch_keeps_effective_batch_size():
    assert halve_batch(16, 1) == (8, 2)
    assert halve_batch(8, 2) == (4, 4)
    assert halve_batch(4, 4) == (2, 8)
    assert halve_batch(2, 8) == (1, 16)
    assert halve_batch(1, 16) is None
    # Zincirin her halkasında etkin grup boyutu 16 kalır.
    setting = (16, 1)
    while setting is not None:
        assert setting[0] * setting[1] == 16
        setting = halve_batch(*setting)


def test_training_status_separates_healthy_runs_from_broken_ones():
    from trgec.pilot import STATUS_FAILED, STATUS_NAN, STATUS_NO_LEARNING, STATUS_OK, training_status

    assert training_status(True, 0.58, 0.20) == STATUS_OK
    # Betik hatasız bitti ama kayıp hiç düşmedi: model öğrenmedi.
    assert training_status(True, 11.93, 11.93) == STATUS_NO_LEARNING
    # Kayıp NaN oldu: adım numarası kayıtlıysa da, yalnızca NaN değer varsa da yakalanır.
    assert training_status(False, float("nan"), float("nan"), nan_step=20) == STATUS_NAN
    assert training_status(True, 0.5, float("nan")) == STATUS_NAN
    # Özet yok (ör. bellek hiçbir grup boyutunda yetmedi).
    assert training_status(False, None, None) == STATUS_FAILED


def test_merge_summaries_keeps_last_entry_per_run():
    from trgec.pilot import merge_summaries

    old = [{"run": "d2_v4", "x": 1}, {"run": "k34_lr1e-4", "x": 1}]
    card0 = [{"run": "k34_lr1e-4", "x": 2}]
    card1 = [{"run": "k34_lr4e-4", "x": 3}]
    merged = merge_summaries(old, card0, card1)
    assert [entry["run"] for entry in merged] == ["d2_v4", "k34_lr1e-4", "k34_lr4e-4"]
    assert merged[1]["x"] == 2  # aynı adlı koşu yenisiyle değişir (run_pilot.py ile aynı kural)
    assert merge_summaries() == []


def test_pack_outputs_collects_predictions_logs_and_summary(tmp_path):
    import zipfile

    from trgec.pilot import pack_outputs

    (tmp_path / "predictions" / "k34_lr1e-4").mkdir(parents=True)
    (tmp_path / "predictions" / "k34_lr1e-4" / "gpt_dev.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "k34_lr1e-4.log").write_text("adım 1\n", encoding="utf-8")
    (tmp_path / "adapters" / "k34_lr1e-4").mkdir(parents=True)
    (tmp_path / "adapters" / "k34_lr1e-4" / "run_meta.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "adapters" / "k34_lr1e-4" / "adapter_model.safetensors").write_bytes(b"0" * 10)
    summary = tmp_path / "ozet.json"
    summary.write_text("[]\n", encoding="utf-8")

    names = set(zipfile.ZipFile(pack_outputs(tmp_path, summary, tmp_path / "paket.zip")).namelist())
    assert names == {
        "predictions/k34_lr1e-4/gpt_dev.jsonl",
        "logs/k34_lr1e-4.log",
        "adapters/k34_lr1e-4/run_meta.json",
        "pilot_summary.json",
    }  # adaptör ağırlıkları zip'e girmez
