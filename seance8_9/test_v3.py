import ast
import io
import json
import math
import re
from copy import deepcopy
from unittest.mock import Mock

import pytest
import torch
from peft import PeftModel
from transformers import Qwen2Config, Qwen2ForCausalLM

import affiner_v3 as trainer
import client_v3 as client


def test_partitions_keep_related_tasks_and_holdouts_separate():
    rows = json.loads(trainer.DATA.read_text(encoding="utf-8"))
    train, valid = trainer.split_examples(rows)
    assert (len(train), len(valid)) == (170, 30)
    names = {trainer.function_group(x) for x in train}
    held = {trainer.function_group(x) for x in valid}
    assert len(names) == 34 and len(held) == 6 and names.isdisjoint(held)
    for key in ("demande", "reponse"):
        assert {x[key].strip() for x in train}.isdisjoint(x[key].strip() for x in valid)
    assert trainer.split_examples(list(reversed(rows)))[1][0] in valid

    evaluation = json.loads(trainer.DATA.with_name("jeu_test.json").read_text(encoding="utf-8"))
    normalize = lambda s: " ".join(s.casefold().split())
    assert {normalize(x["demande"]) for x in rows}.isdisjoint(normalize(x["demande"]) for x in evaluation)
    for row in evaluation:
        source = row["demande"] + "\n" + row.get("juste", "")
        target = re.search(r"(?:fonction |def )(\w+)\(", source).group(1)
        assert target not in names | held
    for path in trainer.DATA.with_name("mis_de_cote").glob("*.py"):
        definitions = {n.name for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)}
        assert definitions.isdisjoint(names | held)


@pytest.mark.parametrize("task, finish", [("fonction", "stop"), ("tests", "length"), ("explication", "stop")])
def test_training_and_serving_use_same_format_and_raw_response(monkeypatch, task, finish):
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [1, 2]
    tokenizer.encode.return_value = [3, 4]
    text = "Un exemple"
    ids, labels, count = trainer.encode(tokenizer, {"type": task, "demande": text, "reponse": " Réponse "})
    assert ids.tolist() == [[1, 2, 3, 4, client.FIN]]
    assert labels.tolist() == [[-100, -100, 3, 4, client.FIN]] and count == 3
    tokenizer.encode.assert_called_once_with("Réponse", add_special_tokens=False)

    raw = "  texte généré\n"
    reply = {"choices": [{"message": {"content": raw}, "finish_reason": finish}]}
    opener = Mock(return_value=io.BytesIO(json.dumps(reply).encode()))
    monkeypatch.setenv("CLE_ILIACODE", "local-test")
    monkeypatch.setattr(client.urllib.request, "urlopen", opener)
    assert client.demander(text, task, "iliacode") == (raw, finish == "stop")
    request = opener.call_args.args[0]
    body = json.loads(request.data)
    tokenizer.apply_chat_template.assert_called_once_with(body["messages"], tokenize=True, add_generation_prompt=True)
    assert body["messages"] == [{"role": "system", "content": client.RULES[task]}, {"role": "user", "content": text}]
    assert (body["model"], body["temperature"], body["top_p"], body["seed"]) == ("iliacode", 0, 1, 0)
    assert body["stop_token_ids"] == [client.FIN] and body["max_tokens"] == 400


def test_cpu_training_reloads_best_checkpoint_after_early_stop(tmp_path, monkeypatch):
    torch.manual_seed(42)
    base = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
    ))
    fresh = deepcopy(base)
    model = trainer.attach_adapter(base)
    ids = torch.tensor([[2, 3, 4, 5]])
    labels = torch.tensor([[-100, -100, 4, 5]])
    data = [(ids, labels, 2)] * 5  # Also exercise a partial accumulation batch.
    values = iter([2.0, 1.0, 1.1, 1.2])
    predictions = []
    validate = trainer.validation_loss

    def controlled_validation(model, examples):
        assert math.isfinite(validate(model, examples))
        with torch.no_grad():
            predictions.append(model(input_ids=ids).logits.clone())
        return next(values)

    monkeypatch.setattr(trainer, "validation_loss", controlled_validation)
    output = tmp_path / "run"
    report = trainer.train_adapter(model, data, data[:1], output)
    assert json.loads((output / "history.json").read_text()) == report
    assert report["best_epoch"] == 2 and len(report["history"]) == 4
    assert all(math.isfinite(r["train_loss"]) for r in report["history"])
    checkpoint = output / report["adapter"]
    config = json.loads((checkpoint / "adapter_config.json").read_text())
    assert config["r"] == 16 and set(config["target_modules"]) == set(trainer.TARGETS)
    assert (checkpoint / "adapter_model.safetensors").is_file()
    loaded = PeftModel.from_pretrained(fresh, checkpoint).eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(input_ids=ids).logits, predictions[1])
    assert not torch.equal(predictions[1], predictions[-1])
