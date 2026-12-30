import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from fineprint.training import (  # noqa: E402
    Example,
    Settings,
    fit,
    load,
    load_entailment,
    masked_bce,
    predict,
)

NAN = float("nan")


def test_outputs_without_a_label_do_not_count():
    logits = torch.tensor([[2.0, 50.0], [-1.0, 0.5]])
    targets = torch.tensor([[1.0, NAN], [0.0, 1.0]])
    known = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([2.0, -1.0, 0.5]), torch.tensor([1.0, 0.0, 1.0])
    )
    assert masked_bce(logits, targets, torch.ones(2)) == pytest.approx(known.item())


def test_weights_count_as_repeats():
    logits, targets = torch.tensor([[2.0], [-1.0]]), torch.tensor([[0.0], [0.0]])
    doubled = masked_bce(logits, targets, torch.tensor([2.0, 1.0]))
    repeated = masked_bce(logits[[0, 0, 1]], targets[[0, 0, 1]], torch.ones(3))
    assert doubled == pytest.approx(repeated.item())


WORDS = ["we", "sell", "share", "store", "delete", "your", "data", "not", "do"]


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import BertWordPieceTokenizer

    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocabulary = {word: place for place, word in enumerate([*special, *WORDS])}
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=BertWordPieceTokenizer(vocabulary)._tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


def tiny_bert(tokenizer, **options):
    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        **options,
    )
    return transformers.BertForSequenceClassification(config).eval()


def test_a_tiny_model_learns_a_simple_rule(tokenizer):
    model, verbs = tiny_bert(tokenizer, num_labels=2), WORDS[1:5]
    examples = [
        Example(f"we {verb} your data", [float(verb == "sell"), NAN]) for verb in verbs * 16
    ]
    settings = Settings(epochs=15, batch=8, learning_rate=3e-3, head_rate=3e-3)
    fit(tokenizer, model, examples, settings)
    scores = predict(tokenizer, model, [f"we {verb} your data" for verb in verbs])[:, 0]
    assert scores[0] > 0.5 > max(scores[1:])


def test_an_entailment_model_is_turned_around(tokenizer, tmp_path):
    names = {0: "entailment", 1: "not_entailment"}
    model = tiny_bert(tokenizer, id2label=names, label2id={v: k for k, v in names.items()})
    model.save_pretrained(tmp_path / "nli")
    tokenizer.save_pretrained(tmp_path / "nli")
    pair = ("we sell your data", "we do not sell your data")
    with torch.no_grad():
        logits = model(**tokenizer(*pair, return_tensors="pt")).logits[0]
    expected = torch.sigmoid(logits[1] - logits[0]).item()

    loaded_tokenizer, changed = load_entailment(str(tmp_path / "nli"))
    assert predict(loaded_tokenizer, changed, [pair])[0, 0] == pytest.approx(expected, abs=0.01)

    changed.save_pretrained(tmp_path / "practised")
    loaded_tokenizer.save_pretrained(tmp_path / "practised")
    again = predict(*load(str(tmp_path / "practised")), [pair])
    assert again[0, 0] == pytest.approx(expected, abs=0.01)
