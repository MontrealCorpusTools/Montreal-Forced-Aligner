import pytest

from montreal_forced_aligner.tokenization.japanese import JA_AVAILABLE, JapaneseTokenizer


def test_japanese_tokenization():
    if not JA_AVAILABLE:
        pytest.skip("Japanese tokenizer not available")

    tokenizer = JapaneseTokenizer()

    test_strings = {
        "[laughter] これ いやー": "[laughter] これ いやー",
        "龍平 の 夢 は 警察官 に なる 事 なんだ": "龍平 の 夢 は 警察官 に なる 事 なん だ",
    }
    for input_text, output_text in test_strings.items():
        tt = tokenizer(input_text)
        assert tt.normalized_text == output_text
