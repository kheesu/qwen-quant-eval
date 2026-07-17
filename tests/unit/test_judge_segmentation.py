from qeval.judges.segmentation import segment_trace


def test_numbered_steps_preferred_when_present() -> None:
    text = "1. First I check the input.\n2. Then I compute the result.\n3. Finally I answer."
    result = segment_trace(text)
    assert result.method == "numbered_steps"
    assert len(result.segments) == 3


def test_step_prefixed_numbering_also_detected() -> None:
    text = "Step 1: look at the data.\nStep 2: compute the answer.\nStep 3: report it."
    result = segment_trace(text)
    assert result.method == "numbered_steps"
    assert len(result.segments) == 3


def test_falls_back_to_paragraphs_without_numbering() -> None:
    text = "First paragraph of reasoning goes here.\n\nSecond paragraph continues the thought."
    result = segment_trace(text)
    assert result.method == "paragraphs"
    assert len(result.segments) == 2


def test_falls_back_to_sentences_as_last_resort() -> None:
    text = "The model considered the question. It then answered directly."
    result = segment_trace(text)
    assert result.method == "sentences"
    assert len(result.segments) == 2


def test_original_trace_is_preserved_verbatim() -> None:
    text = "1. Step one.\n2. Step two."
    result = segment_trace(text)
    assert result.original_trace == text


def test_char_offsets_are_consistent_with_original() -> None:
    text = "1. Step one.\n2. Step two."
    result = segment_trace(text)
    for segment in result.segments:
        assert text[segment.char_start : segment.char_end].strip() == segment.text
