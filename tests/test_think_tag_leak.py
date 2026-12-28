"""R-15: reasoning (<think>) content must never reach display/history/TTS.

Regression: display_processor only turned the think START/END sentences into
parentheses; INSIDE sentences passed through verbatim into display_text, and
from there into the persisted transcript. Variant spellings (<thinking>,
<reasoning>, <THINK>, attributes, self-closing) were not recognised by the
sentence divider at all.
"""

import unittest

from src.open_llm_vtuber.agent.output_types import Actions
from src.open_llm_vtuber.agent.transformers import display_processor, strip_think_blocks
from src.open_llm_vtuber.utils.sentence_divider import SentenceDivider


async def _display_texts(chunks):
    divider = SentenceDivider(valid_tags=["think"])

    async def token_stream():
        for chunk in chunks:
            yield chunk

    async def sentences():
        async for sentence in divider.process_stream(token_stream()):
            yield sentence, Actions()

    @display_processor()
    async def pipeline():
        async for item in sentences():
            yield item

    texts = []
    async for _sentence, display, _actions in pipeline():
        texts.append(display.text)
    return texts


class ThinkTagLeakTest(unittest.IsolatedAsyncioTestCase):
    async def assert_display(self, chunks, expected_fragments, forbidden):
        texts = await _display_texts(chunks)
        joined = " ".join(texts)
        for fragment in expected_fragments:
            self.assertIn(fragment, joined)
        for secret in forbidden:
            self.assertNotIn(secret, joined)
        return texts

    async def test_closed_think_block_removed(self):
        await self.assert_display(
            ["<think>rahasia internal.</think>Halo dunia."],
            ["Halo dunia."],
            ["rahasia", "(", ")"],
        )

    async def test_multi_sentence_think_removed(self):
        await self.assert_display(
            ["<think>Satu rahasia. Dua rahasia! Tiga?</think>Jawaban final."],
            ["Jawaban final."],
            ["rahasia"],
        )

    async def test_unclosed_think_swallows_tail(self):
        await self.assert_display(
            ["Halo dulu. <think>rahasia tanpa penutup. Masih rahasia"],
            ["Halo dulu."],
            ["rahasia"],
        )

    async def test_self_closing_think(self):
        await self.assert_display(
            ["<think/>Halo dunia. <think />Selesai sekarang."],
            ["Halo dunia.", "Selesai sekarang."],
            ["think"],
        )

    async def test_variant_tags_and_case_and_attributes(self):
        await self.assert_display(
            [
                '<THINKING>rahasia satu.</THINKING>'
                '<reasoning type="internal">rahasia dua.</reasoning>'
                '<Think data-x="1">rahasia tiga.</Think>'
                "Jawaban bersih."
            ],
            ["Jawaban bersih."],
            ["rahasia"],
        )

    async def test_think_plus_normal_mix_streamed_in_chunks(self):
        await self.assert_display(
            ["<thi", "nk>raha", "sia.</think>Ha", "lo dunia."],
            ["Halo dunia."],
            ["rahasia"],
        )

    async def test_normal_text_without_think_unchanged(self):
        texts = await _display_texts(["Halo dunia. Apa kabar?"])
        self.assertEqual(" ".join(texts), "Halo dunia. Apa kabar?")


class StripThinkBlocksTest(unittest.TestCase):
    def test_inline_block_inside_sentence(self):
        self.assertEqual(
            strip_think_blocks("Halo <think>rahasia</think> dunia."),
            "Halo  dunia.",
        )

    def test_unclosed_block(self):
        self.assertEqual(strip_think_blocks("Halo. <thinking>rahasia"), "Halo. ")

    def test_nested_block_tail_does_not_leak(self):
        self.assertEqual(
            strip_think_blocks("<think>a<think>b</think>c</think>bersih"),
            "bersih",
        )

    def test_partial_tag_tail(self):
        self.assertEqual(strip_think_blocks("Halo dunia. <thi"), "Halo dunia. ")


if __name__ == "__main__":
    unittest.main()
