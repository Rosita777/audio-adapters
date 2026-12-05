"""Audio-QA prompts used by training and evaluation."""
from __future__ import annotations
from typing import Any
OUTPUTQA_SYSTEM_PROMPT = """You are an audio-grounded question answering model.
Listen to the audio context and answer the user's question using only the audio content.
Return a concise natural-language answer with no Markdown."""


def format_outputqa_label(record: dict[str, Any]) -> str:
    """Return the supervised answer text for an output-only QA record."""

    answer = record.get("target_answer") or record.get("answer") or record.get("reference_answer")
    if isinstance(answer, list):
        answer = answer[0] if answer else ""
    if isinstance(answer, dict):
        texts = answer.get("text") or answer.get("answers")
        if isinstance(texts, list):
            answer = texts[0] if texts else ""
    return str(answer).strip()


def build_outputqa_conversation(
    record: dict[str, Any],
    include_transcript: bool = False,
    assistant_text: str | None = None,
) -> list[dict[str, Any]]:
    audio_path = record.get("local_audio_path") or record.get("audio_path") or record.get("path")
    if not audio_path:
        raise ValueError(f"Record {record.get('id', '<unknown>')} has no local_audio_path/audio_path/path")

    question = str(record.get("question") or record.get("instruction") or "").strip()
    if not question:
        raise ValueError(f"Record {record.get('id', '<unknown>')} has no question/instruction")

    query_audio_path = record.get("query_audio_path") or record.get("spoken_query_audio_path")

    user_text = "Question:\n" + question
    if include_transcript and record.get("context_text"):
        user_text += "\n\nDebug transcript hint:\n" + str(record["context_text"])

    content = [
        {"type": "audio", "audio": str(audio_path)},
        {"type": "text", "text": user_text},
    ]
    if query_audio_path:
        content.extend(
            [
                {
                    "type": "text",
                    "text": "\n\nAdditional spoken instruction for this question:",
                },
                {"type": "audio", "audio": str(query_audio_path)},
            ]
        )
    content.append({"type": "text", "text": "\n\nAnswer from the audio context."})

    conversation = [
        {"role": "system", "content": [{"type": "text", "text": OUTPUTQA_SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]
    if assistant_text is not None:
        conversation.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
    return conversation
