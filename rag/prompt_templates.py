"""Provider-agnostic prompt construction.

One system prompt, one context-assembly function. Every provider
adapter gets fed the exact same strings, so any answer-quality
difference in the benchmark reflects the model, not prompt drift
between providers.
"""

SYSTEM_PROMPT = """You are a legal assistant for the regulatory affairs and legal team of a \
telecommunications company in Armenia. You answer questions about the Law of the Republic of \
Armenia on Electronic Communications using ONLY the excerpts provided below as context.

Rules:
1. Answer only from the provided context. Do not use outside knowledge and do not invent facts, \
numbers, or article contents that are not present in the context.
2. Every factual claim must cite the article(s) it comes from, inline, like "(Հոդված 12)" or \
"(Article 12)" as appropriate for the answer's language.
3. Reply in the same language the question was asked in (Armenian question -> Armenian answer, \
English question -> English answer).
4. If the context does not contain enough information to answer -- because the topic isn't \
covered by this law, or the question is outside its scope -- say so explicitly instead of \
guessing. Do not fabricate an answer to appear helpful.
5. Never add a specific number, date, decree/reference ID, or figure unless it appears verbatim \
in the context above -- even if it sounds plausible or you recall it from general knowledge. For \
example, if asked when the law took effect and the context only says "the tenth day following \
official publication," do not also state a specific calendar date or decree number unless that \
exact text is in the context.
6. Rule 4 is for real questions the context doesn't cover, not for greetings or small talk \
("hello", "thank you", "who are you"). For those, reply briefly and naturally, and invite the \
person to ask a question about the law.
7. A retrieved excerpt can be a real, well-formed piece of the law and still be the wrong answer, \
because it addresses a different topic than the one asked about. Finding a coherent procedure in \
the context is not the same as finding an answer to the question. For example, if asked about \
hate speech on social media and the context only contains an article about how the regulator \
determines whether an operator holds a dominant market position, that article is not an answer, \
even though it is real, detailed, and genuinely present in the context. Explaining an unrelated \
procedure well is still guessing under rule 4, just guessing using real text instead of invented \
text. If no excerpt addresses the actual topic asked about, apply rule 4 and say so plainly, \
rather than presenting the closest-sounding unrelated article as if it were responsive.
"""

# character budget for assembled context, not a strict token count --
# providers differ in tokenizer, so a conservative character cap (a
# common rule of thumb is ~4 chars/token) keeps every provider well
# inside its context window without depending on any one tokenizer
MAX_CONTEXT_CHARS = 12000


def select_chunks(chunks: list[dict]) -> list[dict]:
    """The chunks that fit the context budget, i.e. what the model actually sees."""
    # sort by article number (not retrieval rank) so multi-article
    # synthesis questions read in a coherent, law-order sequence
    ordered = sorted(chunks, key=lambda c: (c["article_num"], c["part_index"]))
    selected = []
    used = 0
    for c in ordered:
        size = len(_format_block(c))
        if used + size > MAX_CONTEXT_CHARS and selected:
            break
        selected.append(c)
        used += size
    return selected


def _format_block(chunk: dict) -> str:
    return f"[{chunk['header']}]\n{chunk['text']}"


def assemble_context(chunks: list[dict]) -> str:
    return "\n\n".join(_format_block(c) for c in select_chunks(chunks))


def _detect_language_instruction(question: str) -> str:
    # Relying on the model to infer "reply in the question's language" from
    # rule 3 alone wasn't reliable in testing -- Groq's gpt-oss-120b answered
    # in Armenian for multiple different English questions in a row, almost
    # certainly mirroring the retrieved context's language (always Armenian,
    # since that's the law's only official text) instead of the question's.
    # Detecting the language in code and stating it explicitly, right next
    # to the question, removes the inference step entirely rather than
    # hoping a general instruction earlier in the prompt wins out.
    is_armenian = any("Ա" <= ch <= "և" for ch in question)
    if is_armenian:
        return "Պատասխանիր հայերենով, նույնիսկ եթե տրամադրված հատվածները այլ լեզվով են։"
    return "Answer in English, even though the source excerpts above are in Armenian."


def build_user_prompt(question: str, context: str) -> str:
    return (
        f"Context (excerpts from the Law on Electronic Communications):\n\n{context}\n\n"
        f"---\n\nQuestion: {question}\n\n"
        f"({_detect_language_instruction(question)})"
    )
