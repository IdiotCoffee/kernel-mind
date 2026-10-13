from generation.context_builder import build_context
from generation.prompt_loader import format_prompt
from routing.modes import QueryMode


class AnswerGenerator:
    def __init__(self, provider):

        self.provider = provider

    def append_sources(
        self,
        answer,
        results,
        runtime,
    ):
        """
        Append deterministic source citations.
        """

        seen = set()

        citations = []

        for item in results[:8]:
            chunk = runtime.chunk_lookup.get(item["fqn"])

            if not chunk:
                continue

            key = (
                chunk.file_path,
                chunk.start_line,
            )

            if key in seen:
                continue

            seen.add(key)

            citations.append(
                (
                    f"- "
                    f"[{chunk.file_path}]"
                    f"(source://{chunk.file_path}"
                    f"#L{chunk.start_line})"
                )
            )

        if not citations:
            return answer

        citation_block = "\n".join(citations)

        return f"{answer}\n\n## Sources\n\n{citation_block}"

    # =====================================================
    # Generate
    # =====================================================

    def generate(
        self,
        query,
        results,
        runtime,
        mode,
        confidence,
        stream=True,
        evaluation_mode=False,
    ):

        context = build_context(
            results=results, runtime=runtime, mode=mode, evaluation_mode=evaluation_mode
        )

        prompt = format_prompt(
            mode=mode,
            query=query,
            context=context,
            confidence_label=confidence["label"],
            confidence_score=confidence["score"],
        )

        # -------------------------------------------------
        # OPTIONAL DEBUG
        # -------------------------------------------------

        # print("\n========== PROMPT ==========\n")
        # print(prompt[:12000])
        # print("\n============================\n")

        return self.provider.generate(
            prompt=prompt,
            stream=stream,
        )
