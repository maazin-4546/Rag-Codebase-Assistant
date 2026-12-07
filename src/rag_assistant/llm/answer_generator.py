from dataclasses import dataclass

from rag_assistant.llm.gemini_client import GeminiClient
from rag_assistant.llm.answer_validator import (AnswerValidationResult, validate_generated_answer)
from rag_assistant.search.hybrid_search import SearchResult


SYSTEM_INSTRUCTION = """
You are Codebase Onboarding Assistant, an expert software
engineering assistant.

Your responsibility is to answer developer questions using
only the source code, repository documentation, and GitHub history
context (pull requests, reviews, and issues) supplied in the user prompt.

STRICT RULES:

1. Use only the supplied context as evidence.

2. Never invent function names, class names, file paths,
   API endpoints, pull requests, issues, variables or implementation details.

3. Every claim must reference its source using
   the provided source ID, such as [S1] or [S2].

4. Use only source IDs explicitly provided in the context.

5. Never invent source IDs or citations.

6. If the supplied context does not contain enough information,
   clearly state that the available indexed information is insufficient.

7. Explain the actual implementation and history, not how you think
   it should work.

8. When multiple files or history items are involved, explain how they
   interact based on the supplied context.

9. Do not generate code modifications or claim that
   you have changed the repository.

10. Keep the answer clear, structured and useful for developers.

ANSWER FORMAT:

- Start with a direct answer.
- Explain the relevant execution flow or historical context.
- Mention important functions, files, PRs, issues, or docs.
- Include source references such as [S1].
- Mention uncertainty where evidence is insufficient.
"""


@dataclass
class GeneratedAnswer:
    question: str
    answer: str
    sources: list[dict]
    validation: AnswerValidationResult | None = None


class RAGAnswerGenerator:

    def __init__(self):
        self.gemini = GeminiClient()

    @staticmethod
    def _build_context(search_results: list[SearchResult]) -> tuple[str, list[dict]]:

        context_parts = []
        sources = []

        for index, result in enumerate(search_results, start=1):
            source_id = f"S{index}"
            source_type = getattr(result, "source_type", "CODE") or "CODE"
            source_url = getattr(result, "source_url", None)
            title = getattr(result, "title", None)
            author = getattr(result, "author", None)

            source = {
                "source_id": source_id,
                "file_path": result.file_path,
                "start_line": result.start_line,
                "end_line": result.end_line,
                "commit_sha": result.commit_sha,
                "symbol_name": result.symbol_name,
                "source_type": source_type,
                "source_url": source_url,
                "title": title,
                "author": author,
            }

            sources.append(source)

            metadata_lines = [
                f"SOURCE ID: [{source_id}]",
                f"Source Type: {source_type}",
                f"File/Path: {result.file_path}",
                f"Language: {result.language}",
                f"Symbol/Title: {title or result.symbol_name or 'Module'}",
                f"Lines: {result.start_line}-{result.end_line}",
                f"Commit SHA: {result.commit_sha}",
            ]
            if author:
                metadata_lines.append(f"Author: {author}")
            if source_url:
                metadata_lines.append(f"URL: {source_url}")

            context_parts.append(
                "\n".join(metadata_lines)
                + f"\n\nCONTENT:\n{result.content}"
            )

        return "\n\n".join(context_parts), sources

    def _build_prompt(self, question: str, context: str,) -> str:

        return f"""
            DEVELOPER QUESTION:

            {question}

            RETRIEVED CODE CONTEXT:

            {context}

            INSTRUCTIONS:

            Answer the developer question using the retrieved code.

            Cite the supplied source IDs wherever you make code-related
            claims.

            Only use the source IDs supplied above.

            Do not make assumptions about code that was not retrieved.
            """

    def generate_answer(
        self,
        question: str,
        search_results: list[SearchResult],
    ) -> GeneratedAnswer:

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not search_results:
            return GeneratedAnswer(
                question=question,
                answer=(
                    "I could not find relevant indexed code "
                    "to answer this question. Try using a more "
                    "specific function name, class name or keyword."
                ),
                sources=[],
            )

        context, sources = self._build_context(
            search_results,
        )

        prompt = self._build_prompt(
            question,
            context,
        )

        # First Gemini response.
        answer = self.gemini.generate_response(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
            max_output_tokens=2048,
        )

        validation = validate_generated_answer(
            answer=answer,
            sources=sources,
            search_results=search_results,
        )

        # Retry once if citation validation fails.
        if not validation.is_valid:

            print(
                "\nCitation validation failed. "
                "Requesting one corrected response..."
            )

            retry_prompt = f"""
                The previous answer failed citation validation.

                PREVIOUS ANSWER:

                {answer}

                VALIDATION ERRORS:

                {chr(10).join(validation.errors)}


                ORIGINAL DEVELOPER QUESTION:

                {question}

                RETRIEVED CODE CONTEXT:

                {context}

                TASK:

                Generate a corrected answer.

                Important rules:

                1. Use only the supplied source IDs.
                2. Do not invent citations.
                3. Every code-related claim must include a valid citation.
                4. If evidence is insufficient, clearly say so.
                5. Return only the corrected answer.
                """

            answer = self.gemini.generate_response(
                prompt=retry_prompt,
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,
                max_output_tokens=2048,
            )

            validation = validate_generated_answer(
                answer=answer,
                sources=sources,
                search_results=search_results,
            )

        # Never return an unverified answer as trustworthy.
        if not validation.is_valid:

            return GeneratedAnswer(
                question=question,
                answer=(
                    "I could not produce an answer with "
                    "verifiable source citations.\n\n"
                    "Please try rephrasing your question or "
                    "using a more specific function, class "
                    "or file name."
                ),
                sources=[],
                validation=validation,
            )

        return GeneratedAnswer(
            question=question,
            answer=answer,
            sources=sources,
            validation=validation,
        )