import re
from dataclasses import dataclass


@dataclass
class AnswerValidationResult:
    is_valid: bool
    citation_count: int
    valid_source_ids: list[str]
    invalid_source_ids: list[str]
    errors: list[str]


def validate_generated_answer(
    answer: str,
    sources: list[dict],
    search_results: list,
) -> AnswerValidationResult:

    errors = []

    citation_pattern = re.compile(r"\[(S\d+)\]")

    cited_source_ids = citation_pattern.findall(answer)

    if not cited_source_ids:
        errors.append("The generated answer does not contain any valid source citations.")

    source_map = {
        source["source_id"]: source
        for source in sources
    }

    # Check for duplicate source IDs.
    if len(source_map) != len(sources):
        errors.append("Duplicate source IDs were found in the source metadata.")

    # Validate source metadata against the original search results.
    for index, search_result in enumerate(
        search_results,
        start=1,
    ):
        source_id = f"S{index}"

        source = source_map.get(source_id)

        if source is None:
            errors.append(f"Missing source metadata for [{source_id}].")
            continue

        expected_metadata = {
            "file_path": search_result.file_path,
            "start_line": search_result.start_line,
            "end_line": search_result.end_line,
            "commit_sha": search_result.commit_sha,
            "symbol_name": search_result.symbol_name,
        }

        for field, expected_value in expected_metadata.items():

            actual_value = source.get(field)

            if actual_value != expected_value:
                errors.append(f"Metadata mismatch for [{source_id}]: {field}.")

    # Validate every citation used by Gemini.
    valid_source_ids = []
    invalid_source_ids = []

    for source_id in cited_source_ids:

        if source_id in source_map:
            valid_source_ids.append(source_id)
        else:
            invalid_source_ids.append(source_id)

    if invalid_source_ids:
        errors.append(
            "Unknown source citations found: "
            + ", ".join(
                f"[{source_id}]"
                for source_id in sorted(set(invalid_source_ids))
            )
        )

    return AnswerValidationResult(
        is_valid=len(errors) == 0,
        citation_count=len(cited_source_ids),
        valid_source_ids=sorted(set(valid_source_ids)),
        invalid_source_ids=sorted(set(invalid_source_ids)),
        errors=errors,
    )