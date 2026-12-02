from rag_assistant.llm.answer_validator import (validate_generated_answer)


class MockSearchResult:

    def __init__(self):
        self.file_path = "src/auth.py"
        self.start_line = 10
        self.end_line = 30
        self.commit_sha = "abc123"
        self.symbol_name = "login"
        self.language = "python"
        self.content = "def login(): pass"


def main():

    search_result = MockSearchResult()

    search_results = [search_result]

    sources = [
        {
            "source_id": "S1",
            "file_path": "src/auth.py",
            "start_line": 10,
            "end_line": 30,
            "commit_sha": "abc123",
            "symbol_name": "login",
        }
    ]

    # Test 1: Valid citation.
    valid_result = validate_generated_answer(
        answer="The login function handles authentication [S1].",
        sources=sources,
        search_results=search_results,
    )

    assert valid_result.is_valid

    print("Test 1 PASSED: Valid citation accepted.")

    # Test 2: Unknown citation.
    invalid_result = validate_generated_answer(
        answer="Authentication is handled here [S99].",
        sources=sources,
        search_results=search_results,
    )

    assert not invalid_result.is_valid

    print("Test 2 PASSED: Unknown citation rejected.")

    # Test 3: Missing citation.
    missing_result = validate_generated_answer(
        answer="Authentication is handled by the login function.",
        sources=sources,
        search_results=search_results,
    )

    assert not missing_result.is_valid

    print("Test 3 PASSED: Missing citation rejected.")

    # Test 4: Incorrect source metadata.
    incorrect_sources = [
        {
            **sources[0],
            "file_path": "src/fake_auth.py",
        }
    ]

    metadata_result = validate_generated_answer(
        answer="The login function handles authentication [S1].",
        sources=incorrect_sources,
        search_results=search_results,
    )

    assert not metadata_result.is_valid

    print("Test 4 PASSED: Incorrect source metadata rejected.")


if __name__ == "__main__":
    main()