import torch

from libkt.config import LLMConfig, QMatrixConfig
from libkt.data.schema import Dataset
from libkt.prerequisites import QMatrixConstructor

SAMPLE_DATA = {
    "skills": [
        {
            "id": 0,
            "name": "Recursion",
            "description": "Writing functions that call themselves.",
        },
        {
            "id": 1,
            "name": "Sorting",
            "description": "Ordering values with an algorithm.",
        },
    ],
    "questions": [
        {
            "id": "q_01",
            "content": "Implement factorial recursively.",
            "rubrics": [
                {"id": "r_01_0", "description": "Defines a correct base case."},
            ],
        },
        {
            "id": "q_02",
            "content": "Implement merge sort.",
            "rubrics": [
                {"id": "r_02_0", "description": "Merges two ordered lists."},
            ],
        },
    ],
    "students": [],
}


class FakePromptClient:
    def __init__(self) -> None:
        self.modes: list[str] = []
        self.calls: list[list[str]] = []

    def prepare_runner(self, mode: str) -> None:
        self.modes.append(mode)

    def chat_template(self, prompts: list[str]) -> list[str]:
        self.calls.append(prompts)
        responses = []
        for prompt in prompts:
            if "Defines a correct base case." in prompt and "Name: Recursion" in prompt:
                responses.append("True")
            elif "Merges two ordered lists." in prompt and "Name: Sorting" in prompt:
                responses.append("True.")
            else:
                responses.append("False")
        return responses


def test_qmatrix_construct_from_prompts_batches_and_caches(tmp_path):
    dataset = Dataset.from_dict("toy", SAMPLE_DATA)
    config = QMatrixConfig(construction_method="prompts")
    llm_config = LLMConfig(model_name="toy/model", batch_size=2)
    client = FakePromptClient()

    constructor = QMatrixConstructor(
        config=config,
        llm_config=llm_config,
        dataset=dataset,
        dataset_dir=tmp_path,
    )

    qmatrix = constructor.construct(llm_client=client)

    assert client.modes == ["generate"]
    assert len(client.calls) == 2
    assert "Question:" in client.calls[0][0]
    assert "Answer with exactly one word" in client.calls[0][0]
    torch.testing.assert_close(
        qmatrix,
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    )

    assert constructor.cache_path == tmp_path / "qmatrix_prompts_toy_model.json"
    assert constructor.cache_path.exists()

    cached = constructor.construct(llm_client=None)
    torch.testing.assert_close(cached, qmatrix)
