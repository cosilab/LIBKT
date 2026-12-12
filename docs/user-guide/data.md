# Data format

A dataset contains skill definitions, questions and rubric criteria, and
student response histories. The core schema is a set of dataclasses in
`libkt.data.schema`.

## Minimal example

```json
{
  "skills": [
    {"id": 0, "name": "Addition", "prerequisites": []}
  ],
  "questions": [
    {
      "id": "q1",
      "content": "What is 2 + 3?",
      "skill_ids": [0],
      "rubrics": [
        {"id": "r1", "description": "Correct sum", "skill_ids": [0]}
      ]
    }
  ],
  "students": [
    {
      "student_id": "student_1",
      "time_steps": [
        {
          "t": 0,
          "responses": [
            {"question_id": "q1", "answer_text": "5", "rubric_scores": [1]}
          ]
        }
      ]
    }
  ]
}
```

This illustrates the schema; training and held-out evaluation require enough
student histories for the requested splits.

## Identifiers and score order

Skill IDs index the model's skill space. Each question references its skills
through `skill_ids`. Each rubric may have its own skill mapping and optional
`solution_index` for solution-aware code datasets.

Within a response, `rubric_scores` follows the question's rubric order.
Keep that order consistent when preparing data. Student histories contain
ordered time steps, each of which can hold multiple question responses.

## Loading a dataset

To inspect the schema directly:

```python
import json
from libkt.data.schema import Dataset

with open("data/my_dataset/dataset.json", encoding="utf-8") as source:
    dataset = Dataset.from_dict("my_dataset", json.load(source))

print(dataset.num_skills, dataset.num_questions, dataset.num_students)
```

The pipeline uses `libkt.data.load_dataset`, which also handles
dataset-specific normalization, optional grading artifacts, and filtering.
`data.filter_uninformative` controls whether questions with identical score
vectors across responses are removed before modeling.

## Programming datasets

CodeWorkoutS19 and FalconCode62 use semantic rubrics associated with
candidate solutions. The loader normalizes these records before creating
schema objects. Executable-testcase outcomes are retained separately and
can be included as model targets with
`training.include_testcase_scores=true`.

Code-generation evaluation also uses the dataset's starter templates and
test harnesses. Keep those assets with the dataset. Java evaluation requires
a JDK; JPlag requires its CLI JAR. Python grading uses the bundled grading
helpers.

See the [data API](../reference/data.md) for the full schema.
